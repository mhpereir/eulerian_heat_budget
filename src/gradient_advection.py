"""Surface-aware Q advection and explicit horizontal terrain exposure.

All integrals use the common reference pressure volume. These diagnostics do
not force the gradient result to agree with either historical wall estimate.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace

import numpy as np
import xarray as xr

from . import advection_components, derivatives, surface_reconstruction, terms, weights
from .config import R_earth
from .integrals import covered_integral
from .specs import SurfaceBehaviour

VOLUME_DIMS = ("level", "lat", "lon")
AREA_DIMS = ("lat", "lon")
HEAT_UNITS = "K m2 Pa s-1"
INDICATOR = "Affected-volume/contribution indicator; not a measured error or bound"


def comparison_metadata(spec, *, core=None, support=None):
    methods = {
        "flux_no_surface": {"use_surface_variables": False},
        "gradient_surface": {
            "use_surface_variables": True,
            "vertical_method": "Q",
            "surface_height_correction": "none",
        },
    }
    if spec.include_surface_flux:
        methods["flux_surface_legacy"] = {
            "use_surface_variables": True,
            "surface_variable_mode": "combined",
        }
    out = {
        "advection_comparison": spec.preset,
        "advection_comparison_version": "Q-v1",
        "advection_default": "flux_no_surface",
        "comparison_methods": json.dumps(methods, sort_keys=True),
        "identity_defect_flux_reference": (
            "flux_surface_legacy" if spec.include_surface_flux else "flux_no_surface"
        ),
        "gradient_output_batch_hours": 168,
        "shared_budget_context": "legacy_core_geometry_mean_storage_compression",
        "surface_omega_diagnostic_scope": "occupied columns only; ground proxy for fixed-pressure slabs",
        "horizontal_gradient_policy": spec.gradient.horizontal_policy,
        "horizontal_derivative_edge_order": 1,
        "vertical_gradient_method": spec.gradient.vertical_method,
        "vertical_derivative_backend": "numpy.gradient",
        "vertical_execution_kernel": surface_reconstruction.VERTICAL_EXECUTION_KERNEL,
        "vertical_working_tile_columns": surface_reconstruction.VERTICAL_WORKING_TILE_COLUMNS,
        "vertical_derivative_numpy_version": np.__version__,
        "vertical_pressure_units": "Pa",
        "vertical_derivative_edge_order": 2,
        "vertical_two_node_policy": "explicit_linear_boundary",
        "vertical_stencil_types": "1=centered_Q;2=one_sided_Q;3=two_native_nodes;4=split_linear_profile",
        "vertical_conditioning_indicator": "largest/smallest donor spacing within each point stencil; linear segments have ratio 1",
        "surface_proxy_policy": spec.gradient.surface_proxy_policy,
        "surface_height_correction": spec.gradient.surface_height_correction,
        "surface_source_heights_m": json.dumps(
            {"T2m": 2, "u10": 10, "v10": 10}, sort_keys=True
        ),
        "surface_reconstruction_pressure": "sp",
        "surface_donor_minimum_separation_pa": spec.gradient.minimum_surface_separation_pa,
        "vertical_reconstruction": "native_point_Q; partial_cells_piecewise_linear_v1",
        "vertical_quadrature": "native_full_cells; split_two_point_Gauss_partial_cells_v1",
        "boundary_policy": "atmospheric_fixed_slab_or_clipped_top_surface_v2",
        "boundary_motion_tendency": "q_s_b = D_t max(sp, top); physical q_s unchanged",
        "boundary_temperature_policy": "central_time_T2m_even_when_surface_above_top",
        "boundary_temperature_warning": "Surface temperature can misrepresent gained/lost atmosphere during crossings, especially when terrain is far above the top; exposure is not an error bound.",
        "time_derivative": "centered_hourly_endpoints_excluded",
        "horizontal_exposure_interpretation": INDICATOR,
        "geometry_tolerance_ulps": 64,
    }
    out.update(advection_components.gradient_component_metadata())
    if core is not None and support is not None:
        out["gradient_core_levels_pa"] = json.dumps(core.level.values.tolist())
        out["gradient_support_levels_pa"] = json.dumps(support.level.values.tolist())
        out["gradient_core_support_indices"] = json.dumps(
            [int(support.get_index("level").get_loc(p)) for p in core.level.values]
        )
        out["surface_source_attributes"] = json.dumps(
            {key: dict(support[key].attrs) for key in ("T2m", "u10", "v10")},
            sort_keys=True,
            default=str,
        )
    return out


def _plain(array):
    return array.reset_coords(drop=True)


def _require_close(actual, expected, *, scale, message):
    tolerance = 64 * np.finfo(np.float64).eps * scale
    if not bool((np.abs(actual - expected) <= tolerance).all().compute()):
        raise ValueError(message)


def validate_comparison_inputs(core, halo, support, domain):
    """Reject unsupported geometry and missing constraints before reference arithmetic."""
    from src_arco.contracts import require_hourly_time

    if support.attrs.get("ehb_velocity_storage") == "wall_only":
        raise ValueError("Gradient comparison requires real full-cube interior winds.")
    for ds in (core, halo, support):
        require_hourly_time(ds)
        if not ds.get_index("time").equals(core.get_index("time")):
            raise ValueError(
                "Comparison views must have identical hourly time samples."
            )
    if core.sizes["time"] < 3:
        raise ValueError("Gradient comparison requires at least three hourly samples.")
    for name in ("sp", "T2m", "u10", "v10"):
        if name not in halo or not bool(np.isfinite(halo[name]).all().compute()):
            raise ValueError(f"Missing finite surface field {name}.")
    bound = (
        float(domain.zg_bottom_pressure)
        if domain.zg_bottom == "pressure_level"
        else domain.zg_top_pressure
    )
    if domain.zg_bottom == "pressure_level" and not bool(
        (halo.sp > bound).all().compute()
    ):
        raise ValueError(
            "Unsupported terrain-intersecting or crossing control boundary."
        )
    if not bool((core.sp > domain.zg_top_pressure).any(AREA_DIMS).all().compute()):
        raise ValueError(
            "Comparison requires positive occupied volume at every input time."
        )
    faces = [domain.zg_top_pressure]
    if domain.zg_bottom == "pressure_level":
        faces.append(domain.zg_bottom_pressure)
    if not np.isin(faces, core.level).all():
        raise ValueError("Legacy reference pressure faces must be native input levels.")
    if not np.isin(core.level, support.level).all():
        raise ValueError("Gradient support does not contain all reference core levels.")


def validate_comparison_geometry(core, halo, domain, surface, context):
    """Guard every supplied time, including centered-difference endpoints."""
    from src_arco.contracts import require_hourly_time

    require_hourly_time(halo)
    if core.sizes["time"] < 3:
        raise ValueError("Gradient comparison requires at least three hourly samples.")
    if not bool(np.isfinite(halo.sp).all().compute()):
        raise ValueError(
            "Comparison geometry requires finite surface pressure throughout the halo."
        )
    bound = (
        float(domain.zg_bottom_pressure)
        if domain.zg_bottom == "pressure_level"
        else domain.zg_top_pressure
    )
    if domain.zg_bottom == "pressure_level" and not bool(
        (halo.sp > bound).all().compute()
    ):
        raise ValueError(
            "Unsupported terrain-intersecting or crossing control boundary."
        )
    intervals = weights.occupied_pressure_intervals(core, domain, surface)
    intervals = intervals.reset_coords(drop=True)
    represented = _plain(context.ds_cell_volumes * context.ds_weights_volumes)
    area = _plain(context.ds_horizontal_cell_areas)
    measured_depth = represented / area
    _require_close(
        measured_depth,
        intervals.depth,
        scale=np.maximum(core.sp, 1),
        message="Occupied intervals differ from the reference cell weights.",
    )
    expected_depth = (
        (core.sp - domain.zg_top_pressure).clip(min=0)
        if domain.zg_bottom == "surface_pressure"
        else xr.ones_like(core.sp) * (bound - domain.zg_top_pressure)
    )
    _require_close(
        intervals.depth.sum("level"),
        expected_depth,
        scale=np.maximum(core.sp, 1),
        message="Comparison requires full represented depth; capped surface volumes are deferred.",
    )
    geometric = (area * expected_depth).sum(AREA_DIMS)
    _require_close(
        context.domain_volume,
        geometric,
        scale=geometric,
        message="Represented and geometric comparison volumes differ.",
    )
    if not bool((context.domain_volume > 0).all().compute()):
        raise ValueError("Comparison requires positive occupied volume.")
    return intervals, represented, area


def compute_surface_omega(surface_state, sp):
    q_s = terms.compute_time_derivative(sp.rename("sp"))
    slopes = derivatives.horizontal_scalar_gradient(sp)
    omega = (
        q_s + surface_state.u_surface * slopes.dx + surface_state.v_surface * slopes.dy
    )
    return xr.Dataset({"q_s": q_s, "omega_surface_kinematic": omega.sel(time=q_s.time)})


def compute_surface_boundary_motion(sp, top_pressure):
    """Clipped column motion, kept separate from physical surface kinematics.

    Classify the complete centered stencil. A column empty at its center can
    still gain or lose atmospheric volume between the endpoints.
    """
    effective = sp.clip(min=float(top_pressure))
    q_s_b = terms.compute_time_derivative(effective.rename("sp_boundary"))
    occupied = sp > top_pressure
    previous = occupied.shift(time=1, fill_value=False)
    following = occupied.shift(time=-1, fill_value=False)
    crossing = (occupied != previous) | (occupied != following)
    return xr.Dataset(
        {
            "q_s_b": q_s_b,
            "empty": ~occupied.sel(time=q_s_b.time),
            "crossing": crossing.sel(time=q_s_b.time),
            "pressure_deficit": (top_pressure - sp).clip(min=0).sel(time=q_s_b.time),
        }
    )


def compute_native_horizontal_advection(core, halo, mean):
    theta = _plain(halo.T.astype("float64") - mean)
    gradients = derivatives.horizontal_scalar_gradient(theta).sel(
        lat=core.lat, lon=core.lon
    )
    zonal = -_plain(core.u) * gradients.dx
    meridional = -_plain(core.v) * gradients.dy
    exposure = derivatives.horizontal_stencil_exposure(halo.level, halo.sp).sel(
        lat=core.lat, lon=core.lon
    )
    return xr.Dataset(
        {"zonal": zonal, "meridional": meridional, "horizontal": zonal + meridional}
    ), exposure


def compute_horizontal_exposure_diagnostics(horizontal, exposure, measure, volume):
    out = {}
    for direction, mask_name in (
        ("horizontal", "union"),
        ("zonal", "zonal"),
        ("meridional", "meridional"),
    ):
        integrand, mask = horizontal[direction], exposure[mask_name]
        prefix = f"{direction}_terrain"
        out[f"{direction}_gradient_advection_term"] = covered_integral(
            integrand, measure, dims=VOLUME_DIMS
        )
        out[f"{prefix}_affected_volume"] = (measure * mask).sum(VOLUME_DIMS)
        out[f"{prefix}_affected_volume_percent"] = (
            100 * out[f"{prefix}_affected_volume"] / volume
        )
        for label, part in (("affected", mask), ("unaffected", ~mask)):
            out[f"{prefix}_{label}_advection_term"] = covered_integral(
                integrand, measure.where(part, 0), dims=VOLUME_DIMS
            )
        numerator = covered_integral(
            abs(integrand), measure.where(mask, 0), dims=VOLUME_DIMS
        )
        denominator = covered_integral(abs(integrand), measure, dims=VOLUME_DIMS)
        out[f"{prefix}_affected_absolute_advection_term"] = numerator
        out[f"{direction}_absolute_advection_term"] = denominator
        out[f"{prefix}_affected_absolute_percent"] = (
            100 * numerator / denominator.where(denominator > 0)
        )
    # Preserve reasons separately, since donor and center masks overlap.
    for reason in (
        "center_underground",
        "zonal_donor_underground",
        "meridional_donor_underground",
    ):
        out[f"horizontal_{reason}_volume"] = (measure * exposure[reason]).sum(
            VOLUME_DIMS
        )
    return xr.Dataset(out)


def _vertical_integrands(
    core, support, mean, intervals, surface_state, surface_omega, domain, policy
):
    selected = support.sel(
        lat=core.lat, lon=core.lon, time=surface_omega.time
    ).reset_coords(drop=True)
    selected = selected.rename(level="support_level")
    theta = selected.T - mean
    layout = surface_reconstruction._prepare_vertical_layout(
        selected.support_level.values,
        core.level.values,
        _plain(core.p_end).values,
        _plain(core.p_start).values,
    )
    inputs = [
        theta,
        selected.w,
        intervals.top,
        intervals.bottom,
        _plain(core.sp),
        surface_state.theta_surface,
        surface_omega,
    ]
    # Join only the short pressure axis. Never join the time axis or a year cube.
    inputs = [
        a.chunk({d: -1 for d in ("level", "support_level") if d in a.dims})
        if a.chunks is not None
        else a
        for a in inputs
    ]
    inputs = xr.unify_chunks(*inputs)
    result = xr.apply_ufunc(
        surface_reconstruction.vertical_block_integrands,
        *inputs,
        input_core_dims=[["support_level"]] * 2 + [["level"]] * 2 + [[]] * 3,
        output_core_dims=[["level"]] * 6 + [[]] * 3 + [["level"]] * 3,
        kwargs={
            "layout": layout,
            "surface": domain.zg_bottom == "surface_pressure",
            "separation_pa": policy.minimum_surface_separation_pa,
        },
        vectorize=False,
        dask="parallelized",
        output_dtypes=[np.float64] * 12,
        join="exact",
    )
    names = (
        "heat",
        "weighted_divergence",
        "order",
        "boundary_override",
        "donor_low",
        "donor_high",
        "surface_donor_gap",
        "collision_count",
        "native_surface_omega",
        "stencil_type",
        "donor_separation",
        "spacing_ratio",
    )
    return xr.Dataset(dict(zip(names, result)))


def compute_gradient_advection(core, halo, support, domain, surface, context, policy):
    if support.attrs.get("ehb_velocity_storage") == "wall_only":
        raise ValueError("Gradient comparison requires real full-cube interior winds.")
    intervals, measure, area = validate_comparison_geometry(
        core, halo, domain, surface, context
    )
    # The shared legacy S/C still use native centers, including cut cells.
    # Reject missing centers instead of inheriting the legacy skip-NaN sum.
    for name in ("T", "w"):
        if not bool((np.isfinite(core[name]) | (measure == 0)).all().compute()):
            raise ValueError(f"Missing {name} at an occupied common-budget center.")
    state_halo = surface_reconstruction.build_surface_state(halo, context.T_domain_avg)
    motion = compute_surface_omega(state_halo, _plain(halo.sp)).sel(
        lat=core.lat, lon=core.lon
    )
    time = context.dT_dt.time
    core_t = core.sel(time=time)
    mean = context.T_domain_avg.sel(time=time)
    horizontal, exposure = compute_native_horizontal_advection(
        core_t, halo.sel(time=time), mean
    )
    intervals, measure = intervals.sel(time=time), measure.sel(time=time)
    if domain.zg_bottom == "pressure_level" and bool(
        (exposure.union & (measure > 0)).any().compute()
    ):
        raise ValueError(
            "Fixed-slab control has underground native horizontal donors or centers."
        )
    volume = context.domain_volume.sel(time=time)
    out = compute_horizontal_exposure_diagnostics(horizontal, exposure, measure, volume)
    surface_state = state_halo.sel(time=time, lat=core.lat, lon=core.lon)
    vertical = _vertical_integrands(
        core_t,
        support,
        mean,
        intervals,
        surface_state,
        motion.omega_surface_kinematic,
        domain,
        policy,
    )
    gv = covered_integral(
        vertical.heat,
        measure,
        dims=VOLUME_DIMS,
        name="vertical_gradient_advection_term",
    )
    if domain.zg_bottom == "surface_pressure":
        # Retain the physical tendency's halo-first operation order. Cropping
        # before D_t can regroup Dask reductions even when clipping is inactive.
        boundary = compute_surface_boundary_motion(
            _plain(halo.sp), domain.zg_top_pressure
        ).sel(lat=core.lat, lon=core.lon)
        boundary_heat = surface_state.theta_surface * boundary.q_s_b
        bp = covered_integral(boundary_heat, area, dims=AREA_DIMS)
        volume_tendency_expected = covered_integral(
            boundary.q_s_b, area, dims=AREA_DIMS
        )
        for label in ("empty", "crossing"):
            out[f"surface_top_{label}_area"] = (area * boundary[label]).sum(AREA_DIMS)
            out[f"surface_top_{label}_area_percent"] = (
                100 * out[f"surface_top_{label}_area"] / area.sum(AREA_DIMS)
            )
        out["surface_top_crossing_boundary_term"] = covered_integral(
            boundary_heat, area * boundary.crossing, dims=AREA_DIMS
        )
        out["surface_top_crossing_absolute_boundary_term"] = covered_integral(
            abs(boundary_heat), area * boundary.crossing, dims=AREA_DIMS
        )
        out["surface_top_pressure_deficit_max"] = boundary.pressure_deficit.max(
            AREA_DIMS
        )
    else:
        bp = xr.zeros_like(mean)
        volume_tendency_expected = xr.zeros_like(mean)
        for name in (
            "empty_area",
            "empty_area_percent",
            "crossing_area",
            "crossing_area_percent",
            "crossing_boundary_term",
            "crossing_absolute_boundary_term",
            "pressure_deficit_max",
        ):
            out[f"surface_top_{name}"] = xr.zeros_like(mean)
    _require_close(
        context.dV_dt,
        volume_tendency_expected,
        scale=volume / 3600,
        message="Volume tendency does not match the declared boundary geometry.",
    )
    out["vertical_gradient_advection_term"] = gv
    out["gradient_advection_term"] = out.horizontal_gradient_advection_term + gv
    out["surface_anomaly_motion_term"] = bp
    out["gradient_advection_with_boundary_term"] = out.gradient_advection_term + bp
    out["boundary_volume_tendency"] = volume_tendency_expected
    out["boundary_volume_tendency_defect"] = context.dV_dt - volume_tendency_expected
    out["storage_product_rule_defect"] = context.dT_dt - context.dT_dt_2
    for name, mask in (
        ("occupied_underground_center", intervals.center_underground),
        ("surface_cut", intervals.surface_cut),
        ("overflow", intervals.overflow),
        ("vertical_boundary_reconstruction", vertical.boundary_override > 0),
        ("vertical_reduced_order", vertical.order == 1),
        ("vertical_centered_Q", vertical.stencil_type == 1),
        ("vertical_one_sided_Q", vertical.stencil_type == 2),
        ("vertical_two_node", vertical.stencil_type == 3),
    ):
        out[f"{name}_volume"] = (measure * mask).sum(VOLUME_DIMS)
        out[f"{name}_volume_percent"] = 100 * out[f"{name}_volume"] / volume
    out["vertical_surface_donor_gap_min"] = vertical.surface_donor_gap.min(AREA_DIMS)
    out["vertical_surface_donor_gap_max"] = vertical.surface_donor_gap.max(AREA_DIMS)
    out["vertical_donor_pressure_min"] = vertical.donor_low.where(measure > 0).min(
        VOLUME_DIMS
    )
    out["vertical_donor_pressure_max"] = vertical.donor_high.where(measure > 0).max(
        VOLUME_DIMS
    )
    out["vertical_donor_span_max"] = (vertical.donor_high - vertical.donor_low).max(
        VOLUME_DIMS
    )
    out["vertical_donor_separation_min"] = vertical.donor_separation.where(
        measure > 0
    ).min(VOLUME_DIMS)
    out["vertical_stencil_spacing_ratio_max"] = vertical.spacing_ratio.max(VOLUME_DIMS)
    out["vertical_surface_collision_count"] = vertical.collision_count.sum(AREA_DIMS)
    out["vertical_raw_underground_donor_volume"] = xr.zeros_like(volume)
    out["gradient_missing_volume"] = xr.zeros_like(volume)
    out["gradient_covered_volume"] = volume
    out["boundary_motion_covered_area"] = xr.ones_like(mean) * area.sum(AREA_DIMS)
    occupied_columns = (measure > 0).any("level")
    diagnostic_area = (
        area
        if bool(occupied_columns.all().compute())
        else area.where(occupied_columns, 0)
    )
    out["surface_omega_diagnostic_area"] = xr.ones_like(mean) * diagnostic_area.sum(
        AREA_DIMS
    )
    mismatch = vertical.native_surface_omega - motion.omega_surface_kinematic
    out["surface_omega_native_minus_kinematic_mean"] = (
        covered_integral(mismatch, diagnostic_area, dims=AREA_DIMS)
        / out.surface_omega_diagnostic_area
    )
    out["surface_omega_native_minus_kinematic_rms"] = np.sqrt(
        covered_integral(mismatch**2, diagnostic_area, dims=AREA_DIMS)
        / out.surface_omega_diagnostic_area
    )
    out["surface_omega_kinematic_minus_qs_mean"] = (
        covered_integral(
            motion.omega_surface_kinematic - motion.q_s, diagnostic_area, dims=AREA_DIMS
        )
        / out.surface_omega_diagnostic_area
    )
    out["native_surface_boundary_defect_term"] = (
        covered_integral(
            surface_state.theta_surface * mismatch, diagnostic_area, dims=AREA_DIMS
        )
        if domain.zg_bottom == "surface_pressure"
        else xr.zeros_like(mean)
    )
    # Spherical divergence has a different meridional metric from scalar gradients.
    wind_halo = halo.sel(time=time).reset_coords(drop=True)
    cosine = np.cos(np.deg2rad(wind_halo.lat))
    div_h = (
        derivatives.coordinate_derivative(wind_halo.u, "lon")
        + derivatives.coordinate_derivative(wind_halo.v * cosine, "lat")
    ) / (R_earth * cosine)
    div_h = div_h.sel(lat=core.lat, lon=core.lon)
    out["temperature_weighted_divergence_term"] = covered_integral(
        (core_t.T - mean) * div_h + vertical.weighted_divergence,
        measure,
        dims=VOLUME_DIMS,
    )
    out["kinematic_surface_boundary_defect_term"] = xr.zeros_like(mean)
    out = out.reset_coords(drop=True)
    return register_comparison_units(out)


def compute_gradient_advection_batched(
    core, halo, support, domain, surface, context, policy, *, batch_hours=168
):
    """Bound intermediate memory, keeping centered time stencils across batches."""
    if type(batch_hours) is not int or batch_hours < 1:
        raise ValueError("Gradient batch_hours must be a positive integer.")
    output_time = context.dT_dt.time
    if not output_time.to_index().equals(core.time[1:-1].to_index()):
        raise ValueError("Gradient batching requires the complete centered time axis.")
    derivative_fields = {
        "d_dt_T",
        "dV_dt",
        "dV_dt_true",
        "dT_dt",
        "dT_dt_2",
        "volume_change_storage_term",
        "adiabatic_term",
    }
    outputs = []
    for start in range(0, output_time.size, batch_hours):
        stop = min(start + batch_hours, output_time.size)
        times = output_time.isel(time=slice(start, stop))
        # Original input endpoints are retained for every centered output hour.
        input_times = core.time.isel(time=slice(start, stop + 2))
        values = {}
        for field in fields(context):
            value = getattr(context, field.name)
            if "time" in value.dims:
                value = value.sel(
                    time=times if field.name in derivative_fields else input_times
                )
            values[field.name] = value
        output = compute_gradient_advection(
            core.sel(time=input_times),
            halo.sel(time=input_times),
            support.sel(time=input_times),
            domain,
            surface,
            replace(context, **values),
            policy,
        ).compute()
        if not output.get_index("time").equals(times.to_index()):
            raise ValueError("Gradient batching changed centered output coverage.")
        outputs.append(output)
        print(
            f"Gradient Q: completed {stop}/{output_time.size} hourly outputs",
            flush=True,
        )
    return xr.concat(outputs, dim="time", join="exact", compat="equals")


def register_comparison_units(ds):
    """Deliberate derived attributes; never inherit raw variable units."""
    for name in ds.data_vars:
        units = HEAT_UNITS
        if name.endswith("_percent"):
            units = "%"
        elif name.endswith("_volume") or name == "domain_volume":
            units = "m2 Pa"
        elif name.endswith("_area"):
            units = "m2"
        elif (
            "donor_" in name and name.endswith(("_min", "_max"))
        ) or name == "surface_top_pressure_deficit_max":
            units = "Pa"
        elif name.endswith("_count") or name == "vertical_stencil_spacing_ratio_max":
            units = "1"
        elif name.startswith("surface_omega_"):
            units = "Pa s-1"
        elif (
            name.startswith(("boundary_volume_tendency", "mass_surface_contribution_"))
            or name == "net_mass_advection_surface"
        ):
            units = "m2 Pa s-1"
        ds[name].attrs = {"long_name": name.replace("_", " "), "units": units}
        if "terrain" in name:
            ds[name].attrs["interpretation"] = INDICATOR
        if name.endswith("affected_absolute_percent"):
            ds[name].attrs["denominator_policy"] = (
                "NaN exactly when total absolute contribution is zero"
            )
    return ds


def assemble_advection_comparison(
    reference, core, halo, support, domain, surface, context, spec
):
    extra = compute_gradient_advection_batched(
        core, halo, support, domain, surface, context, spec.gradient
    )
    extra["advection_flux_no_surface"] = reference.advection_term
    gradient = extra.gradient_advection_with_boundary_term
    extra["gradient_diabatic_term"] = (
        reference.dT_dt - gradient - reference.adiabatic_term
    )
    extra["advection_method_difference"] = reference.advection_term - gradient
    identity_difference = extra.advection_method_difference
    if spec.include_surface_flux:
        adjusted = terms.calculate_face_advection(
            core,
            halo,
            context.T_domain_avg,
            context.ds_cell_areas,
            context.ds_weights_areas,
            domain,
            SurfaceBehaviour(surface.allow_bottom_overflow, True, "combined"),
        ).sel(time=reference.time)
        extra["advection_flux_surface"] = adjusted.net_heat_advection
        extra["net_mass_advection_surface"] = adjusted.net_mass_advection
        for face in ("west", "east", "south", "north", "top", "bottom"):
            for original, new in (
                ("flux_contribution", "flux_surface_contribution"),
                ("mass_flux_contribution", "mass_surface_contribution"),
            ):
                if f"{original}_{face}" in adjusted:
                    extra[f"{new}_{face}"] = adjusted[f"{original}_{face}"]
        extra["diabatic_flux_surface"] = (
            reference.dT_dt - extra.advection_flux_surface - reference.adiabatic_term
        )
        extra["flux_surface_effect"] = (
            extra.advection_flux_surface - reference.advection_term
        )
        extra["surface_advection_method_difference"] = (
            extra.advection_flux_surface - gradient
        )
        identity_difference = extra.surface_advection_method_difference
    extra["advection_discrete_identity_defect"] = (
        identity_difference
        + extra.temperature_weighted_divergence_term
        - extra.kinematic_surface_boundary_defect_term
    )
    extra = advection_components.annotate_gradient_components(
        register_comparison_units(extra)
    )
    out = xr.merge([reference, extra], join="exact", compat="equals")
    out.attrs.update(comparison_metadata(spec, core=core, support=support))
    out.attrs["comparison_reference_variables"] = json.dumps(
        sorted(reference.data_vars)
    )
    out.attrs["comparison_reference_global_attributes"] = json.dumps(
        reference.attrs, sort_keys=True
    )
    return out
