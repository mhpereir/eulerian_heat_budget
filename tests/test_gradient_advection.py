"""Independent mathematical controls and explicitly labeled contract checks."""

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

from src import budget, config, derivatives, gradient_advection, grid, integrals, specs
from src import surface_reconstruction as reconstruction


def atmosphere(*, surface=False, moving=False, slope=2e-4):
    time = np.arange("2021-06-01T00", "2021-06-01T07", dtype="datetime64[h]")
    p = np.array(
        [
            100000.0,
            92500.0,
            85000.0,
            70000.0,
            60000.0,
            50000.0,
            40000.0,
            30000.0,
            20000.0,
        ]
    )
    lat = np.arange(40.0, 47.0)
    lon = np.arange(-126.0, -119.0)
    shape = (len(time), len(p), len(lat), len(lon))
    ds = xr.Dataset(coords={"time": time, "level": p, "lat": lat, "lon": lon})
    base = xr.DataArray(
        np.ones(shape), dims=("time", "level", "lat", "lon"), coords=ds.coords
    )
    sp = xr.ones_like(base.isel(level=0, drop=True)) * (
        91000.0 if surface else 105000.0
    )
    if moving:
        sp = sp + xr.DataArray(
            np.arange(len(time)) * 360.0, dims="time", coords={"time": time}
        )
    ds["sp"] = sp
    ds["T"] = (base * (270.0 + slope * ds.level)).assign_attrs(units="K")
    for name, value in (("u", 0.0), ("v", 0.0), ("w", 0.1 if moving else 0.0)):
        ds[name] = base * value
    ds["T2m"] = 270.0 + slope * sp
    ds["u10"], ds["v10"] = xr.zeros_like(sp), xr.zeros_like(sp)
    request = specs.DomainRequest(
        (40.0, 46.0, -126.0, -120.0),
        1,
        30000.0,
        "surface_pressure" if surface else "pressure_level",
        None if surface else 70000.0,
    )
    return ds, request


def calculation(ds, request, *, comparison=True, surface_flux=False, overflow=True):
    views = grid.build_budget_views(ds, request)
    behavior = specs.SurfaceBehaviour(
        overflow, surface_flux, "combined" if surface_flux else "none"
    )
    options = (
        {
            "comparison": specs.AdvectionComparisonSpec(),
            "gradient_support": views.support,
        }
        if comparison
        else {}
    )
    return budget.calculate_budget(
        views.core, views.halo, views.domain, behavior, True, "unused", False, **options
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("power", [0, 1, 2])
def test_q_nonuniform_analytic_derivatives(power, reverse):
    """Math: expected derivatives are analytic, including one-sided edges."""
    p = np.array([30000.0, 38000.0, 52500.0, 70000.0])
    if reverse:
        p = p[::-1]
    value = 270 + (p / 100000) ** power
    expected = (
        np.zeros_like(p) if power == 0 else power * (p / 100000) ** (power - 1) / 100000
    )
    npt.assert_allclose(
        derivatives.vertical_point_gradient(value, p), expected, atol=2e-17, rtol=1e-10
    )


def test_q_requires_declared_linear_fallback_and_distinct_nodes():
    """Contract and math: no silent fallback; linear slope has known units."""
    with pytest.raises(ValueError, match="three nodes"):
        derivatives.vertical_point_gradient([1.0, 3.0], [40000.0, 50000.0])
    npt.assert_allclose(
        derivatives.vertical_point_gradient(
            [1.0, 3.0], [40000.0, 50000.0], allow_two_nodes=True
        ),
        2e-4,
    )
    with pytest.raises(ValueError, match="distinct"):
        derivatives.vertical_point_gradient(
            [1.0, 3.0, 4.0], [40000.0, 40000.0, 50000.0]
        )


def test_horizontal_coordinate_linear_metric_and_chunk_invariance():
    """Math: gradients of a*longitude + b*latitude in radians, on a sphere."""
    ds, _ = atmosphere()
    field = (2 * np.deg2rad(ds.lon) + 3 * np.deg2rad(ds.lat)).broadcast_like(ds.T)
    gradient = derivatives.horizontal_scalar_gradient(field)
    expected_x = (2 / (config.R_earth * np.cos(np.deg2rad(ds.lat)))).broadcast_like(
        field
    )
    npt.assert_allclose(gradient.dx.transpose(*field.dims), expected_x, rtol=1e-12)
    npt.assert_allclose(gradient.dy, 3 / config.R_earth, rtol=1e-12)
    chunked = field.chunk({"time": 2, "level": 2, "lat": 1, "lon": 2})
    xrt.assert_allclose(
        derivatives.horizontal_scalar_gradient(chunked).compute(), gradient
    )


def test_strict_integral_never_drops_required_cells():
    """Contract: missing occupied volume is an error, zero-weight NaNs are harmless."""
    f = xr.DataArray([2.0, np.nan], dims="cell")
    w = xr.DataArray([3.0, 0.0], dims="cell")
    assert integrals.covered_integral(f, w, dims="cell") == 6
    with pytest.raises(ValueError, match="positive occupied"):
        integrals.covered_integral(f, w + 1, dims="cell")


def test_gauss_split_conserves_depth_and_integrates_polynomials():
    """Math: the exact integral of p^3 tests both knots and quadrature weights."""
    points, weight = reconstruction.partial_cell_quadrature(
        2.0, 7.0, np.array([1.0, 3.0, 5.0, 8.0])
    )
    npt.assert_allclose(weight.sum(), 5.0)
    npt.assert_allclose(np.sum(weight * points**3), (7.0**4 - 2.0**4) / 4)


@pytest.mark.parametrize(
    "surface,moving", [(False, False), (True, False), (True, True)]
)
def test_three_methods_share_exact_legacy_context(surface, moving):
    """Regression: off/on references are separate historical calls on identical views."""
    ds, request = atmosphere(surface=surface, moving=moving)
    result = calculation(ds, request)
    reference = calculation(ds, request, comparison=False)
    adjusted = calculation(ds, request, comparison=False, surface_flux=True)
    for name in reference.data_vars:
        xrt.assert_identical(result[name], reference[name])
    npt.assert_array_equal(result.advection_flux_surface, adjusted.advection_term)
    npt.assert_array_equal(result.diabatic_flux_surface, adjusted.diabatic_term)
    npt.assert_allclose(
        result.gradient_diabatic_term - result.diabatic_term,
        result.advection_method_difference,
        atol=1.0,
        rtol=1e-12,
    )


def test_moving_surface_linear_temperature_known_vertical_and_boundary_terms():
    """Physics: q_s=omega=0.1 Pa/s, T=270+alpha*p, and nonzero B'."""
    ds, request = atmosphere(surface=True, moving=True)
    result = calculation(ds, request)
    views = grid.build_budget_views(ds, request)
    area = grid.get_horizontal_cell_areas(views.core).sum().item()
    ps = ds.sp.isel(lat=0, lon=0, time=slice(1, -1)).values
    expected_gv = -0.1 * 2e-4 * area * (ps - 30000.0)
    expected_bp = area * (270.0 + 2e-4 * ps - result.T_domain_avg.values) * 0.1
    npt.assert_allclose(
        result.vertical_gradient_advection_term, expected_gv, rtol=2e-12
    )
    npt.assert_allclose(result.surface_anomaly_motion_term, expected_bp, rtol=2e-12)
    assert np.all(result.surface_anomaly_motion_term != 0)
    npt.assert_allclose(result.dV_dt, area * 0.1, rtol=2e-12)
    npt.assert_allclose(result.horizontal_gradient_advection_term, 0.0, atol=1e-6)


def test_fixed_slab_surface_variation_does_not_change_volume_or_add_boundary():
    """Physics: pressure below a fixed slab can move without changing its volume."""
    ds, request = atmosphere(moving=True)
    result = calculation(ds, request)
    npt.assert_array_equal(result.dV_dt, 0.0)
    npt.assert_array_equal(result.surface_anomaly_motion_term, 0.0)
    assert "flux_contribution_bottom" in result
    assert np.any(result.flux_contribution_bottom != 0)
    npt.assert_allclose(
        result.advection_term, result.gradient_advection_term, rtol=1e-12
    )


@pytest.mark.parametrize("case", ["fixed_crossing", "top_crossing", "cap"])
def test_geometry_guards_include_time_endpoints(case):
    """Contract: reject deferred control-boundary geometries explicitly."""
    ds, request = atmosphere(surface=case != "fixed_crossing")
    if case == "fixed_crossing":
        ds.sp[0, 0, 0] = 69000.0
    elif case == "top_crossing":
        ds.sp[0, 0, 0] = 29000.0
    else:
        ds.sp[:] = 110000.0
        ds.T2m[:] = 292.0
    with pytest.raises(ValueError, match="crossing|capped"):
        calculation(ds, request, overflow=case != "cap")


@pytest.mark.parametrize("curved", [False, True])
def test_horizontal_exposure_uses_buried_halo_donors_and_union(curved):
    """Physics dependency: a buried halo has zero own weight but affects core gradients."""
    ds, request = atmosphere(surface=True)
    ds.sp[:, :, 0] = 65000.0
    ds.sp[:, 0, :] = 65000.0
    ds.T2m[:] = 270 + 2e-4 * ds.sp
    if curved:
        ds["T"] = (
            (270 + 1e-9 * ds.level**2).broadcast_like(ds.T).assign_attrs(units="K")
        )
        ds["T2m"] = 270 + 1e-9 * ds.sp**2
    ds.u[:] = 5.0
    ds.v[:] = -2.0
    views = grid.build_budget_views(ds, request)
    context = budget.build_budget_context(
        views.core,
        views.halo,
        views.domain,
        specs.SurfaceBehaviour(True, False, "none"),
    )
    mean = context.T_domain_avg
    original, flags = gradient_advection.compute_native_horizontal_advection(
        views.core, views.halo, mean
    )
    npt.assert_allclose(original.horizontal, 0.0, atol=1e-17)
    changed = views.halo.copy(deep=True)
    changed["T"] = changed.T + xr.where(changed.level > changed.sp, 30.0, 0.0)
    altered, _ = gradient_advection.compute_native_horizontal_advection(
        views.core, changed, mean
    )
    difference = abs(altered.horizontal - original.horizontal) > 1e-15
    assert bool(difference.any())
    assert bool((~difference | flags.union).all())
    assert bool(flags.zonal.sel(lon=views.core.lon[0]).any())
    result = calculation(ds, request)
    assert bool(
        (
            result.horizontal_terrain_affected_volume
            <= result.zonal_terrain_affected_volume
            + result.meridional_terrain_affected_volume
        ).all()
    )
    npt.assert_allclose(
        result.horizontal_gradient_advection_term,
        result.horizontal_terrain_affected_advection_term
        + result.horizontal_terrain_unaffected_advection_term,
    )


def test_vertical_surface_profile_ignores_raw_underground_values_and_merges_collision():
    """Math: a surface constraint within 1 Pa replaces the inconsistent native donor."""
    p = np.array([100000.0, 90000.0, 70000.0, 50000.0])
    theta = 2e-4 * p
    wind = np.ones(4) * 0.1
    args = (
        np.array([90000.0]),
        np.array([80000.0]),
        np.array([90000.5]),
        np.array([80000.0]),
        np.array([95000.0]),
        90000.5,
        2e-4 * 90000.5,
        0.1,
    )
    result = reconstruction.vertical_column_integrands(
        p, theta, wind, *args, surface=True, separation_pa=1.0
    )
    theta[0], wind[0] = 1e10, 1e10
    changed = reconstruction.vertical_column_integrands(
        p, theta, wind, *args, surface=True, separation_pa=1.0
    )
    for a, b in zip(result, changed):
        npt.assert_array_equal(a, b)
    npt.assert_allclose(result[0], -0.1 * 2e-4)
    assert result[7] == 1.0


def test_comparison_chunks_preserve_all_outputs():
    """Regression: pressure, spatial and time seams preserve the numerical result."""
    ds, request = atmosphere(surface=True, moving=True)
    reference = calculation(ds, request)
    candidate = calculation(
        ds.chunk({"time": 2, "level": 2, "lat": 2, "lon": 2}), request
    )
    for name in reference:
        npt.assert_allclose(
            candidate[name], reference[name], rtol=1e-11, atol=1.0, equal_nan=True
        )


def test_unsupported_method_is_rejected():
    with pytest.raises(ValueError, match="vertical_method"):
        specs.GradientAdvectionSpec(vertical_method="I")


def test_uniform_temperature_vanishes_with_moving_boundary():
    """Physics limiting case: consistent uniform native/surface T has no anomaly transport."""
    ds, request = atmosphere(surface=True, moving=True, slope=0.0)
    result = calculation(ds, request)
    for name in (
        "advection_flux_no_surface",
        "advection_flux_surface",
        "horizontal_gradient_advection_term",
        "vertical_gradient_advection_term",
        "surface_anomaly_motion_term",
    ):
        npt.assert_allclose(result[name] / result.domain_volume, 0.0, atol=1e-15)


def test_exposure_absolute_sums_and_union_survive_cancellation():
    """Math: affected volume and absolute contribution are 40%, while net heat cancels."""
    field = xr.DataArray([[[[1.0, -1.0]]]], dims=("time", "level", "lat", "lon"))
    measure = xr.DataArray([[[[2.0, 3.0]]]], dims=field.dims)
    mask = xr.DataArray([[[[True, False]]]], dims=field.dims)
    flags = xr.Dataset(
        {
            name: mask
            for name in (
                "union",
                "zonal",
                "meridional",
                "center_underground",
                "zonal_donor_underground",
                "meridional_donor_underground",
            )
        }
    )
    volume = xr.DataArray([5.0], dims="time")
    horizontal = xr.Dataset(
        {"zonal": field, "meridional": field * 0.0, "horizontal": field}
    )
    out = gradient_advection.compute_horizontal_exposure_diagnostics(
        horizontal, flags, measure, volume
    )
    npt.assert_array_equal(out.horizontal_terrain_affected_volume_percent, [40.0])
    npt.assert_array_equal(out.horizontal_terrain_affected_absolute_percent, [40.0])
    npt.assert_array_equal(out.horizontal_gradient_advection_term, [-1.0])
    horizontal["meridional"] = -field
    horizontal["horizontal"] = xr.zeros_like(field)
    cancelled = gradient_advection.compute_horizontal_exposure_diagnostics(
        horizontal, flags, measure, volume
    )
    assert np.isnan(cancelled.horizontal_terrain_affected_absolute_percent.item())
    npt.assert_array_equal(cancelled.zonal_absolute_advection_term, [5.0])
    npt.assert_array_equal(cancelled.meridional_absolute_advection_term, [5.0])


@pytest.mark.parametrize("ps", [88000.0, 90000.0, 91000.0, 95000.0, 104000.0, 108000.0])
def test_both_cut_cells_coincidences_and_overflow_have_known_linear_integral(ps):
    """Math: retain all occupied depth, including underground centers and overflow."""
    ds, request = atmosphere(surface=True)
    ds.sp[:] = ps
    ds.T2m[:] = 270.0 + 2e-4 * ps
    # Native omega vanishes at the stationary material surface, and varies linearly.
    ds["w"] = (1e-6 * (ds.level - ps)).broadcast_like(ds.w)
    result = calculation(ds, request)
    area = (
        grid.get_horizontal_cell_areas(grid.build_budget_views(ds, request).core)
        .sum()
        .item()
    )
    # Integral of -alpha*beta*(p-ps) from pt to ps.
    expected = 2e-4 * 1e-6 * area * (ps - request.zg_top_pressure) ** 2 / 2
    # Nonuniform full-cell native quadrature is not exact for p. Compute its
    # independent geometric first-moment bias, leaving cut cells analytic.
    views = grid.build_budget_views(ds, request)
    bias = 0.0
    for center, low, high in zip(
        views.core.level.values, views.core.p_end.values, views.core.p_start.values
    ):
        if low >= request.zg_top_pressure and high <= ps:
            bias += (center - (low + high) / 2) * (high - low)
    expected -= 2e-4 * 1e-6 * area * bias
    npt.assert_allclose(result.vertical_gradient_advection_term, expected, rtol=3e-12)
    npt.assert_allclose(
        result.domain_volume, area * (ps - request.zg_top_pressure), rtol=1e-14
    )


def test_kinematic_omega_uses_surface_slope_without_height_adjustment():
    """Physics: q_s differs from fluid omega over a sloping pressure surface."""
    ds, _ = atmosphere(surface=True, moving=True)
    ds["sp"] = (
        ds.sp
        + 1200 * np.deg2rad(ds.lon - ds.lon.mean())
        + 800 * np.deg2rad(ds.lat - ds.lat.mean())
    )
    ds.u10[:] = 5.0
    ds.v10[:] = -3.0
    state = reconstruction.build_surface_state(ds, xr.zeros_like(ds.time, dtype=float))
    motion = gradient_advection.compute_surface_omega(state, ds.sp)
    expected = (
        0.1
        + 5 * 1200 / (config.R_earth * np.cos(np.deg2rad(ds.lat)))
        - 3 * 800 / config.R_earth
    )
    npt.assert_allclose(
        motion.omega_surface_kinematic,
        expected.broadcast_like(motion.omega_surface_kinematic),
        atol=2e-14,
    )
    npt.assert_allclose(motion.q_s, 0.1, atol=1e-14)


def test_nonzero_continuity_defect_explains_manufactured_flux_difference():
    """Physics: prescribed divergence correlated with T' gives A-G=-M, not zero."""
    ds, request = atmosphere()
    x = ds.lon - ds.lon.mean()
    ds["T"] = (280 + x).broadcast_like(ds.T).assign_attrs(units="K")
    ds["w"] = (1e-7 * x * ds.level).broadcast_like(ds.w)
    ds.T2m[:] = 280 + x
    result = calculation(ds, request)
    assert bool((result.temperature_weighted_divergence_term > 0).all())
    npt.assert_allclose(
        result.advection_method_difference,
        -result.temperature_weighted_divergence_term,
        rtol=1e-12,
    )


def test_dry_adiabatic_cancellation_converges_to_independent_exact_compression():
    """Convergence: Q approaches analytic kappa*T/p, without sharing its derivative."""
    kappa = config.R_value / config.cp
    errors = []
    for n in (21, 41, 81):
        p = np.linspace(30000.0, 100000.0, n)
        temperature = 300 * (p / 100000) ** kappa
        exact_compression = 0.1 * kappa * temperature / p
        vertical_advection = -0.1 * derivatives.vertical_point_gradient(temperature, p)
        errors.append(np.max(abs(vertical_advection + exact_compression)))
    assert errors[1] < errors[0] / 3
    assert errors[2] < errors[1] / 3


def test_legacy_surface_donor_switch_is_characterized_not_smoothed():
    """Regression/math: preserve the accepted jump from 0.5*(above+surface) to center."""
    from src.terms import _adjust_surface_field

    ds, request = atmosphere(surface=True)
    views = grid.build_budget_views(ds, request)
    field = views.halo.T.copy(deep=True)
    field.loc[{"level": 92500.0}] = 290.0
    field.loc[{"level": 85000.0}] = 280.0
    surface_value = xr.full_like(views.halo.sp, 300.0)
    behavior = specs.SurfaceBehaviour(True, True, "combined")
    values = []
    for pressure in (92499.999, 92500.0, 92500.001):
        adjusted = _adjust_surface_field(
            field,
            surface_value,
            xr.full_like(views.halo.sp, pressure),
            views.domain,
            behavior,
        )
        values.append(adjusted.sel(level=92500.0).isel(time=0, lat=0, lon=0).item())
    npt.assert_allclose(values[:2], [290.0, 290.0])
    # Choose a non-cancelling center value to expose the actual discontinuity.
    field.loc[{"level": 92500.0}] = 286.0
    low = _adjust_surface_field(
        field,
        surface_value,
        xr.full_like(views.halo.sp, 92500.0),
        views.domain,
        behavior,
    )
    high = _adjust_surface_field(
        field,
        surface_value,
        xr.full_like(views.halo.sp, 92500.001),
        views.domain,
        behavior,
    )
    npt.assert_allclose(low.sel(level=92500.0), 290.0)
    npt.assert_allclose(high.sel(level=92500.0), 286.0, atol=2e-6)


def test_missing_surface_sparse_winds_and_positive_weight_missing_inputs_fail():
    ds, request = atmosphere(surface=True)
    with pytest.raises(ValueError, match="surface field"):
        calculation(ds.assign(T2m=ds.T2m * np.nan), request)
    sparse = ds.assign_attrs(ehb_velocity_storage="wall_only")
    with pytest.raises(ValueError, match="full-cube"):
        calculation(sparse, request)
    missing = ds.copy(deep=True)
    missing.u.loc[{"level": 70000.0, "lat": 43.0, "lon": -123.0}] = np.nan
    with pytest.raises(ValueError, match="positive occupied"):
        calculation(missing, request)
