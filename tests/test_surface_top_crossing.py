"""Independent geometry and heat integrals for clipped surface-top crossings."""

from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt
from test_gradient_advection import atmosphere, calculation
from vertical_kernel_reference_cases import (
    make_vertical_kernel_case,
    run_scalar_reference,
)

from scripts import validate_budget_artifacts as validator
from src import (
    budget,
    gradient_advection,
    grid,
    integrals,
    specs,
    surface_reconstruction,
)


def crossing_case(reverse=False):
    ds, request = atmosphere(surface=True, slope=0.0)
    request = replace(request, zg_top_pressure=70000.0)
    pressures = np.array(
        [71000.0, 69500.0, 69000.0, 70500.0, 71000.0, 71500.0, 72000.0]
    )
    if reverse:
        pressures = pressures[::-1]
    ds.sp[:, 3, 3] = pressures
    ds.T2m[:] = 280.0
    return ds, request


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_crossing_volume_and_temperature_weighted_boundary(reverse, chunked):
    """Lost/gained depth is known, including B' at an empty central hour."""
    ds, request = crossing_case(reverse)
    if chunked:
        ds = ds.chunk({"time": 2, "lat": 3, "lon": 3, "level": 3})
    result = calculation(ds, request).compute()
    assert np.isnan(result.abs_mass_advection_residual_fraction).all()
    views = grid.build_budget_views(ds, request)
    area = grid.get_horizontal_cell_areas(views.core).sel(lat=43.0, lon=-123.0).item()
    # Independently enumerated endpoint depth changes, in Pa per two hours.
    changes = np.array([-1000.0, 500.0, 1000.0, 1000.0, 1000.0])
    if reverse:
        changes = -changes[::-1]
    expected_motion = area * changes / 7200
    npt.assert_allclose(result.dV_dt, expected_motion, rtol=3e-11)
    npt.assert_allclose(result.boundary_volume_tendency, expected_motion, rtol=1e-14)
    npt.assert_allclose(
        result.surface_anomaly_motion_term, 10 * expected_motion, rtol=3e-12
    )
    npt.assert_allclose(
        result.surface_top_crossing_boundary_term,
        result.surface_anomaly_motion_term.where(
            result.surface_top_crossing_area > 0, 0
        ),
    )
    empty = ds.sp.sel(lat=43.0, lon=-123.0).isel(time=slice(1, -1)).compute() <= 70000
    assert bool((abs(result.surface_anomaly_motion_term.where(empty, 0)) > 0).any())
    npt.assert_array_equal(result.vertical_gradient_advection_term.where(empty, 0), 0.0)
    npt.assert_allclose(result.surface_top_empty_area, area * empty, rtol=1e-15)
    # At 705 hPa: linear T rises 10 K, omega rises 0 -> physical q_s.
    # Integral of their product is -A * 10 * q_s / 2, independent of layer thickness.
    index = 3
    expected_q = (2000.0 if not reverse else -2000.0) / 7200
    npt.assert_allclose(
        result.vertical_gradient_advection_term.sel(time=ds.time[index]),
        -area * 10 * expected_q / 2,
        rtol=3e-12,
    )
    validator._validate_comparison_dataset(result)


def test_physical_surface_omega_is_not_clipped_at_crossing():
    """An occupied central column still needs the physical endpoint tendency."""
    ds, request = crossing_case()
    state = surface_reconstruction.build_surface_state(
        ds, xr.zeros_like(ds.time, dtype=float)
    )
    motion = gradient_advection.compute_surface_omega(state, ds.sp)
    boundary = gradient_advection.compute_surface_boundary_motion(
        ds.sp, request.zg_top_pressure
    )
    physical = motion.sel(lat=43.0, lon=-123.0, time=ds.time[3])
    clipped = boundary.sel(lat=43.0, lon=-123.0, time=ds.time[3])
    assert physical.q_s.item() == 2000 / 7200
    assert physical.omega_surface_kinematic.item() == 2000 / 7200
    assert clipped.q_s_b.item() == 1000 / 7200


@pytest.mark.parametrize("pressure", [70000.0, 69000.0, 1000.0])
def test_persistently_empty_column_has_no_heat_or_boundary_motion(pressure):
    """Zero occupied depth gives zero integrals, including exact top equality."""
    ds, request = crossing_case()
    ds.sp[:, 3, 3] = pressure
    result = calculation(ds, request).compute()
    npt.assert_array_equal(result.vertical_gradient_advection_term, 0.0)
    npt.assert_array_equal(result.surface_anomaly_motion_term, 0.0)
    npt.assert_array_equal(result.surface_top_crossing_area, 0.0)
    npt.assert_array_equal(result.surface_top_pressure_deficit_max, 70000.0 - pressure)
    validator._validate_comparison_dataset(result)


def test_empty_entire_domain_at_time_endpoint_is_rejected():
    ds, request = crossing_case()
    ds.sp[0, :, :] = 69000.0
    with pytest.raises(ValueError, match="positive occupied volume"):
        calculation(ds, request)


def test_crossing_small_time_batches_match_whole_stencil():
    ds, request = crossing_case()
    views = grid.build_budget_views(ds, request)
    surface = specs.SurfaceBehaviour(True, False, "none")
    context = budget.build_budget_context(views.core, views.halo, views.domain, surface)
    args = (
        views.core,
        views.halo,
        views.support,
        views.domain,
        surface,
        context,
        specs.GradientAdvectionSpec(),
    )
    expected = gradient_advection.compute_gradient_advection(*args).compute()
    actual = gradient_advection.compute_gradient_advection_batched(*args, batch_hours=2)
    xrt.assert_allclose(actual, expected, rtol=64 * np.finfo(float).eps, atol=0)


def test_artifact_validator_requires_crossing_exposure_and_temperature_policy():
    ds, request = crossing_case()
    result = calculation(ds, request).compute()
    with pytest.raises(
        validator.ArtifactValidationError, match="Missing comparison variables"
    ):
        validator._validate_comparison_dataset(
            result.drop_vars("surface_top_crossing_area")
        )
    broken = result.copy()
    broken.attrs["boundary_temperature_policy"] = "unspecified"
    with pytest.raises(validator.ArtifactValidationError, match="crossing-temperature"):
        validator._validate_comparison_dataset(broken)


@pytest.mark.parametrize("all_empty", [False, True])
def test_empty_vertical_columns_need_no_donors_or_surface_anchor(all_empty):
    """Missing unused samples cannot create heat or require a fictitious profile."""
    case = make_vertical_kernel_case(columns=3)
    selection = slice(None) if all_empty else slice(1, 2)
    case["bottom"][selection] = case["top"][selection]
    for name in ("theta", "omega", "theta_s", "omega_s"):
        case[name][selection] = np.nan
    case["sp"][selection] = 1.0
    layout = surface_reconstruction._prepare_vertical_layout(
        case["p"], case["core_p"], case["nominal_top"], case["nominal_bottom"]
    )
    actual = surface_reconstruction.vertical_block_integrands(
        *(
            case[name]
            for name in ("theta", "omega", "top", "bottom", "sp", "theta_s", "omega_s")
        ),
        layout=layout,
        surface=True,
        separation_pa=1.0,
        tile_columns=2,
    )
    scalar = run_scalar_reference(case)
    for index, (observed, expected) in enumerate(zip(actual, scalar)):
        npt.assert_allclose(observed, expected, rtol=2e-13, atol=1e-15, equal_nan=True)
        if index in (6, 8):
            assert np.isnan(observed[selection]).all()
        else:
            npt.assert_array_equal(observed[selection], 0.0)


def test_nonintersecting_boundary_preserves_halo_first_integral_exactly():
    """Regression: cropping before D_t changes Dask reduction grouping."""
    ds, request = atmosphere(surface=True)
    ds.sp.values[:] += np.random.default_rng(281).normal(size=ds.sp.shape) * 1000
    ds = ds.chunk({"time": 2, "level": 3, "lat": 3, "lon": 3})
    views = grid.build_budget_views(ds, request)
    surface = specs.SurfaceBehaviour(True, False, "none")
    context = budget.build_budget_context(views.core, views.halo, views.domain, surface)
    state = surface_reconstruction.build_surface_state(views.halo, context.T_domain_avg)
    motion = gradient_advection.compute_surface_omega(
        state, views.halo.sp.reset_coords(drop=True)
    ).sel(lat=views.core.lat, lon=views.core.lon)
    area = context.ds_horizontal_cell_areas.reset_coords(drop=True)
    theta = state.theta_surface.sel(
        time=motion.time, lat=views.core.lat, lon=views.core.lon
    )
    expected_volume = integrals.covered_integral(motion.q_s, area, dims=("lat", "lon"))
    expected_heat = integrals.covered_integral(
        theta * motion.q_s, area, dims=("lat", "lon")
    )
    actual = gradient_advection.compute_gradient_advection(
        views.core,
        views.halo,
        views.support,
        views.domain,
        surface,
        context,
        specs.GradientAdvectionSpec(),
    ).compute()
    npt.assert_array_equal(actual.boundary_volume_tendency, expected_volume.compute())
    npt.assert_array_equal(actual.surface_anomaly_motion_term, expected_heat.compute())
