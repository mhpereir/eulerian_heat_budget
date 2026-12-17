"""Signed component bookkeeping, downstream groups and saved-output contracts."""

import json

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from test_gradient_advection import atmosphere, calculation

from scripts import validate_budget_artifacts as validator
from src import advection_components as components
from src import run_outputs


def elementary_budget():
    """Hand-selected signed integrals with exact and partial vertical cancellation."""
    time = np.arange("2021-06-01T00", "2021-06-01T03", dtype="datetime64[h]")
    ds = xr.Dataset(coords={"time": time})
    for name, values in {
        "zonal_gradient_advection_term": [4.0, -6.0, 1.0],
        "meridional_gradient_advection_term": [-1.0, 2.0, 2.0],
        "vertical_gradient_advection_term": [-8.0, 5.0, -3.0],
        "surface_anomaly_motion_term": [0.5, -0.25, 0.0],
        "adiabatic_term": [8.0, -4.0, 3.0],
        "gradient_advection_term": [-5.0, 1.0, 0.0],
        "gradient_advection_with_boundary_term": [-4.5, 0.75, 0.0],
        "horizontal_gradient_advection_term": [3.0, -4.0, 3.0],
    }.items():
        ds[name] = xr.DataArray(
            values, dims="time", attrs={"units": components.HEAT_UNITS}
        )
    ds["domain_volume"] = xr.DataArray(
        [3600.0, 7200.0, 1800.0], dims="time", attrs={"units": "m2 Pa"}
    )
    return ds


def test_groups_preserve_signs_boundary_separation_and_vertical_cancellation():
    """Bookkeeping: verify hand calculations, independent of the producer kernel."""
    ds = elementary_budget()
    # Grouping must not use cached groups or totals, even if present and stale.
    for name in (
        components.HORIZONTAL_GROUP,
        components.VOLUME_TOTAL,
        components.BUDGET_TOTAL,
    ):
        ds[name][:] = 999.0
    before = ds.copy(deep=True)
    grouped = components.grouped_gradient_advection(ds, include_compression=True)
    for name, expected in {
        "zonal": [4.0, -6.0, 1.0],
        "meridional": [-1.0, 2.0, 2.0],
        "horizontal": [3.0, -4.0, 3.0],
        "vertical": [-8.0, 5.0, -3.0],
        "volume_total": [-5.0, 1.0, 0.0],
        "boundary_motion": [0.5, -0.25, 0.0],
        "total": [-4.5, 0.75, 0.0],
        "vertical_with_compression": [0.0, 1.0, 0.0],
    }.items():
        npt.assert_array_equal(grouped[name], expected)
        assert grouped[name].attrs["units"] == "K m2 Pa s-1"
    # S = Gh + (Gv + C) + B' + D: boundary motion is counted exactly once.
    npt.assert_array_equal(
        grouped.horizontal
        + grouped.vertical_with_compression
        + grouped.boundary_motion
        + [-1.5, 6.25, 1.0],
        [2.0, 3.0, 4.0],
    )
    rate = 3600.0 / ds.domain_volume
    npt.assert_array_equal(grouped.total * rate, [-4.5, 0.375, 0.0])
    npt.assert_array_equal(grouped.horizontal * rate, [3.0, -2.0, 6.0])
    xr.testing.assert_identical(ds, before)


def test_minimal_components_work_without_cached_groups_totals_or_compression():
    ds = elementary_budget()[
        [*components.GRADIENT_COMPONENTS, components.BOUNDARY_MOTION]
    ]
    result = components.grouped_gradient_advection(ds)
    npt.assert_array_equal(result.total, [-4.5, 0.75, 0.0])
    assert "vertical_with_compression" not in result
    with pytest.raises(ValueError, match="adiabatic_term"):
        components.grouped_gradient_advection(ds, include_compression=True)


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "units",
        "dimensions",
        "nonfinite",
        "duplicate",
        "unordered",
        "no_time",
        "version",
    ],
)
def test_grouping_rejects_incompatible_inputs(failure):
    ds = elementary_budget()
    name = "zonal_gradient_advection_term"
    match = {
        "missing": "Missing",
        "units": "units",
        "dimensions": "dimensions",
        "nonfinite": "Nonfinite",
        "duplicate": "unique",
        "unordered": "increasing",
        "no_time": "time coordinate",
        "version": "schema",
    }[failure]
    if failure == "missing":
        ds = ds.drop_vars(name)
    elif failure == "units":
        ds[name].attrs["units"] = "K h-1"
    elif failure == "dimensions":
        ds[name] = ds[name].expand_dims(cell=[0])
    elif failure == "nonfinite":
        ds[name][1] = np.nan
    elif failure == "duplicate":
        ds = ds.assign_coords(time=ds.time.values[[0, 0, 2]])
    elif failure == "unordered":
        ds = ds.isel(time=[1, 0, 2])
    elif failure == "no_time":
        ds = ds.drop_vars("time")
    else:
        ds.attrs["gradient_component_schema_version"] = "unknown"
    with pytest.raises(ValueError, match=match):
        components.grouped_gradient_advection(ds)


def test_metadata_serialization_is_additive_and_keeps_numerical_arrays(tmp_path):
    ds = elementary_budget()
    before = ds.copy(deep=True)
    annotated = components.annotate_gradient_components(ds)
    annotated.attrs.update(components.gradient_component_metadata())
    path = tmp_path / "components.nc"
    run_outputs.write_budget_result(annotated, str(path), overwrite=False)
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        saved = opened.load()
    xr.testing.assert_identical(ds, before)
    assert set(saved.data_vars) == set(ds.data_vars)
    xr.testing.assert_identical(saved.time, ds.time)
    for name in ds:
        npt.assert_array_equal(saved[name], ds[name])
        assert saved[name].dtype == ds[name].dtype
    assert json.loads(saved.attrs["gradient_component_variables"]) == [
        "zonal_gradient_advection_term",
        "meridional_gradient_advection_term",
        "vertical_gradient_advection_term",
    ]
    assert (
        saved.surface_anomaly_motion_term.attrs["budget_component_role"]
        == "boundary_motion"
    )
    assert (
        saved.vertical_gradient_advection_term.attrs["component_direction"]
        == "vertical"
    )
    xr.testing.assert_identical(saved.adiabatic_term, ds.adiabatic_term)
    validator._validate_gradient_component_metadata(saved)


@pytest.fixture(scope="module")
def comparison_output():
    ds, request = atmosphere(surface=True, moving=True)
    return calculation(ds, request)


def test_artifact_contract_accepts_optional_horizontal_and_historical_files(
    comparison_output,
):
    result = comparison_output.drop_vars("horizontal_gradient_advection_term")
    checks = validator._validate_comparison_dataset(result)
    assert "gradient_volume_components" in checks
    assert "gradient_budget_components" in checks
    assert "horizontal_gradient_partition" in checks
    corrupt = result.copy(deep=True)
    corrupt["horizontal_terrain_affected_advection_term"] += 1e9
    with pytest.raises(
        validator.ArtifactValidationError, match="horizontal_gradient_partition"
    ):
        validator._validate_comparison_dataset(corrupt)
    historical = comparison_output.copy(deep=True)
    for name in components.gradient_component_metadata():
        del historical.attrs[name]
    for name, metadata in components.gradient_variable_metadata().items():
        for attr in set(metadata) - {"units"}:
            historical[name].attrs.pop(attr)
    validator._validate_comparison_dataset(historical)
    with pytest.raises(validator.ArtifactValidationError, match="Missing comparison"):
        validator._validate_comparison_dataset(
            historical.drop_vars("horizontal_gradient_advection_term")
        )


@pytest.mark.parametrize(
    "failure",
    [
        "version",
        "component_list",
        "role",
        "direction",
        "total",
        "boundary",
        "partial_metadata",
    ],
)
def test_artifact_validator_rejects_component_contract_corruption(
    comparison_output, failure
):
    ds = comparison_output.copy(deep=True)
    match = "gradient"
    if failure == "version":
        ds.attrs["gradient_component_schema_version"] = "99"
    elif failure == "component_list":
        ds.attrs["gradient_component_variables"] = json.dumps(
            ["vertical_gradient_advection_term"]
        )
    elif failure == "role":
        ds.surface_anomaly_motion_term.attrs["budget_component_role"] = (
            "directional_advection"
        )
        match = "budget_component_role"
    elif failure == "direction":
        ds.vertical_gradient_advection_term.attrs["component_direction"] = "top"
    elif failure == "total":
        ds["gradient_advection_term"] += 1e9
    elif failure == "boundary":
        ds = ds.drop_vars("surface_anomaly_motion_term")
        match = "surface_anomaly_motion_term"
    else:
        del ds.attrs["gradient_component_schema_version"]
    with pytest.raises(validator.ArtifactValidationError, match=match):
        validator._validate_comparison_dataset(ds)


def test_cancellation_uses_gross_component_roundoff_scale():
    """Numerics: near-zero net transport must not set a relative-error threshold."""
    scale = xr.DataArray([2e16], dims="time")
    actual = xr.DataArray([1.0], dims="time")
    expected = xr.DataArray([0.0], dims="time")
    validator._validate_reduction_identity("components", actual, expected, scale)
    with pytest.raises(validator.ArtifactValidationError, match="precision"):
        validator._validate_reduction_identity(
            "components", actual + 1e4, expected, scale
        )
