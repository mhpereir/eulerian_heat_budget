"""I/O, provenance, immutable configuration, artifact and reference contracts."""

import json
from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from test_gradient_advection import atmosphere, calculation

from scripts import flux_gradients_project, run_budget
from scripts import validate_budget_artifacts as validator
from src import cli, grid, io, plot_diagnostics, run_outputs, specs, terms


def test_cli_resolves_input_union_and_preserves_default_alias():
    args = cli.parse_args(
        ["--region", "pnw_bartusek", "--advection-comparison", "flux-gradient-surface"]
    )
    assert run_budget.build_input_requirements_from_cli(
        args
    ) == specs.InputRequirements("full", True, "support")
    assert not run_budget.build_surface_behaviour_from_cli(args).use_surface_variables
    for extra in (
        ["--use-surface-variables"],
        ["--no-use-surface-variables"],
        ["--surface-variable-mode", "combined"],
    ):
        with pytest.raises(ValueError, match="per-method"):
            run_budget.build_advection_comparison_from_cli(
                cli.parse_args(
                    ["--advection-comparison", "flux-gradient-surface", *extra]
                )
            )
    with pytest.raises(ValueError, match="requires"):
        run_budget.build_advection_comparison_from_cli(
            cli.parse_args(["--vertical-gradient-method", "Q"])
        )
    with pytest.raises(SystemExit):
        cli.parse_args(["--vertical-gradient-method", "I"])


@pytest.mark.parametrize("kind", ["local_era5", "arco_era5"])
def test_surface_union_loads_for_nonstaged_adapters(monkeypatch, kind):
    from test_arco_cache import _request
    from test_staging_contract import source

    observed = []
    ds = source()

    def load(cfg, surface):
        observed.append(surface.use_surface_variables)
        return ds

    monkeypatch.setattr(io, f"_load_{kind}", load)
    output = io.load_dataset(
        specs.DataSourceConfig(kind=kind),
        specs.SurfaceBehaviour(False, False, "none"),
        _request(),
        requirements=specs.AdvectionComparisonSpec().input_requirements,
    )
    assert observed == [True]
    assert {"T2m", "u10", "v10"} <= set(output)


def test_view_preserves_reference_bounds_and_excludes_support():
    from src_arco.selection import (
        select_staging_vertical_extent,
        with_pressure_bounds_from_levels,
    )

    ds, request = atmosphere()
    views = grid.build_budget_views(ds, request)
    selected = select_staging_vertical_extent(
        with_pressure_bounds_from_levels(ds), request
    )
    expected, halo, domain = grid.determine_domain(selected, request)
    xr.testing.assert_identical(views.core, expected)
    xr.testing.assert_identical(views.halo, halo)
    assert views.domain == domain
    assert views.support.sizes["level"] > views.core.sizes["level"]
    npt.assert_array_equal(
        views.support.level[list(views.core_support_indices)], views.core.level
    )


def test_research_settings_require_full_cube_and_resolve_per_method():
    settings = {
        "advection_comparison": "flux-gradient-surface",
        "vertical_gradient_method": "Q",
        "diagnostic_plots": True,
    }
    resolved, arguments = flux_gradients_project.resolve_calculation_settings(
        settings, "full-cube"
    )
    assert resolved["surface_height_correction"] == "none"
    assert resolved["vertical_gradient_method"] == "Q"
    assert "--diagnostic-plots" in arguments
    assert "--use-surface-variables" not in arguments
    for bad in (
        {**settings, "use_surface_variables": False},
        {**settings, "vertical_gradient_method": "I"},
    ):
        with pytest.raises(ValueError):
            flux_gradients_project.resolve_calculation_settings(bad, "full-cube")
    with pytest.raises(ValueError, match="full-cube"):
        flux_gradients_project.resolve_calculation_settings(settings, "flux-cube")
    legacy, flags = flux_gradients_project.resolve_calculation_settings(
        {"use_surface_variables": False}, "flux-cube"
    )
    assert legacy == {"use_surface_variables": False}
    assert "--no-use-surface-variables" in flags


def test_artifact_contract_roundtrip_reference_projection_and_corruptions(tmp_path):
    """Contract: preserve strict old metadata and check each new identity independently."""
    ds, request = atmosphere(surface=True, moving=True)
    result = calculation(ds, request)
    path = tmp_path / "comparison.nc"
    run_outputs.write_budget_result(result, str(path), overwrite=False)
    with xr.open_dataset(path, engine="h5netcdf") as saved:
        saved = saved.load()
    validator._validate_comparison_dataset(saved)
    reference = calculation(ds, request, comparison=False)
    run_outputs.write_budget_result(
        reference, str(tmp_path / "heat_budget.nc"), overwrite=False
    )
    profile = validator.PROFILES["gradient-surface-500-2021"]
    report = validator._compare_reference(saved, [], tmp_path, profile)
    assert report["numeric_arrays_identical"]
    corrupt = saved.copy(deep=True)
    corrupt["gradient_diabatic_term"] += 1e9
    with pytest.raises(
        validator.ArtifactValidationError, match="gradient_diabatic_term"
    ):
        validator._validate_comparison_dataset(corrupt)
    corrupt = saved.copy(deep=True)
    corrupt.vertical_gradient_advection_term.attrs["units"] = "K s-1"
    with pytest.raises(validator.ArtifactValidationError, match="units"):
        validator._validate_comparison_dataset(corrupt)
    corrupt = saved.copy(deep=True)
    corrupt["horizontal_terrain_affected_absolute_percent"][:] = 0.0
    with pytest.raises(validator.ArtifactValidationError, match="zero denominator"):
        validator._validate_comparison_dataset(corrupt)
    corrupt = saved.copy(deep=True)
    corrupt.T_domain_avg.attrs["units"] = "incorrect"
    with pytest.raises(validator.ArtifactValidationError, match="attributes"):
        validator._compare_reference(corrupt, [], tmp_path, profile)
    for missing in (
        "vertical_boundary_reconstruction_volume",
        "vertical_donor_separation_min",
        "surface_omega_native_minus_kinematic_rms",
        "advection_discrete_identity_defect",
        "flux_surface_contribution_top",
    ):
        with pytest.raises(
            validator.ArtifactValidationError, match="Missing comparison"
        ):
            validator._validate_comparison_dataset(saved.drop_vars(missing))
    for field in (
        "advection_discrete_identity_defect",
        "boundary_volume_tendency_defect",
    ):
        corrupt = saved.copy(deep=True)
        corrupt[field] += 1e9
        with pytest.raises(validator.ArtifactValidationError, match=field):
            validator._validate_comparison_dataset(corrupt)
    corrupt = saved.copy(deep=True)
    corrupt["horizontal_terrain_affected_volume"][:] = 0.0
    corrupt["horizontal_terrain_affected_volume_percent"][:] = 0.0
    with pytest.raises(validator.ArtifactValidationError, match="omits directional"):
        validator._validate_comparison_dataset(corrupt)
    assert all("sensitivity" not in name for name in saved)


def test_metadata_records_resolved_method_and_surface_heights():
    payload = {}
    run_outputs._record_comparison_settings(
        payload, {"advection_comparison": "flux-gradient-surface"}
    )
    resolved = payload["advection_comparison"]
    assert resolved["vertical_derivative_edge_order"] == 2
    assert resolved["vertical_derivative_numpy_version"] == np.__version__
    assert json.loads(resolved["surface_source_heights_m"]) == {
        "T2m": 2,
        "u10": 10,
        "v10": 10,
    }
    assert payload["input_requirements"]["surface_fields"]
    assert resolved["gradient_component_schema_version"] == "1"
    assert json.loads(resolved["gradient_component_variables"]) == [
        "zonal_gradient_advection_term",
        "meridional_gradient_advection_term",
        "vertical_gradient_advection_term",
    ]
    assert (
        resolved["gradient_boundary_motion_variable"] == "surface_anomaly_motion_term"
    )


@pytest.mark.parametrize("drop_horizontal", [False, True])
def test_plots_show_comparison_decomposition_and_exposure(
    tmp_path, monkeypatch, drop_horizontal
):
    from matplotlib.axes import Axes
    from PIL import Image

    ds, request = atmosphere(surface=True, moving=True)
    result = calculation(ds, request)
    if drop_horizontal:
        result = result.drop_vars("horizontal_gradient_advection_term")
    before = result.copy(deep=True)
    plotted = {}
    original_plot = Axes.plot

    def record_plot(ax, x, y, **kwargs):
        plotted[kwargs.get("label")] = np.asarray(y)
        return original_plot(ax, x, y, **kwargs)

    monkeypatch.setattr(Axes, "plot", record_plot)
    plot_diagnostics.plot_advection_comparison(result, tmp_path)
    npt.assert_array_equal(
        plotted["Horizontal gradient"],
        (
            result.zonal_gradient_advection_term
            + result.meridional_gradient_advection_term
        )
        * (3600.0 / result.domain_volume),
    )
    xr.testing.assert_identical(result, before)
    for name in validator.COMPARISON_PNGS:
        with Image.open(tmp_path / name) as image:
            assert image.size == (2160, 1800)
            assert np.asarray(image).std() > 10


def test_cli_complete_comparison_path(monkeypatch, tmp_path):
    """Contract: the actual orchestration loads the union and writes new metadata."""
    ds, _request = atmosphere()
    observed = []

    def load(source, surface, requested, *, requirements):
        observed.append(requirements)
        return ds

    monkeypatch.setattr(io, "load_dataset", load)
    monkeypatch.setattr(
        run_outputs,
        "resolve_git_provenance",
        lambda path: run_outputs.GitProvenance(
            "project/flux-gradients-comparison", "a" * 40, False
        ),
    )
    args = cli.parse_args(
        [
            "--lat-min",
            "40",
            "--lat-max",
            "46",
            "--lon-min",
            "-126",
            "--lon-max",
            "-120",
            "--zg-top-pa",
            "30000",
            "--zg-bottom",
            "pressure_level",
            "--zg-bottom-pa",
            "70000",
            "--data-source",
            "local_era5",
            "--local-data-path",
            str(tmp_path / "input"),
            "--output-root",
            str(tmp_path / "output"),
            "--write-netcdf",
            "--no-diagnostic-plots",
            "--advection-comparison",
            "flux-gradient-surface",
            "--no-constant-temperature-test",
        ]
    )
    run_budget.main(args)
    assert observed == [specs.AdvectionComparisonSpec().input_requirements]
    output = next((tmp_path / "output").glob("*/heat_budget.nc"))
    with xr.open_dataset(output, engine="h5netcdf") as saved:
        validator._validate_comparison_dataset(saved)
    info = json.loads(output.with_name("run_info.json").read_text())
    assert info["advection_comparison"]["vertical_gradient_method"] == "Q"


@pytest.mark.parametrize("name", ["fixed", "terrain", "overflow"])
@pytest.mark.parametrize("surface", [False, True])
def test_frozen_preimplementation_legacy_reference(name, surface):
    """Regression: expected values captured from the unchanged ba37d4d runtime."""
    from pathlib import Path

    from gradient_reference_cases import make_case

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/legacy_advection_reference.json").read_text()
    )
    assert fixture["reference_commit"] == "ba37d4d2c6275d5c1dec03ae5a85a2c6c472ed74"
    ds, request = make_case(name)
    output = calculation(ds, request, comparison=False, surface_flux=surface)
    expected = fixture["cases"][name + ("_surface" if surface else "_no_surface")]
    assert set(output) == set(expected)
    for variable, values in expected.items():
        npt.assert_array_equal(output[variable], values["values"], err_msg=variable)
        assert list(output[variable].dims) == values["dims"]
        assert output[variable].attrs == values["attrs"]


@pytest.mark.parametrize("coverage", ["native-all", "integration"])
@pytest.mark.parametrize("surface", [False, True])
def test_full_cube_cache_through_gradient_budget(tmp_path, coverage, surface):
    """Contract: the real offline store/loader supplies the same numerical support."""
    from dataclasses import replace

    from test_arco_cache import _request, _source_cfg, _staged_source_cfg
    from test_staging_contract import source

    from src_arco import cache, selection

    ds = source()
    request = replace(
        _request(),
        zg_top_pressure=50000.0,
        zg_bottom="surface_pressure" if surface else "pressure_level",
        zg_bottom_pressure=None if surface else 70000.0,
    )
    staging = specs.StagingSpec("full-cube", coverage)
    tile = cache.build_arco_cache_tile(
        ds, request, include_benchmark_variables=False, staging_spec=staging
    )
    cache.write_tile(
        tmp_path,
        tile,
        _source_cfg(),
        request,
        include_benchmark_variables=False,
        staging_spec=staging,
    )
    loaded = io.load_dataset(
        _staged_source_cfg(staged_cache_root=str(tmp_path)),
        specs.SurfaceBehaviour(True, False, "none"),
        request,
        requirements=specs.AdvectionComparisonSpec().input_requirements,
    )
    try:
        # Compare identical acquired support, including diagnostic extrapolation
        # distances. Native-all and compact slabs have different unused ground donors.
        direct_support = selection.with_pressure_bounds_from_levels(ds).sel(
            level=loaded.level
        )
        actual, expected = (
            calculation(loaded, request),
            calculation(direct_support, request),
        )
        assert set(actual) == set(expected)
        for name in actual:
            npt.assert_allclose(
                actual[name],
                expected[name],
                rtol=1e-11,
                atol=1.0,
                equal_nan=True,
                err_msg=name,
            )
    finally:
        loaded.close()


@pytest.mark.parametrize(
    "profile_name",
    [
        "gradient-fixed-500-300-2021",
        "gradient-surface-500-2021",
        "gradient-surface-700-2021",
    ],
)
def test_comparison_artifact_profile_end_to_end(tmp_path, monkeypatch, profile_name):
    """Contract: exercise the new validator profile on a short synthetic artifact."""
    from dataclasses import replace

    from test_validate_budget_artifacts import _run_info

    template = validator.PROFILES[profile_name]
    ds, request = atmosphere(
        surface=template.zg_bottom == "surface_pressure", moving=True
    )
    ds = ds.assign_coords(
        lat=np.linspace(40.0, 60.0, 7), lon=np.linspace(-130.0, -110.0, 7)
    )
    request = replace(
        request,
        bbox=(40.0, 60.0, -130.0, -110.0),
        zg_top_pressure=template.zg_top_pressure,
        zg_bottom_pressure=template.zg_bottom_pressure,
    )
    result = calculation(ds, request)
    profile = replace(
        template,
        time_start=str(result.time.values[0]),
        time_end=str(result.time.values[-1]),
        time_count=result.sizes["time"],
        input_start=str(ds.time.values[0]),
        input_end=str(ds.time.values[-1]),
        zg_top_pressure=request.zg_top_pressure,
        zg_bottom_pressure=request.zg_bottom_pressure,
        allow_bottom_overflow=True,
        png_count=2,
        required_pngs=validator.COMPARISON_PNGS,
    )
    monkeypatch.setitem(validator.PROFILES, "synthetic-comparison", profile)
    cache_path = tmp_path / "declared-fixture-cache"
    info = _run_info("synthetic-comparison", "b" * 40, cache_path)
    info["cli_args"]["advection_comparison"] = "flux-gradient-surface"
    run_outputs._record_comparison_settings(info, info["cli_args"])
    (tmp_path / "run_info.json").write_text(json.dumps(info))
    run_outputs.write_budget_result(
        result, str(tmp_path / "heat_budget.nc"), overwrite=False
    )
    plot_diagnostics.plot_advection_comparison(result, tmp_path / "plots")
    report = validator.validate_run(
        tmp_path,
        profile_name="synthetic-comparison",
        expected_commit="b" * 40,
        expected_cache=cache_path,
    )
    assert report["passed"]

    # A new NetCDF contract must also appear in the run metadata, not merely
    # match whichever subset happens to have survived serialization there.
    del info["advection_comparison"]["gradient_component_variables"]
    (tmp_path / "run_info.json").write_text(json.dumps(info))
    with pytest.raises(
        validator.ArtifactValidationError, match="gradient component contract"
    ):
        validator.validate_run(
            tmp_path,
            profile_name="synthetic-comparison",
            expected_commit="b" * 40,
            expected_cache=cache_path,
        )


def _atmospheric_flux_case(dtype, chunked):
    from gradient_reference_cases import make_case

    ds, request = make_case("fixed")
    request = replace(request, zg_bottom_pressure=50000.0)
    ds = ds.astype(dtype)
    # Nonuniform, non-binary winds expose rounding in the two-point face averages.
    rng = np.random.default_rng(2021)
    for name in ("u", "v"):
        ds[name].data = rng.normal(2.0, 1.0, ds[name].shape).astype(dtype)
        ds[name].attrs["units"] = "m s-1"
    if chunked:
        ds = ds.chunk({"time": 2, "level": 2, "lat": 3, "lon": 3})
    return ds, request


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize(
    "name,surface_name", [("T", "T2m"), ("u", "u10"), ("v", "v10")]
)
def test_inactive_surface_adjustment_preserves_native_field(
    dtype, chunked, name, surface_name
):
    """No ground intersection: preserve precision, axis order, metadata and chunks."""
    ds, request = _atmospheric_flux_case(dtype, chunked)
    views = grid.build_budget_views(ds, request)
    raw = views.halo[name]
    assert bool((views.halo.sp > views.halo.p_start.max()).all())
    adjusted = terms._adjust_surface_field(
        raw,
        views.halo[surface_name],
        views.halo.sp,
        views.domain,
        specs.SurfaceBehaviour(False, True, "combined"),
    )
    assert adjusted.dtype == raw.dtype
    assert adjusted.dims == raw.dims
    assert adjusted.chunks == raw.chunks
    xr.testing.assert_identical(adjusted, raw)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
def test_atmospheric_flux_surface_switch_is_exact_noop(dtype, chunked):
    """Physics control: a 500-300 hPa atmospheric slab cannot feel surface proxies."""
    ds, request = _atmospheric_flux_case(dtype, chunked)
    result = calculation(ds, request, overflow=False)
    npt.assert_array_equal(
        result.advection_flux_surface, result.advection_flux_no_surface
    )
    npt.assert_array_equal(result.net_mass_advection_surface, result.net_mass_advection)
    npt.assert_array_equal(result.diabatic_flux_surface, result.diabatic_term)
    npt.assert_array_equal(result.flux_surface_effect, 0.0)
    for face in ("west", "east", "south", "north", "top", "bottom"):
        for original, adjusted in (
            ("flux_contribution", "flux_surface_contribution"),
            ("mass_flux_contribution", "mass_surface_contribution"),
        ):
            npt.assert_array_equal(
                result[f"{adjusted}_{face}"], result[f"{original}_{face}"]
            )


def test_native_all_atmospheric_cache_supports_surface_700_budget(tmp_path):
    """A new integration volume consumes original native-all fields read-only."""
    from test_arco_cache import _request, _source_cfg, _staged_source_cfg
    from test_staging_contract import source

    from src_arco import cache, selection

    ds = source()
    acquisition = replace(
        _request(),
        zg_top_pressure=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pressure=50000.0,
    )
    requested = replace(
        acquisition,
        zg_top_pressure=70000.0,
        zg_bottom="surface_pressure",
        zg_bottom_pressure=None,
    )
    staging = specs.StagingSpec("full-cube", "native-all")
    tile = cache.build_arco_cache_tile(
        ds, acquisition, include_benchmark_variables=False, staging_spec=staging
    )
    cache.write_tile(
        tmp_path,
        tile,
        _source_cfg(),
        acquisition,
        include_benchmark_variables=False,
        staging_spec=staging,
    )
    before = (tmp_path / "cache.sqlite").read_bytes()
    with io.load_dataset(
        _staged_source_cfg(staged_cache_root=str(tmp_path)),
        specs.SurfaceBehaviour(True, False, "none"),
        requested,
        requirements=specs.AdvectionComparisonSpec().input_requirements,
    ) as loaded:
        actual = calculation(loaded, requested)
        expected = calculation(
            selection.with_pressure_bounds_from_levels(ds).sel(level=loaded.level),
            requested,
        )
        xr.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1.0)
        assert bool(np.isfinite(actual.to_array()).all())
    assert (tmp_path / "cache.sqlite").read_bytes() == before
