"""Independent boundary/sign controls for the full-column comparison."""

import json
from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

from scripts import flux_gradients_project, run_budget
from scripts import validate_budget_artifacts as validator
from src import (
    advection_benchmark,
    budget,
    cli,
    gradient_advection,
    grid,
    plot_diagnostics,
    run_outputs,
    specs,
)


def full_column_case():
    time = np.arange("2021-05-01T00", "2021-05-01T09", dtype="datetime64[h]")
    levels = [100000.0, 85000.0, 65000.0, 50000.0, 30000.0, 10000.0, 1000.0, 100.0]
    ds = xr.Dataset(
        coords={
            "time": time,
            "level": levels,
            "lat": np.linspace(40.0, 60.0, 7),
            "lon": np.linspace(-130.0, -110.0, 7),
        }
    )
    full = xr.DataArray(
        np.ones((9, 8, 7, 7)), dims=("time", "level", "lat", "lon"), coords=ds.coords
    )
    flat = full.isel(level=0, drop=True)
    ds["T"] = full * 280.0
    for name in ("u", "v", "w"):
        ds[name] = full * 0.0
    ds["sp"] = flat * 95000.0
    ds["T2m"] = flat * 280.0
    ds["u10"], ds["v10"] = flat * 0.0, flat * 0.0
    benchmark = xr.Dataset(
        {
            name: flat * 0.0
            for name in (
                "Fx_heat",
                "Fy_heat",
                "Fx_mass",
                "Fy_mass",
                "viec",
                "vithed",
                "vimad",
            )
        }
    )
    benchmark["vithe"] = flat * 1e9
    request = specs.DomainRequest(
        (40.0, 60.0, -130.0, -110.0), 1, 100.0, "surface_pressure", None
    )
    return ds, request, benchmark


def full_column_result(ds, request, benchmark, *, preset="flux-gradient"):
    views = grid.build_budget_views(ds, request)
    return budget.calculate_budget(
        views.core,
        views.halo,
        views.domain,
        specs.SurfaceBehaviour(True, False, "none"),
        True,
        "unused",
        False,
        benchmark_ds=benchmark,
        comparison=specs.AdvectionComparisonSpec(preset=preset),
        gradient_support=views.support,
    )


def test_full_column_uniform_rest_and_two_method_contract(monkeypatch):
    """At rest and uniform T, both advections and every benchmark difference vanish."""
    from src import terms

    original = terms.calculate_face_advection
    calls = []

    def guard(*args, **kwargs):
        calls.append(args[6].use_surface_variables)
        assert not args[6].use_surface_variables
        return original(*args, **kwargs)

    monkeypatch.setattr(terms, "calculate_face_advection", guard)
    ds, request, benchmark = full_column_case()
    result = full_column_result(ds, request, benchmark)
    assert calls == [False]
    for name in (
        "advection_flux_no_surface",
        "gradient_advection_with_boundary_term",
        "advection_flux_minus_benchmark",
        "advection_gradient_minus_benchmark",
    ):
        npt.assert_allclose(result[name], 0, atol=1e-15)
    assert "advection_flux_surface" not in result
    assert set(json.loads(result.attrs["comparison_methods"])) == {
        "flux_no_surface",
        "gradient_surface",
    }
    assert result.sizes["time"] == 7
    validator._validate_comparison_dataset(result)
    for name in ("benchmark_top_face_term", "advection_gradient_minus_benchmark"):
        with pytest.raises(
            validator.ArtifactValidationError, match="Missing comparison"
        ):
            validator._validate_comparison_dataset(result.drop_vars(name))
    corrupt = result.copy(deep=True)
    corrupt["benchmark_advection_top_adjusted"] += 1e10
    with pytest.raises(
        validator.ArtifactValidationError, match="benchmark_advection_top_adjusted"
    ):
        validator._validate_comparison_dataset(corrupt)


def aligned_example():
    time = np.array(["2021-05-01T01", "2021-05-01T02"], dtype="datetime64[h]")
    ds = xr.Dataset(
        {
            "flux_contribution_top": ("time", [2.0, -3.0]),
            "benchmark_heat_flux_net_lateral_prime": ("time", [7.0, 25.0]),
            "advection_flux_no_surface": ("time", [10.0, 20.0]),
            "gradient_advection_with_boundary_term": ("time", [11.0, 18.0]),
            "domain_volume": ("time", [3600.0, 3600.0]),
        },
        coords={"time": time},
    )
    domain = specs.DomainSpec(
        40.0, 60.0, -130.0, -110.0, 100.0, "surface_pressure", None
    )
    return advection_benchmark.add_advection_benchmark(ds, domain)


def test_top_alignment_signs_and_reference_normalization():
    """Known nonzero top flux must not be mistaken for a method discrepancy."""
    result = aligned_example()
    npt.assert_array_equal(result.benchmark_advection_top_adjusted, [9.0, 22.0])
    npt.assert_array_equal(result.gradient_advection_lateral_equivalent, [9.0, 21.0])
    npt.assert_array_equal(result.advection_flux_minus_benchmark, [1.0, -2.0])
    npt.assert_array_equal(result.advection_gradient_minus_benchmark, [2.0, -4.0])
    metrics = advection_benchmark.advection_benchmark_metrics(result)
    flux = metrics["whole_period"]["flux_no_surface"]
    npt.assert_allclose(flux["bias_K_per_hour"], -0.5)
    npt.assert_allclose(flux["difference_rms_K_per_hour"], np.sqrt(2.5))
    npt.assert_allclose(flux["rms_relative_percent"], 100 * np.sqrt(5 / 565))
    assert metrics["months"]["2021-05"]["flux_no_surface"] == flux
    # No direct operation above changes the source top-face attributes.
    assert result.flux_contribution_top.attrs == {}
    invalid = result.copy(deep=True)
    invalid["domain_volume"][0] = 0.0
    with pytest.raises(ValueError, match="positive"):
        advection_benchmark.advection_benchmark_metrics(invalid)


@pytest.mark.parametrize("chunked", [False, True])
def test_gradient_time_batches_preserve_stencils_and_every_output(chunked):
    """Nonlinear changing surface and nonzero winds expose time-edge errors."""
    ds, request, _ = full_column_case()
    hour = xr.DataArray(np.arange(9), dims="time", coords={"time": ds.time})
    ds["sp"] = ds.sp + 20 * hour**2 + 5 * (ds.lat - 50)
    ds["T"] = ds.T + 1e-4 * ds.level + 0.2 * (ds.lon + 120) + hour**2 / 20
    ds["T2m"] = 280 + 1e-4 * ds.sp + 0.2 * (ds.lon + 120) + hour**2 / 20
    ds["u"] += 2.0
    ds["u10"] += 1.5
    ds["v"] += 0.5
    ds["v10"] += 0.3
    ds["w"] += 0.01
    if chunked:
        ds = ds.chunk({"time": 3, "level": 2, "lat": 3, "lon": 3})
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
    xrt.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)
    npt.assert_array_equal(actual.time, ds.time[1:-1])
    for invalid in (0, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            gradient_advection.compute_gradient_advection_batched(
                *args, batch_hours=invalid
            )


def test_mass_fraction_uses_faces_at_each_hour_and_moving_volume():
    """Hand calculation: |(6-4)-1|/(6+4)=0.1; |(9-3)-2|/(9+3)=1/3."""
    faces = xr.Dataset(
        {
            "mass_flux_contribution_west": ("time", [6.0, 9.0, 0.0]),
            "mass_flux_contribution_east": ("time", [-4.0, -3.0, 0.0]),
            "net_mass_advection": ("time", [2.0, 6.0, 0.0]),
            "abs_mass_advection_residual_fraction": ("time", [0.2, 0.5, 0.0]),
            "net_heat_advection": ("time", [1e20, 1e20, 1e20]),
        },
        coords={"time": [0, 1, 2]},
    )
    tendency = xr.DataArray([1.0, 2.0, 0.0], dims="time", coords={"time": faces.time})
    result = plot_diagnostics.mass_residual_fraction(faces, tendency)
    npt.assert_allclose(result, [0.1, 1 / 3, np.nan])
    doubled = xr.concat([faces, faces.assign_coords(time=[3, 4, 5])], dim="time")
    doubled_tendency = xr.concat(
        [tendency, tendency.assign_coords(time=[3, 4, 5])], dim="time"
    )
    npt.assert_allclose(
        plot_diagnostics.mass_residual_fraction(doubled, doubled_tendency),
        [0.1, 1 / 3, np.nan] * 2,
    )


def test_two_method_cli_and_settings_are_explicit():
    args = cli.parse_args(["--advection-comparison", "flux-gradient"])
    assert not run_budget.build_advection_comparison_from_cli(args).include_surface_flux
    resolved, flags = flux_gradients_project.resolve_calculation_settings(
        {"advection_comparison": "flux-gradient", "diagnostic_plots": True}, "full-cube"
    )
    assert resolved["identity_defect_flux_reference"] == "flux_no_surface"
    assert "flux-gradient" in flags
    assert json.loads(resolved["comparison_methods"])["gradient_surface"][
        "use_surface_variables"
    ]


def test_full_column_benchmark_artifact_and_plot_roundtrip(tmp_path, monkeypatch):
    from test_validate_budget_artifacts import _run_info

    ds, request, benchmark = full_column_case()
    ds["u"] += 1.0
    ds["T"] += 0.2 * (ds.lon + 120.0)
    ds["T2m"] += 0.2 * (ds.lon + 120.0)
    result = full_column_result(ds, request, benchmark)
    plots = tmp_path / "plots"
    plot_diagnostics.plot_advection_comparison(result, plots)
    advection_benchmark.plot_advection_benchmark(result, plots)
    profile = replace(
        validator.PROFILES["gradient-full-column-benchmark-2021-pilot"],
        time_start=str(result.time.values[0]),
        time_end=str(result.time.values[-1]),
        time_count=7,
        input_start=str(ds.time.values[0]),
        input_end=str(ds.time.values[-1]),
        png_count=3,
        required_pngs=(
            *validator.COMPARISON_PNGS,
            "fig5.4_flux_gradient_advection_benchmark.png",
        ),
    )
    monkeypatch.setitem(validator.PROFILES, "synthetic-full-column", profile)
    cache = tmp_path / "declared-fixture-cache"
    info = _run_info("synthetic-full-column", "b" * 40, cache)
    info["cli_args"]["advection_comparison"] = "flux-gradient"
    run_outputs._record_comparison_settings(info, info["cli_args"])
    (tmp_path / "run_info.json").write_text(json.dumps(info))
    run_outputs.write_budget_result(
        result, str(tmp_path / "heat_budget.nc"), overwrite=False
    )
    report = validator.validate_run(
        tmp_path,
        profile_name="synthetic-full-column",
        expected_commit="b" * 40,
        expected_cache=cache,
    )
    assert report["passed"]
    corrupt = result.copy()
    corrupt.attrs["advection_comparison"] = "flux-gradient-surface"
    with pytest.raises(validator.ArtifactValidationError, match="declared profile"):
        validator._validate_dataset(corrupt, profile)
    metrics = json.loads((plots / "advection_benchmark_metrics.json").read_text())
    assert metrics["whole_period"]["flux_no_surface"]["count"] == 7
    assert metrics["whole_period"]["flux_no_surface"]["rms_relative_percent"] is None
