"""Whole-budget scalar comparisons and artifact contracts for block execution."""

import json
from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from gradient_reference_cases import make_case
from test_full_column_advection import full_column_case
from test_validate_budget_artifacts import _run_info
from vertical_kernel_reference_cases import (
    assert_budget_roundoff_equivalent,
    scalar_vertical_adapter,
)

from scripts import validate_budget_artifacts as validator
from src import budget, gradient_advection, grid, run_outputs, specs
from src import surface_reconstruction as reconstruction


def _case(name):
    if name != "full":
        ds, request = make_case(name)
        return ds, request, None
    ds, request, benchmark = full_column_case()
    hours = xr.DataArray(
        np.arange(ds.sizes["time"]), dims="time", coords={"time": ds.time}
    )
    ds["sp"] += 2 * hours**2 + 10 * (ds.lat - 50)
    ds["T"] += 2e-4 * ds.level + 0.2 * (ds.lon + 120) + 0.01 * hours**2
    ds["T2m"] += 2e-4 * ds.sp + 0.2 * (ds.lon + 120) + 0.01 * hours**2
    ds["u"] += 1 + 0.01 * ds.lon
    ds["v"] += 0.3
    ds["w"] += 0.02 + 1e-7 * ds.level
    ds["u10"] += 1.0
    ds["v10"] += 0.1
    return ds, request, benchmark


def _calculate(ds, request, benchmark, preset):
    views = grid.build_budget_views(ds, request)
    options = (
        {}
        if preset is None
        else {
            "comparison": specs.AdvectionComparisonSpec(preset=preset),
            "gradient_support": views.support,
        }
    )
    return budget.calculate_budget(
        views.core,
        views.halo,
        views.domain,
        specs.SurfaceBehaviour(True, False, "none"),
        True,
        "unused",
        False,
        benchmark_ds=benchmark,
        **options,
    )


@pytest.mark.parametrize("name", ["fixed", "terrain", "overflow", "full"])
@pytest.mark.parametrize("preset", ["flux-gradient", "flux-gradient-surface"])
@pytest.mark.parametrize("chunked", [False, True])
def test_complete_budget_matches_scalar_and_exact_legacy(
    monkeypatch, name, preset, chunked
):
    ds, request, benchmark = _case(name)
    if chunked:
        ds = ds.chunk({"time": 3, "lat": 3, "lon": 3, "level": 2})
    legacy = _calculate(ds, request, benchmark, None)
    with monkeypatch.context() as patch:
        patch.setattr(
            gradient_advection, "_vertical_integrands", scalar_vertical_adapter
        )
        reference = _calculate(ds, request, benchmark, preset)
    reference.attrs["vertical_execution_kernel"] = "scalar_reference_dd838e8"
    actual = _calculate(ds, request, benchmark, preset)
    assert actual.attrs["vertical_execution_kernel"] == "numpy_block_v1"
    assert_budget_roundoff_equivalent(actual, reference, legacy=legacy)
    validator._validate_comparison_dataset(actual)


def test_168_hour_seam_and_small_final_batch(monkeypatch):
    ds, request, _ = _case("terrain")
    ds = ds.isel(time=0, drop=True).expand_dims(
        time=np.arange("2021-05-01T00", "2021-05-08T04", dtype="datetime64[h]")
    )
    hours = xr.DataArray(
        np.arange(ds.sizes["time"]), dims="time", coords={"time": ds.time}
    )
    ds["sp"] = ds.sp + 100 * np.sin(hours / 5)
    ds["T"] = ds.T + 0.01 * hours**2
    ds["T2m"] = ds.T2m + 0.01 * hours**2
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
    with monkeypatch.context() as patch:
        patch.setattr(
            gradient_advection, "_vertical_integrands", scalar_vertical_adapter
        )
        reference = gradient_advection.compute_gradient_advection(*args).compute()
    actual = gradient_advection.compute_gradient_advection_batched(*args)
    npt.assert_array_equal(actual.time, ds.time[1:-1])
    assert actual.sizes["time"] == 170
    # The standalone gradient output does not carry the common volume itself.
    volume = context.domain_volume.sel(time=actual.time)
    assert_budget_roundoff_equivalent(
        actual.assign(domain_volume=volume), reference.assign(domain_volume=volume)
    )


def test_adapter_prepares_layout_once_and_never_calls_scalar(monkeypatch):
    calls = []
    original = reconstruction._prepare_vertical_layout

    def prepare(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    def scalar_forbidden(*args, **kwargs):
        raise AssertionError("Scalar kernel dispatched by production adapter")

    monkeypatch.setattr(reconstruction, "_prepare_vertical_layout", prepare)
    monkeypatch.setattr(reconstruction, "vertical_column_integrands", scalar_forbidden)
    ds, request, benchmark = _case("terrain")
    _calculate(
        ds.chunk({"time": 2, "lat": 3, "lon": 3}), request, benchmark, "flux-gradient"
    )
    assert calls == [1]


def test_execution_metadata_roundtrip_and_mismatch(tmp_path, monkeypatch):
    ds, request, benchmark = _case("full")
    result = _calculate(ds, request, benchmark, "flux-gradient")
    profile = replace(
        validator.PROFILES["gradient-full-column-benchmark-2021-pilot"],
        time_start=str(result.time.values[0]),
        time_end=str(result.time.values[-1]),
        time_count=result.sizes["time"],
        input_start=str(ds.time.values[0]),
        input_end=str(ds.time.values[-1]),
        png_count=0,
        required_pngs=(),
    )
    monkeypatch.setitem(validator.PROFILES, "synthetic-block", profile)
    cache = tmp_path / "declared-fixture-cache"
    info = _run_info("synthetic-block", "b" * 40, cache)
    info["cli_args"]["advection_comparison"] = "flux-gradient"
    run_outputs._record_comparison_settings(info, info["cli_args"])
    for name, expected in (
        ("vertical_execution_kernel", "numpy_block_v1"),
        ("vertical_working_tile_columns", 4096),
    ):
        assert info["advection_comparison"][name] == result.attrs[name] == expected
    metadata = tmp_path / "run_info.json"
    metadata.write_text(json.dumps(info))
    path = tmp_path / "heat_budget.nc"
    run_outputs.write_budget_result(result, str(path), overwrite=False)
    with monkeypatch.context() as patch:
        patch.setattr(
            gradient_advection, "_vertical_integrands", scalar_vertical_adapter
        )
        reference = _calculate(ds, request, benchmark, "flux-gradient")
    reference.attrs["vertical_execution_kernel"] = "scalar_reference_dd838e8"
    reference_path = tmp_path / "reference.nc"
    run_outputs.write_budget_result(reference, str(reference_path), overwrite=False)
    # Both go through the unchanged writer, which removes None-valued attrs.
    with (
        xr.open_dataset(path, engine="h5netcdf") as saved,
        xr.open_dataset(reference_path, engine="h5netcdf") as expected,
    ):
        assert_budget_roundoff_equivalent(saved.load(), expected.load())
    options = {
        "profile_name": "synthetic-block",
        "expected_commit": "b" * 40,
        "expected_cache": cache,
    }
    assert validator.validate_run(tmp_path, **options)["passed"]
    for name, value in (
        ("vertical_execution_kernel", "wrong"),
        ("vertical_working_tile_columns", 32),
    ):
        corrupt = json.loads(json.dumps(info))
        corrupt["advection_comparison"][name] = value
        metadata.write_text(json.dumps(corrupt))
        with pytest.raises(validator.ArtifactValidationError, match=name):
            validator.validate_run(tmp_path, **options)


@pytest.mark.parametrize(
    "field",
    [
        "vertical_donor_separation_min",
        "vertical_gradient_advection_term",
        "T_domain_avg",
    ],
)
def test_equivalence_gate_rejects_corrupted_values(field):
    ds, request, benchmark = _case("terrain")
    reference = _calculate(ds, request, benchmark, "flux-gradient")
    corrupt = reference.copy(deep=True)
    corrupt[field] += 1e9
    with pytest.raises(AssertionError):
        assert_budget_roundoff_equivalent(corrupt, reference)


def test_benchmark_workloads_and_no_overwrite(tmp_path):
    from scripts import benchmark_vertical_reconstruction as benchmark

    workloads = benchmark.build_workloads(8)
    assert [len(case["core_p"]) for case in workloads.values()] == [5, 13, 37]
    for name, case in workloads.items():
        report = benchmark.benchmark_kernel_pair(
            name, case, repetitions=1, measure_memory=False
        )
        assert report["comparison_passed"]
        assert set(report["comparison"]) == set(benchmark.OUTPUT_NAMES)
        assert report["speedup"] > 0  # No timing threshold in the test suite.
    with pytest.raises(FileExistsError):
        benchmark.main(["--output-dir", str(tmp_path)])
