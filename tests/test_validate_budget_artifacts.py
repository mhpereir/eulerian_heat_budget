import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from PIL import Image

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

validator = importlib.import_module("scripts.validate_budget_artifacts")


def _dataset(profile_name):
    profile = validator.PROFILES[profile_name]
    time = np.arange(
        np.datetime64(profile.time_start),
        np.datetime64(profile.time_end) + np.timedelta64(1, "h"),
        np.timedelta64(1, "h"),
    )
    names = list(validator.CORE_REQUIRED)
    if profile.benchmark_variables:
        names.extend(validator.BENCHMARK_REQUIRED)
    else:
        names.extend(("flux_contribution_bottom", "mass_flux_contribution_bottom"))
    ds = xr.Dataset(
        {name: ("time", np.zeros(time.size, dtype=np.float64)) for name in names},
        coords={"time": time},
    )
    ds["domain_volume"][:] = 1.0
    ds["domain_volume_true"][:] = 1.0
    ds["T_domain_avg"][:] = 250.0
    ds["T_scale"] = xr.DataArray(10.0)
    return ds


def _run_info(profile_name, commit, cache):
    profile = validator.PROFILES[profile_name]
    return {
        "run_id": "test.venus",
        "request": {
            "bbox": [40, 60, -130, -110],
            "margin_n": 1,
            "zg_top_pressure": profile.zg_top_pressure,
            "zg_bottom": profile.zg_bottom,
            "zg_bottom_pressure": profile.zg_bottom_pressure,
        },
        "source_spec": {
            "kind": "staged_arco_cache",
            "time_start": profile.input_start,
            "time_end": profile.input_end,
            "staged_cache_root": str(cache),
        },
        "surface_behaviour": {
            "allow_bottom_overflow": profile.allow_bottom_overflow,
            "use_surface_variables": False,
            "surface_variable_mode": "none",
        },
        "git": {"branch": "fix/test", "commit": commit, "dirty": False},
        "cli_args": {
            "region": "pnw_bartusek",
            "include_benchmark_variables": profile.benchmark_variables,
            "diagnostic_plots": True,
            "constant_temperature_test": False,
            "write_netcdf": True,
        },
    }


def _write_run(tmp_path, profile_name, *, commit="a" * 40):
    run_dir = tmp_path / profile_name
    plot_dir = run_dir / "plots" / "diagnostics"
    plot_dir.mkdir(parents=True)
    cache = tmp_path / "cache"
    _dataset(profile_name).to_netcdf(run_dir / "heat_budget.nc", engine="h5netcdf")
    (run_dir / "run_info.json").write_text(
        json.dumps(_run_info(profile_name, commit, cache)),
        encoding="utf-8",
    )
    profile = validator.PROFILES[profile_name]
    names = list(profile.required_pngs)
    names.extend(
        f"extra-{index}.png" for index in range(profile.png_count - len(names))
    )
    for index, name in enumerate(names):
        Image.fromarray(np.full((3, 4, 3), index, dtype=np.uint8)).save(plot_dir / name)
    return run_dir, cache, commit


@pytest.mark.parametrize(
    "profile_name",
    sorted(
        name
        for name, profile in validator.PROFILES.items()
        if not profile.advection_comparison
    ),
)
def test_validate_run_accepts_complete_profile(tmp_path, profile_name):
    run_dir, cache, commit = _write_run(tmp_path, profile_name)

    report = validator.validate_run(
        run_dir,
        profile_name=profile_name,
        expected_commit=commit,
        expected_cache=cache,
    )

    assert report["passed"] is True
    assert (
        report["scientific"]["time_count"]
        == validator.PROFILES[profile_name].time_count
    )
    assert report["png_count"] == validator.PROFILES[profile_name].png_count


def test_validate_run_compares_dataset_and_required_plot_pixels(tmp_path):
    candidate, cache, commit = _write_run(tmp_path / "candidate", "fixed-500-300-2021")
    reference, _, _ = _write_run(tmp_path / "reference", "fixed-500-300-2021")

    report = validator.validate_run(
        candidate,
        profile_name="fixed-500-300-2021",
        expected_commit=commit,
        expected_cache=cache,
        reference_dir=reference,
    )

    assert report["reference_comparison"]["dataset_identical"] is True
    assert report["reference_comparison"]["dataset_scientifically_equivalent"] is True
    assert len(report["reference_comparison"]["pixel_identical_plots"]) == 2
    assert report["reference_comparison"]["plot_comparison"] == {
        "performed": True,
        "reason": None,
    }


def test_validate_run_compares_dataset_when_reference_has_no_plots(tmp_path):
    candidate, cache, commit = _write_run(tmp_path / "candidate", "fixed-500-300-2021")
    reference, _, _ = _write_run(tmp_path / "reference", "fixed-500-300-2021")
    for path in reference.rglob("*.png"):
        path.unlink()

    report = validator.validate_run(
        candidate,
        profile_name="fixed-500-300-2021",
        expected_commit=commit,
        expected_cache=cache,
        reference_dir=reference,
    )

    comparison = report["reference_comparison"]
    assert comparison["dataset_identical"] is True
    assert comparison["dataset_scientifically_equivalent"] is True
    assert comparison["pixel_identical_plots"] == []
    assert comparison["plot_comparison"] == {
        "performed": False,
        "reason": "Reference run contains no PNG plots.",
    }


def test_validate_run_accepts_roundoff_equivalent_reference(tmp_path):
    candidate, cache, commit = _write_run(tmp_path / "candidate", "fixed-500-300-2021")
    reference, _, _ = _write_run(tmp_path / "reference", "fixed-500-300-2021")
    with xr.open_dataset(candidate / "heat_budget.nc", engine="h5netcdf") as opened:
        changed = opened.load()
    changed["T_domain_avg"][0] += 1.0e-9
    changed.to_netcdf(candidate / "heat_budget.nc", engine="h5netcdf", mode="w")

    report = validator.validate_run(
        candidate,
        profile_name="fixed-500-300-2021",
        expected_commit=commit,
        expected_cache=cache,
        reference_dir=reference,
    )

    comparison = report["reference_comparison"]
    assert comparison["dataset_identical"] is False
    assert comparison["dataset_scientifically_equivalent"] is True
    assert comparison["variables"]["T_domain_avg"]["identical"] is False


def test_validate_run_rejects_difference_above_scientific_tolerance(tmp_path):
    candidate, cache, commit = _write_run(tmp_path / "candidate", "fixed-500-300-2021")
    reference, _, _ = _write_run(tmp_path / "reference", "fixed-500-300-2021")
    with xr.open_dataset(candidate / "heat_budget.nc", engine="h5netcdf") as opened:
        changed = opened.load()
    changed["T_domain_avg"][0] += 1.0e-4
    changed.to_netcdf(candidate / "heat_budget.nc", engine="h5netcdf", mode="w")

    with pytest.raises(validator.ArtifactValidationError, match="scientific tolerance"):
        validator.validate_run(
            candidate,
            profile_name="fixed-500-300-2021",
            expected_commit=commit,
            expected_cache=cache,
            reference_dir=reference,
        )


def test_validate_run_rejects_scientific_difference(tmp_path):
    candidate, cache, commit = _write_run(tmp_path / "candidate", "fixed-500-300-2021")
    reference, _, _ = _write_run(tmp_path / "reference", "fixed-500-300-2021")
    with xr.open_dataset(candidate / "heat_budget.nc", engine="h5netcdf") as opened:
        changed = opened.load()
    changed["adiabatic_term"][0] = 1.0
    changed.to_netcdf(candidate / "heat_budget.nc", engine="h5netcdf", mode="w")

    with pytest.raises(validator.ArtifactValidationError, match="diabatic_residual"):
        validator.validate_run(
            candidate,
            profile_name="fixed-500-300-2021",
            expected_commit=commit,
            expected_cache=cache,
            reference_dir=reference,
        )


def test_source_lineage_difference_requires_explicit_option(tmp_path):
    reference, _, _ = _write_run(tmp_path, "fixed-500-300-2021")
    candidate = _dataset("fixed-500-300-2021")
    candidate["T_domain_avg"].attrs["ehb_source_variable"] = "temperature"
    profile = validator.PROFILES["fixed-500-300-2021"]
    with pytest.raises(validator.ArtifactValidationError, match="attributes differ"):
        validator._compare_reference(candidate, [], reference, profile)
    # This focused array comparison has no requested plot comparison.
    from dataclasses import replace

    profile = replace(profile, required_pngs=())
    report = validator._compare_reference(
        candidate, [], reference, profile, allow_source_provenance_difference=True
    )
    assert report["numeric_arrays_identical"]
    assert not report["dataset_identical"]
    assert not report["metadata_identical"]
    assert report["source_provenance_differences"] == {
        "T_domain_avg": {"candidate": "temperature", "reference": None}
    }
    assert candidate.T_domain_avg.attrs["ehb_source_variable"] == "temperature"


@pytest.mark.parametrize(
    "change", ["units", "values", "unknown_provenance", "coordinate"]
)
def test_lineage_option_preserves_other_reference_guards(tmp_path, change):
    from dataclasses import replace

    reference, _, _ = _write_run(tmp_path, "fixed-500-300-2021")
    candidate = _dataset("fixed-500-300-2021")
    candidate["T_domain_avg"].attrs["ehb_source_variable"] = "temperature"
    if change == "units":
        candidate["T_domain_avg"].attrs["units"] = "degC"
    elif change == "values":
        candidate["T_domain_avg"][0] += 1e-4
    elif change == "unknown_provenance":
        candidate["T_domain_avg"].attrs["ehb_source_variable"] = (
            "unrecognized_temperature"
        )
    else:
        candidate = candidate.assign_coords(
            time=candidate.time + np.timedelta64(1, "h")
        )
    with pytest.raises(validator.ArtifactValidationError):
        validator._compare_reference(
            candidate,
            [],
            reference,
            replace(validator.PROFILES["fixed-500-300-2021"], required_pngs=()),
            allow_source_provenance_difference=True,
        )


def _pinned_config(tmp_path, content):
    repo = tmp_path / "source"
    (repo / "src").mkdir(parents=True)
    (repo / "src/config.py").write_text(content)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "src/config.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "Runtime defaults",
        ],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    return repo, commit


@pytest.mark.parametrize(
    ("cli_value", "default", "accepted"),
    [
        (None, False, True),
        (None, True, False),
        (False, True, True),
        (True, False, False),
    ],
)
def test_runtime_control_uses_pinned_default_and_preserves_explicit_override(
    tmp_path, monkeypatch, cli_value, default, accepted
):
    repo, commit = _pinned_config(
        tmp_path, f"DEFAULT_CONSTANT_TEMPERATURE_TEST: bool = {default}\n"
    )
    # The validator must not use this changed working-tree configuration.
    (repo / "src/config.py").write_text(
        f"DEFAULT_CONSTANT_TEMPERATURE_TEST: bool = {not default}\n"
    )
    monkeypatch.setattr(validator, "SOURCE_ROOT", repo)
    run_dir, cache, _ = _write_run(tmp_path, "fixed-500-300-2021", commit=commit)
    path = run_dir / "run_info.json"
    info = json.loads(path.read_text())
    info["cli_args"]["constant_temperature_test"] = cli_value
    path.write_text(json.dumps(info))
    kwargs = {
        "profile_name": "fixed-500-300-2021",
        "expected_commit": commit,
        "expected_cache": cache,
    }
    if not accepted:
        with pytest.raises(validator.ArtifactValidationError, match="test was enabled"):
            validator.validate_run(run_dir, **kwargs)
        return
    report = validator.validate_run(run_dir, **kwargs)
    resolved = report["runtime_controls"]["constant_temperature_test"]
    assert resolved["value"] is False
    assert resolved["source"] == (
        f"{commit}:src/config.py" if cli_value is None else "cli_args"
    )
    if cli_value is None:
        assert len(resolved["configuration_sha256"]) == 64
    assert json.loads(path.read_text()) == info


@pytest.mark.parametrize(
    "definition",
    [
        "UNRELATED = False\n",
        "DEFAULT_CONSTANT_TEMPERATURE_TEST = None\n",
        "DEFAULT_CONSTANT_TEMPERATURE_TEST = bool(0)\n",
        "DEFAULT_CONSTANT_TEMPERATURE_TEST = False\nDEFAULT_CONSTANT_TEMPERATURE_TEST = True\n",
        "if True:\n    DEFAULT_CONSTANT_TEMPERATURE_TEST = False\n",
    ],
)
def test_runtime_control_rejects_unverifiable_pinned_defaults(
    tmp_path, monkeypatch, definition
):
    repo, commit = _pinned_config(tmp_path, definition)
    monkeypatch.setattr(validator, "SOURCE_ROOT", repo)
    info = _run_info("fixed-500-300-2021", commit, tmp_path / "cache")
    info["cli_args"]["constant_temperature_test"] = None
    with pytest.raises(validator.ArtifactValidationError, match="Pinned"):
        validator._validate_provenance(
            info,
            validator.PROFILES["fixed-500-300-2021"],
            expected_commit=commit,
            expected_cache=tmp_path / "cache",
        )


@pytest.mark.parametrize("value", [0, 1, "False", "True"])
def test_runtime_control_rejects_non_boolean_cli_values(tmp_path, value):
    info = _run_info("fixed-500-300-2021", "a" * 40, tmp_path / "cache")
    info["cli_args"]["constant_temperature_test"] = value
    with pytest.raises(
        validator.ArtifactValidationError, match="Invalid runtime control"
    ):
        validator._validate_provenance(
            info,
            validator.PROFILES["fixed-500-300-2021"],
            expected_commit="a" * 40,
            expected_cache=tmp_path / "cache",
        )


def test_runtime_control_rejects_missing_cli_field(tmp_path):
    info = _run_info("fixed-500-300-2021", "a" * 40, tmp_path / "cache")
    del info["cli_args"]["constant_temperature_test"]
    with pytest.raises(
        validator.ArtifactValidationError, match="Missing runtime control"
    ):
        validator._validate_provenance(
            info,
            validator.PROFILES["fixed-500-300-2021"],
            expected_commit="a" * 40,
            expected_cache=tmp_path / "cache",
        )


@pytest.mark.parametrize("commit", ["HEAD", "f" * 40])
def test_runtime_control_rejects_unavailable_source(tmp_path, monkeypatch, commit):
    repo, _ = _pinned_config(tmp_path, "DEFAULT_CONSTANT_TEMPERATURE_TEST = False\n")
    monkeypatch.setattr(validator, "SOURCE_ROOT", repo)
    info = _run_info("fixed-500-300-2021", commit, tmp_path / "cache")
    info["cli_args"]["constant_temperature_test"] = None
    with pytest.raises(
        validator.ArtifactValidationError, match="recorded Git commit|unavailable"
    ):
        validator._validate_provenance(
            info,
            validator.PROFILES["fixed-500-300-2021"],
            expected_commit=commit,
            expected_cache=tmp_path / "cache",
        )
