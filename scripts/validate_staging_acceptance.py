#!/usr/bin/env python3
"""Read-only real-data audit of paired staging campaigns and a legacy reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import xarray as xr

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts import validate_budget_artifacts as artifacts
from src import config, io, specs
from src_arco import contracts, variables
from src_arco.campaign import Campaign
from src_arco.consolidation import validate_year_shard_content, year_shard_root
from src_arco.shard_artifacts import atomic_write_json, validate_completed_shard


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acceptance_dependencies(settings, paths):
    """Bind validation to recorded research calculations, without touching inputs."""
    audit = settings["acceptance"]
    dependencies = []
    for mode in ("flux-cube", "full-cube"):
        output = Path(audit[mode + "_output"]).resolve()
        expected_parent = paths.data / "run-budget" / "pnw_bartusek" / mode
        require(
            output.parent == expected_parent,
            "Comparison output escapes its mode namespace.",
        )
        record = json.loads((output / "research_execution.json").read_text())
        require(
            record["git"]["commit"] == audit["calculation_commit"],
            "Budget producer differs.",
        )
        require(
            record["settings"]["calculation"]["use_surface_variables"] is False,
            "Surface gate must be off.",
        )
        require(
            record["settings"]["campaign"]["staging"]["data_contract"]["cube_mode"]
            == mode,
            "Budget mode differs.",
        )
        require(
            Path(record["paths"]["output"]).resolve() == output,
            "Budget output binding differs.",
        )
        require(
            record["paths"]["cache"] == audit[mode + "_cache"],
            "Budget cache binding differs.",
        )
        expected_cache_parent = paths.data / "staged-zarr" / "pnw_bartusek" / mode
        require(
            Path(audit[mode + "_cache"]).resolve().parent == expected_cache_parent,
            "Cache escapes its mode namespace.",
        )
        job = record["job_id"]
        require(
            re.fullmatch(r"\d+\.[A-Za-z0-9_.-]+", job) is not None,
            "Expected a serial PBS calculation.",
        )
        dependencies.append(job)
    for key in ("legacy_cache", "legacy_budget"):
        path = Path(audit[key]).resolve()
        require(
            any(path.is_relative_to(p) for p in paths.protected_roots),
            "Reference must be inside a recorded read-only legacy root.",
        )
    return ":".join(dependencies)


def compare_exact(actual, expected, label):
    require(actual.dims == expected.dims, f"{label}: dimension order differs.")
    require(actual.dtype == expected.dtype, f"{label}: dtype differs.")
    for dim in actual.dims:
        np.testing.assert_array_equal(
            actual[dim].values, expected[dim].values, err_msg=f"{label}: {dim}"
        )
    a, b = actual.values, expected.values
    require(np.array_equal(a, b, equal_nan=True), f"{label}: raw values differ.")
    return int(a.size)


def compare_tile_blocks(flux, full, legacy):
    """Check every raw shared sample while bounding materialization to 24 hours."""
    for name in ("level", "p_start", "p_end", "p_mid", "lat", "lon", "time"):
        compare_exact(flux[name], full[name], name)
    for name in ("level", "p_start", "p_end", "p_mid"):
        compare_exact(
            flux[name].sel(level=legacy.level), legacy[name], "legacy-" + name
        )
    counts = {}
    minimum_sp = np.inf
    for start in range(0, flux.sizes["time"], 24):
        sl = {"time": slice(start, start + 24)}
        f, c, old = flux.isel(**sl), full.isel(**sl), legacy.isel(**sl)
        minimum_sp = min(minimum_sp, float(f.sp.min()))
        require(
            minimum_sp > 50000.0,
            "Surface intersects the fixed atmosphere-only layer or its horizontal donors.",
        )
        for name in ("T", "w", "sp", "T2m", "u10", "v10"):
            counts[name] = counts.get(name, 0) + compare_exact(f[name], c[name], name)
            if name in ("T2m", "u10", "v10"):
                require(np.isfinite(f[name].values).all(), f"Nonfinite {name}.")
        for name, axis in (("u", "u"), ("v", "v")):
            wall = (
                c[name]
                .sel(lat=f[axis + "_lat"].values, lon=f[axis + "_lon"].values)
                .rename({"lat": axis + "_lat", "lon": axis + "_lon"})
            )
            counts[name + "_wall"] = counts.get(name + "_wall", 0) + compare_exact(
                f[name + "_wall"], wall, name + "_wall"
            )
            atmospheric = c.level <= c.sp
            require(
                bool(np.isfinite(c[name]).where(atmospheric, True).all()),
                f"Nonfinite atmospheric interior {name}.",
            )
        for name in ("T", "w", "sp", "u_wall", "v_wall"):
            candidate = (
                f[name].sel(level=old.level) if "level" in f[name].dims else f[name]
            )
            compare_exact(candidate, old[name], "legacy-" + name)
    return {"exact_shared_values": counts, "minimum_surface_pressure_pa": minimum_sp}


def source_sample(source, full):
    """One interior column at the first hour of each monthly tile, all levels."""
    time = full.time.values[0]
    lat = float(full.lat.values[full.sizes["lat"] // 2])
    lon = float(full.lon.values[full.sizes["lon"] // 2])
    report = {"time": str(time), "latitude": lat, "longitude": lon, "fields": {}}
    mapping = {**variables.ARCO_CORE_VAR_MAP, **variables.ARCO_SURFACE_VAR_MAP}
    for raw, name in mapping.items():
        if name not in ("u", "v", "T2m", "u10", "v10"):
            continue
        sample = source[raw].sel(time=time, latitude=lat, longitude=lon % 360)
        stored = full[name].sel(time=time, lat=lat, lon=lon)
        if "level" in sample.dims:
            sample = sample.sel(level=full.level.values / 100.0)
        require(
            np.array_equal(sample.values, stored.values),
            f"Independent ARCO sample differs: {name}, {time}.",
        )
        report["fields"][name] = {
            "samples": int(stored.size),
            "source_units": sample.attrs.get("units"),
            "staged_units": stored.attrs.get("units"),
        }
    return report


def profile_for(campaign, year):
    start, end = campaign.time_window(year)
    count = (
        int((np.datetime64(end) - np.datetime64(start)) / np.timedelta64(1, "h")) + 1
    )
    return artifacts.ValidationProfile(
        time_start=str(np.datetime64(start) + np.timedelta64(1, "h")),
        time_end=str(np.datetime64(end) - np.timedelta64(1, "h")),
        time_count=count - 2,
        input_start=start,
        input_end=end,
        zg_top_pressure=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pressure=50000.0,
        allow_bottom_overflow=False,
        benchmark_variables=False,
        png_count=0,
        required_pngs=(),
    )


def validate_acceptance(settings, output):
    audit = settings["acceptance"]
    output = Path(output)
    report_path = output / "acceptance.json"
    require(not report_path.exists(), "Acceptance report already exists.")
    year = audit["year"]
    require(type(year) is int, "Year must be an integer.")
    report = {
        "status": "validating",
        "configuration": audit,
        "campaigns": {},
        "months": [],
        "budgets": {},
    }
    rows = {}
    campaigns = {}
    for label in ("flux-cube", "full-cube", "legacy"):
        root = Path(audit[label + "_cache"])
        campaign = Campaign.from_file(root / "campaign.json")
        campaigns[label] = campaign
        require(
            campaign.region == "pnw_bartusek" and campaign.margin_n == 1,
            "Unexpected horizontal domain.",
        )
        require(
            campaign.zg_top_pa == 30000.0
            and campaign.zg_bottom_pa == 50000.0
            and campaign.zg_bottom == "pressure_level"
            and not campaign.allow_bottom_overflow,
            "Unexpected pressure domain.",
        )
        require(
            campaign.time_window(year)
            == (f"{year}-05-01T00:00:00", f"{year}-10-31T23:00:00"),
            "Unexpected season.",
        )
        if label != "legacy":
            require(
                campaign.staging_spec == specs.StagingSpec(label, "native-all"),
                "Unexpected staging policy.",
            )
            require(
                campaign.start_year == campaign.end_year == year,
                "Expected one acquisition year.",
            )
        else:
            require(
                campaign.staging_spec is None, "Reference is not a legacy campaign."
            )
        shard = year_shard_root(root, year)
        marker, _ = validate_completed_shard(
            shard, campaign_sha256=campaign.sha256(), year=year, verify_hashes=True
        )
        producer = (
            audit["legacy_commit"] if label == "legacy" else audit["producer_commit"]
        )
        require(marker["git_commit"] == producer, "Unexpected shard producer.")
        values, _ = validate_year_shard_content(shard, campaign, year)
        rows[label] = sorted(values, key=lambda item: item["time_start"])
        require(len(values) == 6, "Expected six monthly tiles.")
        report["campaigns"][label] = {
            "campaign_sha256": campaign.sha256(),
            "manifest_sha256": sha256(shard / "shard-manifest.json"),
            "marker_sha256": sha256(shard / "_SUCCESS.json"),
            "producer_commit": producer,
            "tiles": len(values),
            "hours": 4416,
        }
        print(
            f"Validated {label} shard, payload hashes and hourly coverage.", flush=True
        )
    atomic_write_json(output / "input-validation.json", report)
    source_cfg = specs.DataSourceConfig(
        kind="arco_era5", arco_path=config.DEFAULT_ARCO_PATH
    )
    with io._open_arco_zarr_with_retry(source_cfg, chunks=None) as source:
        for index in range(6):
            with ExitStack() as stack:
                datasets = {}
                for label in rows:
                    row = rows[label][index]
                    path = (
                        year_shard_root(Path(audit[label + "_cache"]), year)
                        / row["path"]
                    )
                    datasets[label] = stack.enter_context(
                        xr.open_zarr(
                            path,
                            chunks=None,
                            consolidated=False,
                            decode_timedelta=False,
                        )
                    )
                f, c, old = (
                    datasets[key] for key in ("flux-cube", "full-cube", "legacy")
                )
                require(
                    np.array_equal(f.level, contracts.NATIVE_PRESSURE_LEVELS_PA),
                    "Missing native levels.",
                )
                month = compare_tile_blocks(f, c, old)
                month["source_sample"] = source_sample(source, c)
                report["months"].append(month)
                atomic_write_json(output / f"month-{index + 5:02d}.json", month)
                print(f"Compared all raw values for month {index + 5:02d}.", flush=True)
    profile = profile_for(campaigns["flux-cube"], year)
    baseline_dir = output / "legacy-reference"
    baseline_dir.mkdir(exist_ok=False)
    shutil.copyfile(audit["legacy_budget"], baseline_dir / "heat_budget.nc")
    reference_manifest = (
        Path(audit["legacy_budget"]).parent.parent / "production_run.json"
    )
    reference_info = json.loads(reference_manifest.read_text())
    require(
        reference_info["git"]["commit"] == audit["legacy_commit"]
        and not reference_info["git"]["dirty"],
        "Legacy budget producer differs.",
    )
    require(
        reference_info["source_spec"]["staged_cache_root"] == audit["legacy_cache"],
        "Legacy budget cache differs.",
    )
    require(
        reference_info["request"]
        == {
            "bbox": [40, 60, -130, -110],
            "margin_n": 1,
            "zg_top_pressure": 30000.0,
            "zg_bottom": "pressure_level",
            "zg_bottom_pressure": 50000.0,
        },
        "Legacy budget domain differs.",
    )
    require(
        reference_info["surface_behaviour"]
        == {
            "allow_bottom_overflow": False,
            "use_surface_variables": False,
            "surface_variable_mode": "none",
        },
        "Legacy budget surface settings differ.",
    )
    report["legacy_budget_manifest_sha256"] = sha256(reference_manifest)
    reference_hash = sha256(audit["legacy_budget"])
    require(
        reference_hash == sha256(baseline_dir / "heat_budget.nc"),
        "Reference copy checksum differs.",
    )
    with xr.open_dataset(baseline_dir / "heat_budget.nc", engine="h5netcdf") as ds:
        report["budgets"]["legacy"] = {
            "sha256": reference_hash,
            "validation": artifacts._validate_dataset(ds.load(), profile),
        }
    loaded = {}
    for label in ("flux-cube", "full-cube"):
        budget_root = Path(audit[label + "_output"])
        execution = json.loads((budget_root / "research_execution.json").read_text())
        run = budget_root / str(year) / execution["job_id"]
        info = json.loads((run / "run_info.json").read_text())
        require(
            info["git"]["commit"] == audit["calculation_commit"]
            and not info["git"]["dirty"],
            "Budget provenance differs.",
        )
        require(
            not info["surface_behaviour"]["use_surface_variables"],
            "Budget surface gate differs.",
        )
        with xr.open_dataset(run / "heat_budget.nc", engine="h5netcdf") as ds:
            loaded[label] = ds.load()
        report["budgets"][label] = {
            "sha256": sha256(run / "heat_budget.nc"),
            "validation": artifacts._validate_dataset(loaded[label], profile),
            "legacy_comparison": artifacts._compare_reference(
                loaded[label],
                [],
                baseline_dir,
                profile,
                allow_source_provenance_difference=True,
            ),
        }
    flux_execution = json.loads(
        (Path(audit["flux-cube_output"]) / "research_execution.json").read_text()
    )
    flux_run = Path(audit["flux-cube_output"]) / str(year) / flux_execution["job_id"]
    report["full_vs_flux_budget"] = artifacts._compare_reference(
        loaded["full-cube"],
        [],
        flux_run,
        profile,
        allow_source_provenance_difference=True,
    )
    require(
        sha256(audit["legacy_budget"]) == reference_hash,
        "Legacy reference changed during comparison.",
    )
    report["status"] = "passed"
    atomic_write_json(report_path, report)
    print(f"Acceptance passed: {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_acceptance(json.loads(args.settings.read_text()), args.output)


if __name__ == "__main__":
    main()
