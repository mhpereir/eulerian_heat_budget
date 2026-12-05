"""Negative and cross-layout tests for the real-data acceptance audit."""

import json
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from test_arco_cache import _request
from test_flux_gradients_project import paths
from test_staging_contract import source

from scripts import validate_staging_acceptance as audit
from src import specs
from src_arco import cache
from src_arco.campaign import Campaign


def tiles():
    ds = source()
    ds["sp"] = xr.full_like(ds.sp, 100000.0)
    request = replace(
        _request(),
        zg_top_pressure=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pressure=50000.0,
    )
    return tuple(
        cache.build_arco_cache_tile(
            ds, request, include_benchmark_variables=False, staging_spec=profile
        )
        for profile in (
            specs.StagingSpec("flux-cube"),
            specs.StagingSpec("full-cube"),
            None,
        )
    )


def test_every_shared_sample_and_native_geometry_match():
    f, c, old = tiles()
    result = audit.compare_tile_blocks(f, c, old)
    assert result["minimum_surface_pressure_pa"] == 100000.0
    assert result["exact_shared_values"]["T"] == f.T.size


@pytest.mark.parametrize(
    "mutation", ["shared", "interior", "surface", "terrain", "time"]
)
def test_reject_corrupt_or_incompatible_real_data(mutation):
    f, c, old = tiles()
    if mutation == "shared":
        c["T"] = c.T + 1.0
    elif mutation == "interior":
        c = c.copy(deep=True)
        c["u"].values[0, 0, c.sizes["lat"] // 2, c.sizes["lon"] // 2] = np.nan
    elif mutation == "surface":
        f["T2m"] = xr.full_like(f.T2m, np.nan)
        c["T2m"] = xr.full_like(c.T2m, np.nan)
    elif mutation == "terrain":
        f["sp"] = xr.full_like(f.sp, 49900.0)
    else:
        old = old.assign_coords(time=old.time + np.timedelta64(1, "h"))
    with pytest.raises((ValueError, AssertionError)):
        audit.compare_tile_blocks(f, c, old)


def test_direct_source_audit_checks_all_levels_and_interior_winds():
    _, full, _ = tiles()
    reverse = {
        value: key
        for key, value in {
            **audit.variables.ARCO_CORE_VAR_MAP,
            **audit.variables.ARCO_SURFACE_VAR_MAP,
        }.items()
    }
    raw = (
        full[["u", "v", "T2m", "u10", "v10"]]
        .rename({key: reverse[key] for key in ("u", "v", "T2m", "u10", "v10")})
        .rename({"lat": "latitude", "lon": "longitude"})
    )
    raw = raw.assign_coords(level=raw.level / 100.0, longitude=raw.longitude % 360.0)
    report = audit.source_sample(raw, full)
    assert report["fields"]["u"]["samples"] == 37
    raw["u_component_of_wind"] = raw.u_component_of_wind + 0.25
    with pytest.raises(ValueError, match="Independent ARCO sample"):
        audit.source_sample(raw, full)


def test_validation_dependencies_bind_modes_and_keep_legacy_read_only(tmp_path):
    resolved = paths(tmp_path)
    settings = {
        "acceptance": {
            "producer_commit": "a" * 40,
            "calculation_commit": "a" * 40,
            "legacy_cache": str(resolved.protected_roots[0] / "cache"),
            "legacy_budget": str(resolved.protected_roots[0] / "budget.nc"),
        }
    }
    for mode, job in (("flux-cube", "123.venus"), ("full-cube", "124.venus")):
        output = resolved.data / "run-budget" / "pnw_bartusek" / mode / "run"
        output.mkdir(parents=True)
        cache_root = resolved.data / "staged-zarr" / "pnw_bartusek" / mode / "campaign"
        settings["acceptance"][mode + "_output"] = str(output)
        settings["acceptance"][mode + "_cache"] = str(cache_root)
        record = {
            "git": {"commit": "a" * 40},
            "settings": {
                "calculation": {"use_surface_variables": False},
                "campaign": {"staging": {"data_contract": {"cube_mode": mode}}},
            },
            "paths": {"output": str(output), "cache": str(cache_root)},
            "job_id": job,
        }
        (output / "research_execution.json").write_text(json.dumps(record))
    assert audit.acceptance_dependencies(settings, resolved) == "123.venus:124.venus"
    settings["acceptance"]["legacy_cache"] = str(resolved.data / "untrusted-cache")
    with pytest.raises(ValueError, match="read-only legacy root"):
        audit.acceptance_dependencies(settings, resolved)


def test_fixed_season_profile_includes_centered_endpoints():
    campaign = Campaign(
        campaign_id="test",
        start_year=2021,
        end_year=2021,
        start_month_day="05-01",
        end_month_day="10-31",
        region="pnw_bartusek",
        bbox=None,
        margin_n=1,
        zg_top_pa=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pa=50000.0,
        allow_bottom_overflow=False,
        time_chunk="month",
        attempt_timeout_seconds=10800.0,
        include_benchmark_variables=False,
    )
    p = audit.profile_for(campaign, 2021)
    assert p.time_count == 4414
    assert np.datetime64(p.time_start) == np.datetime64("2021-05-01T01")
    assert np.datetime64(p.time_end) == np.datetime64("2021-10-31T22")
