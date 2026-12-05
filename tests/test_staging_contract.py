"""Offline contracts for both acquisition layouts and legacy readers."""

import hashlib
import json
import sqlite3
from dataclasses import asdict, replace

import numpy as np
import pytest
import xarray as xr
import xarray.testing as xrt
from test_arco_cache import _canonical_dataset, _request, _source_cfg

from src import budget, grid, specs
from src_arco import cache, catalog, contracts, selection
from src_arco.campaign import Campaign


def source():
    ds = _canonical_dataset()
    # Nonzero interior winds, realistic nonuniform T and unequal surface pressures.
    ds["T"] = (270.0 + ds.T * 0.001).assign_attrs(units="K")
    ds["u"] = ds.u * 0.001 + 2.0
    ds["v"] = ds.v * -0.001 - 1.0
    ds["w"] = ds.w * 1e-6 - 0.01
    ds["sp"] = ds.sp + xr.DataArray(
        np.arange(ds.sizes["lon"]) * -2200.0, dims="lon", coords={"lon": ds.lon}
    )
    return ds


@pytest.mark.parametrize("mode", ["flux-cube", "full-cube"])
@pytest.mark.parametrize(
    "top,bottom,expected",
    [
        (
            70000.0,
            None,
            [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650],
        ),
        (70000.0, 85000.0, [875, 850, 825, 800, 775, 750, 700, 650]),
        (85000.0, 100000.0, [1000, 975, 950, 925, 900, 875, 850, 825]),
        (100.0, 1000.0, [20, 10, 7, 5, 3, 2, 1]),
        (100.0, 100000.0, None),
    ],
)
def test_bounded_pressure_padding_and_original_geometry(mode, top, bottom, expected):
    request = replace(
        _request(),
        zg_top_pressure=top,
        zg_bottom="surface_pressure" if bottom is None else "pressure_level",
        zg_bottom_pressure=bottom,
    )
    ds = source()
    tile = cache.build_arco_cache_tile(
        ds,
        request,
        include_benchmark_variables=False,
        staging_spec=specs.StagingSpec(mode, "integration"),
    )
    levels = (
        contracts.NATIVE_PRESSURE_LEVELS_PA
        if expected is None
        else np.array(expected) * 100.0
    )
    np.testing.assert_array_equal(tile.level, levels)
    reference = selection.with_pressure_bounds_from_levels(ds)
    for name in ("p_start", "p_end", "p_mid"):
        xrt.assert_identical(tile[name], reference[name].sel(level=tile.level))
    core = selection.select_staging_vertical_extent(reference, request)
    selected = selection.select_staging_vertical_extent(tile, request)
    np.testing.assert_array_equal(core.level, selected.level)
    # Calling the support locator again does not add another halo.
    _, indices, coverage = selection.vertical_coverage_indices(
        tile, request, halo_levels=1
    )
    np.testing.assert_array_equal(tile.level.isel(level=indices), tile.level)
    assert coverage["clipped_at_1000_hpa"] == (
        levels[0] == 100000.0 and core.level[0] == 100000.0
    )
    assert coverage["clipped_at_1_hpa"] == (
        levels[-1] == 100.0 and core.level[-1] == 100.0
    )


@pytest.mark.parametrize("mode", ["flux-cube", "full-cube"])
@pytest.mark.parametrize("policy", ["native-all", "integration"])
@pytest.mark.parametrize("surface_gate", [False, True])
def test_offline_roundtrip_support_and_face_budget_equivalence(
    tmp_path, mode, policy, surface_gate
):
    ds = source()
    request = _request()
    cfg = _source_cfg()
    profile = specs.StagingSpec(mode, policy)
    tile = cache.build_arco_cache_tile(
        ds, request, include_benchmark_variables=False, staging_spec=profile
    )
    cache.write_tile(tmp_path, tile, cfg, request, include_benchmark_variables=False)
    requirements = specs.InputRequirements(surface_fields=surface_gate)
    with cache.load_cache_dataset(
        tmp_path, cfg, request, requirements=requirements
    ) as loaded:
        reference = selection.select_staging_vertical_extent(
            selection.select_staging_horizontal_extent(
                selection.with_pressure_bounds_from_levels(ds), request.bbox
            ),
            request,
        )
        for name in ("T", "w", "sp", "T2m", "u10", "v10"):
            xrt.assert_identical(loaded[name].compute(), reference[name])
        if mode == "full-cube":
            xrt.assert_identical(loaded.u.compute(), reference.u)
            xrt.assert_identical(loaded.v.compute(), reference.v)
        surface = specs.SurfaceBehaviour(
            allow_bottom_overflow=False,
            use_surface_variables=surface_gate,
            surface_variable_mode="combined" if surface_gate else "none",
        )
        results = []
        for data in (reference, loaded):
            domain, halo, domain_spec = grid.determine_domain(
                data, request, eager_loading=True
            )
            results.append(
                budget.calculate_budget(
                    domain,
                    halo,
                    domain_spec,
                    surface,
                    integral_diagnostics_flag=True,
                    plot_dir=str(tmp_path),
                    plot_flag=False,
                )
            )
        xrt.assert_allclose(*results)
    with cache.load_cache_dataset(
        tmp_path,
        cfg,
        request,
        requirements=replace(requirements, pressure_view="support"),
    ) as supported:
        np.testing.assert_array_equal(supported.level, tile.level)
        indices = json.loads(supported.attrs["ehb_input_core_indices"])
        np.testing.assert_array_equal(
            supported.level.isel(level=indices), reference.level
        )
    if mode == "flux-cube":
        with pytest.raises(cache.OfflineCoverageError, match="capabilities"):
            cache.load_cache_dataset(
                tmp_path,
                cfg,
                request,
                requirements=specs.InputRequirements(winds="full"),
            )
    else:
        with cache.load_cache_dataset(
            tmp_path, cfg, request, requirements=specs.InputRequirements(winds="full")
        ) as full:
            assert bool(np.isfinite(full.u).all().compute())


def test_modes_preserve_raw_values_and_identity(tmp_path):
    ds = source()
    req = _request()
    cfg = _source_cfg()
    tiles = [
        cache.build_arco_cache_tile(
            ds,
            req,
            include_benchmark_variables=False,
            staging_spec=specs.StagingSpec(mode),
        )
        for mode in ("flux-cube", "full-cube")
    ]
    for name in ("T", "w", "sp", "T2m", "u10", "v10"):
        xrt.assert_identical(tiles[0][name], tiles[1][name])
    ids = {
        cache.tile_id_for_request(
            cfg,
            req,
            include_benchmark_variables=False,
            staging_spec=specs.StagingSpec(mode, policy),
        )
        for mode in ("flux-cube", "full-cube")
        for policy in ("native-all", "integration")
    }
    assert len(ids) == 4
    cache.write_tile(tmp_path, tiles[0], cfg, req, include_benchmark_variables=False)
    with pytest.raises(ValueError, match="different staging"):
        cache.write_tile(
            tmp_path, tiles[1], cfg, req, include_benchmark_variables=False
        )


@pytest.mark.parametrize(
    "damage",
    [
        "missing_surface",
        "sparse_full",
        "pressure_gap",
        "nonhourly",
        "duplicate",
        "bad_bounds",
    ],
)
def test_invalid_payload_never_published(tmp_path, damage):
    ds = source()
    req = _request()
    cfg = _source_cfg()
    profile = specs.StagingSpec("full-cube")
    tile = cache.build_arco_cache_tile(
        ds, req, include_benchmark_variables=False, staging_spec=profile
    )
    if damage == "missing_surface":
        tile = tile.drop_vars("T2m")
    elif damage == "sparse_full":
        tile["u"].loc[{"lon": 13.0}] = np.nan
    elif damage == "pressure_gap":
        tile = tile.drop_sel(level=87500.0)
    elif damage == "nonhourly":
        tile = tile.isel(time=[0, 2, 4])
    elif damage == "duplicate":
        tile = tile.isel(time=[0, 1, 1, 2, 3])
    else:
        tile = tile.assign_coords(p_start=tile.p_start + 10.0)
    with pytest.raises(ValueError):
        cache.write_tile(tmp_path, tile, cfg, req, include_benchmark_variables=False)
    assert not list(tmp_path.glob("tiles/*.zarr"))


def test_resume_checks_actual_payload_integrity(tmp_path):
    tile = cache.build_arco_cache_tile(
        source(), _request(), include_benchmark_variables=False
    )
    path = cache.write_tile(
        tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=False
    )
    assert cache.exact_tile_exists(
        tmp_path, _source_cfg(), _request(), include_benchmark_variables=False
    )
    (path / "unexpected.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        cache.exact_tile_exists(
            tmp_path, _source_cfg(), _request(), include_benchmark_variables=False
        )


def test_missing_interior_neighbor_is_not_endpoint_clipping():
    ds = source().drop_sel(level=65000.0)
    req = replace(_request(), zg_top_pressure=70000.0)
    with pytest.raises(ValueError, match="65000"):
        selection.vertical_coverage_indices(ds, req, halo_levels=1)
    with pytest.raises(ValueError, match="Pa"):
        selection.vertical_coverage_indices(
            ds.assign_coords(level=ds.level / 100), req, halo_levels=1
        )


def _legacy_fixture(root):
    """Frozen v2 layout, independent of the v3 builder/writer/schema creation."""
    cfg = _source_cfg()
    req = _request()
    data = source().sel(
        level=[100000.0, 90000.0, 80000.0, 70000.0],
        lat=[1.0, 2.0, 3.0, 4.0, 5.0],
        lon=[11.0, 12.0, 13.0, 14.0, 15.0],
    )
    data = data.assign_coords(
        p_start=("level", [105000.0, 95000.0, 85000.0, 75000.0]),
        p_end=("level", [95000.0, 85000.0, 75000.0, 65000.0]),
        p_mid=("level", data.level.values),
    )
    tile = xr.Dataset(
        {
            "T": data.T,
            "w": data.w,
            "sp": data.sp,
            "u_wall": data.u.sel(
                lat=[2.0, 3.0, 4.0], lon=[11.0, 12.0, 14.0, 15.0]
            ).rename(lat="u_lat", lon="u_lon"),
            "v_wall": data.v.sel(
                lat=[1.0, 2.0, 4.0, 5.0], lon=[12.0, 13.0, 14.0]
            ).rename(lat="v_lat", lon="v_lon"),
        },
        attrs={
            "ehb_cache_schema": "staged_arco_cache_v2",
            "ehb_velocity_storage": "wall_only",
        },
    )
    payload = {
        "source": {
            key: getattr(cfg, key)
            for key in ("kind", "arco_path", "time_start", "time_end")
        },
        "request": asdict(req),
        "include_benchmark_variables": False,
        "schema": "staged_arco_cache_v2",
    }
    tile_id = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
        :24
    ]
    path = root / "tiles" / f"{tile_id}.zarr"
    path.parent.mkdir(parents=True)
    tile.to_zarr(path, consolidated=False)
    with sqlite3.connect(root / "cache.sqlite") as conn:
        conn.execute(
            "CREATE TABLE tiles (tile_id TEXT PRIMARY KEY, path TEXT NOT NULL, time_start TEXT, time_end TEXT, lat_min REAL, lat_max REAL, lon_min REAL, lon_max REAL, level_min REAL, level_max REAL, include_benchmark INTEGER NOT NULL, request_json TEXT NOT NULL, source_json TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO tiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                tile_id,
                f"tiles/{tile_id}.zarr",
                str(tile.time.values[0]),
                str(tile.time.values[-1]),
                1.0,
                5.0,
                11.0,
                15.0,
                70000.0,
                100000.0,
                0,
                json.dumps(asdict(req)),
                json.dumps(asdict(cfg)),
                "2026-01-01T00:00:00",
            ),
        )
    return tile_id


def test_legacy_read_only_and_hash_compatibility(tmp_path):
    tile_id = _legacy_fixture(tmp_path)
    assert tile_id == cache.tile_id_for_request(
        _source_cfg(), _request(), include_benchmark_variables=False, staging_spec=None
    )
    database = tmp_path / "cache.sqlite"
    before = database.read_bytes()
    mtime = database.stat().st_mtime_ns
    with cache.load_cache_dataset(tmp_path, _source_cfg(), _request()) as loaded:
        assert loaded.sizes["level"] == 3
        assert "T2m" not in loaded
    assert database.read_bytes() == before and database.stat().st_mtime_ns == mtime
    for requirements in (
        specs.InputRequirements(winds="full"),
        specs.InputRequirements(surface_fields=True),
    ):
        with pytest.raises(cache.OfflineCoverageError):
            cache.load_cache_dataset(
                tmp_path, _source_cfg(), _request(), requirements=requirements
            )
    with pytest.raises(ValueError, match="Legacy catalogs are read-only"):
        cache.init_cache_root(tmp_path)


def test_missing_catalog_read_does_not_create_paths(tmp_path):
    root = tmp_path / "absent"
    with pytest.raises(cache.OfflineCoverageError):
        cache.load_cache_dataset(root, _source_cfg(), _request())
    assert not root.exists()


def test_v1_campaign_normalization_unchanged():
    from test_staged_arco_shards import _campaign

    legacy = replace(_campaign(), staging_spec=None)
    payload = legacy.to_mapping()
    assert payload["schema_version"] == 1 and "data_contract" not in payload["staging"]
    assert Campaign.from_mapping(payload).canonical_json() == legacy.canonical_json()
    new = _campaign()
    assert Campaign.from_mapping(new.to_mapping()) == new
    assert new.sha256() != legacy.sha256()


def test_surface_gate_checks_alignment_and_completeness(tmp_path):
    ds = source()
    ds["T2m"].loc[{"time": ds.time.values[0]}] = np.nan
    tile = cache.build_arco_cache_tile(
        ds, _request(), include_benchmark_variables=False
    )
    cache.write_tile(
        tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=False
    )
    with cache.load_cache_dataset(tmp_path, _source_cfg(), _request()):
        pass
    with pytest.raises(cache.OfflineCoverageError, match="finite surface coverage"):
        cache.load_cache_dataset(
            tmp_path,
            _source_cfg(),
            _request(),
            requirements=specs.InputRequirements(surface_fields=True),
        )


@pytest.mark.parametrize("mode", ["flux-cube", "full-cube"])
def test_benchmark_roundtrip_remains_separate_from_surface_fields(tmp_path, mode):
    tile = cache.build_arco_cache_tile(
        source(),
        _request(),
        include_benchmark_variables=True,
        staging_spec=specs.StagingSpec(mode),
    )
    cache.write_tile(
        tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=True
    )
    with cache.load_cache_dataset(
        tmp_path, _source_cfg(), _request(), include_benchmark_variables=True
    ) as benchmark:
        assert set(benchmark.data_vars) == set(cache.variables.BENCHMARK_VAR_NAMES)
        assert bool((benchmark.vithe == 50.0).all().compute())


def test_io_surface_gate_and_full_wind_requirements(tmp_path):
    from src import io

    profile = specs.StagingSpec("full-cube", "integration")
    tile = cache.build_arco_cache_tile(
        source(), _request(), include_benchmark_variables=False, staging_spec=profile
    )
    cache.write_tile(
        tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=False
    )
    cfg = replace(
        _source_cfg(), kind="staged_arco_cache", staged_cache_root=str(tmp_path)
    )
    surface = specs.SurfaceBehaviour(
        allow_bottom_overflow=False,
        use_surface_variables=True,
        surface_variable_mode="combined",
    )
    with io.load_dataset(
        cfg,
        surface,
        _request(),
        requirements=specs.InputRequirements(
            winds="full", surface_fields=True, pressure_view="support"
        ),
    ) as loaded:
        assert loaded.sizes["level"] == tile.sizes["level"]
        xrt.assert_equal(loaded.T2m.compute(), tile.T2m)


def test_catalog_initialization_race_is_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        roots = list(pool.map(lambda _: cache.init_cache_root(tmp_path), range(8)))
    assert roots == [tmp_path] * 8
    with catalog.connect_readonly(tmp_path) as conn:
        assert catalog.read_staging_spec(conn) == specs.StagingSpec()
    assert not list(tmp_path.glob(".catalog.*.tmp"))


@pytest.mark.parametrize("bottom", [None, 85000.0])
@pytest.mark.parametrize("overflow", [False, True])
def test_padding_contributes_zero_volume_and_preserves_overflow(bottom, overflow):
    from src import weights

    request = replace(
        _request(),
        zg_top_pressure=70000.0,
        zg_bottom="surface_pressure" if bottom is None else "pressure_level",
        zg_bottom_pressure=bottom,
    )
    ds = source()
    ds["sp"] = ds.sp + 4000.0
    support = cache.build_arco_cache_tile(
        ds,
        request,
        include_benchmark_variables=False,
        staging_spec=specs.StagingSpec("full-cube", "integration"),
    )
    core = selection.select_staging_vertical_extent(support, request)
    surface = specs.SurfaceBehaviour(
        allow_bottom_overflow=overflow,
        use_surface_variables=False,
        surface_variable_mode="none",
    )
    volumes = []
    for data in (core, support):
        domain, _, domain_spec = grid.determine_domain(data, request)
        occupancy = weights.volume_weights(domain, domain_spec, surface)
        extra = np.setdiff1d(domain.level.values, core.level.values)
        if extra.size:
            assert bool((occupancy.sel(level=extra) == 0).all())
        volumes.append(
            (occupancy * grid.get_cell_volumes(domain)).sum(("level", "lat", "lon"))
        )
    xrt.assert_allclose(*volumes)


def test_resume_rejects_modified_catalog_identity(tmp_path):
    tile = cache.build_arco_cache_tile(
        source(), _request(), include_benchmark_variables=False
    )
    cache.write_tile(
        tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=False
    )
    with sqlite3.connect(tmp_path / "cache.sqlite") as conn:
        altered = asdict(_source_cfg())
        altered["arco_path"] = "gs://different-source.zarr"
        conn.execute("UPDATE tiles SET source_json = ?", (json.dumps(altered),))
    with pytest.raises(ValueError, match="catalog identity"):
        cache.exact_tile_exists(
            tmp_path, _source_cfg(), _request(), include_benchmark_variables=False
        )


def test_publication_requires_actual_horizontal_coverage(tmp_path):
    tile = cache.build_arco_cache_tile(
        source(),
        _request(),
        include_benchmark_variables=False,
        staging_spec=specs.StagingSpec("full-cube"),
    )
    tile = tile.assign_coords(lat=tile.lat + 20.0)
    with pytest.raises(ValueError, match="requested lat"):
        cache.write_tile(
            tmp_path, tile, _source_cfg(), _request(), include_benchmark_variables=False
        )
    assert not list(tmp_path.glob("tiles/*.zarr"))
