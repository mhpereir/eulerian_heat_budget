"""Indexed local Zarr cache for staged ARCO ERA5 budget inputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from src import config, specs

from . import catalog, contracts, selection, variables

DB_NAME = "cache.sqlite"
TILES_DIR = "tiles"
LOCK_DIR = ".write.lock"
CACHE_SCHEMA = contracts.CACHE_SCHEMA


class OfflineCoverageError(RuntimeError):
    """Raised when a staged ARCO cache cannot satisfy an offline request."""


def _log_cache_write(message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[info] {timestamp} staged cache: {message}", flush=True)


@dataclass(frozen=True)
class _TileRecord:
    tile_id: str
    path: Path
    time_start: str | None
    time_end: str | None
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    level_min: float
    level_max: float
    include_benchmark: bool
    request: dict
    source: dict
    created_at: str
    staging: specs.StagingSpec | None = None
    payload_sha256: str | None = None


@dataclass(frozen=True)
class _TileWriteMetadata:
    sizes: tuple[tuple[str, int], ...]
    variables: tuple[str, ...]
    time_start: str | None
    time_end: str | None
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    level_min: float
    level_max: float
    staging_json: str = ""
    payload_sha256: str = ""


def init_cache_root(
    cache_root: str | Path, staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC
) -> Path:
    return catalog.initialize(
        cache_root, contracts.normalize_staging_spec(staging_spec)
    )


def _tile_identity_payload(
    source_cfg, request, include_benchmark_variables, staging_spec
):
    payload = {
        "source": {
            key: getattr(source_cfg, key)
            for key in ("kind", "arco_path", "time_start", "time_end")
        },
        "request": asdict(request),
        "include_benchmark_variables": bool(include_benchmark_variables),
        "schema": contracts.LEGACY_CACHE_SCHEMA
        if staging_spec is None
        else CACHE_SCHEMA,
    }
    if staging_spec is not None:
        payload["staging"] = contracts.staging_identity(staging_spec)
    if include_benchmark_variables:
        payload["benchmark_variables"] = list(variables.BENCHMARK_VAR_NAMES)
    return payload


def tile_id_for_request(
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec | None = specs.DEFAULT_STAGING_SPEC,
) -> str:
    payload = _tile_identity_payload(
        source_cfg, request, include_benchmark_variables, staging_spec
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]


def exact_tile_path(
    cache_root: str | Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> Path:
    tile_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    return Path(cache_root) / TILES_DIR / f"{tile_id}.zarr"


def _payload_digest(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_symlink():
        raise ValueError(f"Staged store cannot be a symlink: {path}")
    entries = sorted(path.rglob("*"))
    if any(entry.is_symlink() for entry in entries):
        raise ValueError(f"Staged store contains symbolic links: {path}")
    files = [entry for entry in entries if entry.is_file()]
    if not files:
        raise ValueError(f"Empty staged store: {path}")
    for file in files:
        if file.is_symlink():
            raise ValueError(f"Staged store contains a symlink: {file}")
        item = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                item.update(block)
        digest.update(
            f"{file.relative_to(path).as_posix()}\0{file.stat().st_size}\0{item.hexdigest()}\n".encode()
        )
    return digest.hexdigest()


def exact_tile_exists(
    cache_root: str | Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> bool:
    root = Path(cache_root)
    if not (root / DB_NAME).is_file():
        return False
    tile_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    with _connect_readonly(root) as conn:
        if catalog.read_staging_spec(conn) != staging_spec:
            raise ValueError(
                "Cannot resume a different or legacy staging contract in this root."
            )
        row = conn.execute(
            "SELECT * FROM tiles WHERE tile_id = ?", (tile_id,)
        ).fetchone()
    if row is None:
        return False
    record = _tile_record_from_row(root, row)
    if (
        record.staging != staging_spec
        or record.include_benchmark != include_benchmark_variables
        or not _record_benchmark_contract_matches(record, include_benchmark_variables)
    ):
        raise ValueError("Completed tile catalog identity does not match its key.")
    if not record.path.is_dir():
        return False
    if _payload_digest(record.path) != record.payload_sha256:
        raise ValueError(f"Staged tile integrity check failed: {tile_id}")
    with xr.open_zarr(
        str(record.path), decode_timedelta=False, consolidated=False
    ) as tile:
        contracts.validate_tile_contract(tile, expected=staging_spec)
        contracts.validate_finite_coverage(tile)
        _validate_staging_request(tile, request, staging_spec)
        _require_acquired_times(tile, source_cfg)
        if include_benchmark_variables and not set(
            variables.BENCHMARK_VAR_NAMES
        ).issubset(tile):
            raise ValueError("Completed tile is missing required benchmark fields.")
    return True


def write_tile(
    cache_root: str | Path,
    tile: xr.Dataset,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec | None = None,
) -> Path:
    actual = contracts.validate_tile_contract(tile, expected=staging_spec)
    if actual is None:
        raise ValueError("New writes require a v3 tile; legacy caches are read-only.")
    staging_spec = actual
    root = init_cache_root(cache_root, staging_spec)
    destination = exact_tile_path(
        root,
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    if exact_tile_exists(
        root,
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    ):
        return destination
    if destination.exists():
        raise ValueError(
            f"Unregistered existing tile must not be overwritten: {destination}"
        )
    temporary = _create_temporary_tile_path(
        root,
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    try:
        metadata = _write_temporary_tile(
            root,
            temporary,
            tile,
            source_cfg,
            request,
            include_benchmark_variables=include_benchmark_variables,
            staging_spec=staging_spec,
        )
        return _commit_temporary_tile(
            root,
            temporary,
            metadata,
            source_cfg,
            request,
            include_benchmark_variables=include_benchmark_variables,
            staging_spec=staging_spec,
        )
    except BaseException as exc:
        _remove_temporary_tile(temporary, reason=f"after {type(exc).__name__}: {exc}")
        raise


def _create_temporary_tile_path(
    cache_root: str | Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> Path:
    root = init_cache_root(cache_root, staging_spec)
    tile_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    return _new_tmp_tile_path(root, tile_id)


def _validate_staging_request(tile, request, staging_spec):
    lat_min, lat_max, lon_min, lon_max = map(float, request.bbox)
    for coord, lower, upper in [("lat", lat_min, lat_max), ("lon", lon_min, lon_max)]:
        edges = selection.cell_edges_from_centers(tile[coord], coord)
        if lower < edges.min() or upper > edges.max():
            raise ValueError(f"Tile does not cover the requested {coord} interval.")
    if staging_spec.cube_mode == "flux-cube":
        _validate_wall_coverage(tile, request)
    else:
        selection.wall_stencil_indices(tile, request)
    _, _, expected = selection.vertical_coverage_indices(
        tile,
        request,
        halo_levels=1 if staging_spec.pressure_coverage == "integration" else 0,
    )
    actual = json.loads(tile.attrs["ehb_vertical_coverage"])
    if staging_spec.pressure_coverage == "native-all":
        native = contracts.NATIVE_PRESSURE_LEVELS_PA
        core = np.flatnonzero(np.isin(native, expected["core_levels_pa"]))
        expected.update(
            acquired_levels_pa=native.tolist(),
            core_indices=core.tolist(),
            extra_levels_larger_pressure=int(core[0]),
            extra_levels_smaller_pressure=len(native) - int(core[-1]) - 1,
        )
    if actual != expected:
        raise ValueError(
            "Tile vertical coverage does not match the acquisition request."
        )


def _require_acquired_times(tile, source_cfg):
    if source_cfg.time_start is None or source_cfg.time_end is None:
        raise ValueError("New staged writes require explicit acquisition time bounds.")
    _require_time_coverage(tile, source_cfg)
    if (
        np.datetime64(source_cfg.time_start) != tile.time.values[0]
        or np.datetime64(source_cfg.time_end) != tile.time.values[-1]
    ):
        raise ValueError("Acquired sample times must exactly match the tile identity.")


def _write_temporary_tile(
    cache_root: str | Path,
    tmp_path: str | Path,
    tile: xr.Dataset,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> _TileWriteMetadata:
    root = Path(cache_root)
    tile_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    tmp_path = _validated_tmp_tile_path(root, tmp_path, tile_id)
    contracts.validate_tile_contract(tile, expected=staging_spec)
    contracts.validate_finite_coverage(tile)
    _validate_staging_request(tile, request, staging_spec)
    _require_acquired_times(tile, source_cfg)
    if include_benchmark_variables and not set(variables.BENCHMARK_VAR_NAMES).issubset(
        tile
    ):
        raise ValueError("Missing requested benchmark fields.")
    tile_to_write = _normalize_zarr_chunks(tile, source_cfg)
    _log_cache_write(f"writing temporary zarr store {tmp_path}")
    tile_to_write.to_zarr(str(tmp_path), mode="w", consolidated=False)
    return replace(
        _tile_write_metadata(tile_to_write), payload_sha256=_payload_digest(tmp_path)
    )


def _commit_temporary_tile(
    cache_root: str | Path,
    tmp_path: str | Path,
    metadata: _TileWriteMetadata,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> Path:
    root = init_cache_root(cache_root, staging_spec)
    tile_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=staging_spec,
    )
    tmp_path = _validated_tmp_tile_path(root, tmp_path, tile_id)
    if metadata.staging_json != contracts.staging_json(staging_spec):
        raise ValueError("Child write metadata has the wrong staging contract.")
    if _payload_digest(tmp_path) != metadata.payload_sha256:
        raise ValueError("Temporary staged tile failed its integrity check.")
    with xr.open_zarr(
        str(tmp_path), decode_timedelta=False, consolidated=False
    ) as tile:
        contracts.validate_tile_contract(tile, expected=staging_spec)
        contracts.validate_finite_coverage(tile)
        _validate_staging_request(tile, request, staging_spec)
        _require_acquired_times(tile, source_cfg)
        if include_benchmark_variables and not set(
            variables.BENCHMARK_VAR_NAMES
        ).issubset(tile):
            raise ValueError("Temporary tile is missing requested benchmark fields.")
        if (
            replace(_tile_write_metadata(tile), payload_sha256=metadata.payload_sha256)
            != metadata
        ):
            raise ValueError("Child write metadata disagrees with the written tile.")
    rel_path = Path(TILES_DIR) / f"{tile_id}.zarr"
    destination = root / rel_path
    with _cache_write_lock(root):
        if exact_tile_exists(
            root,
            source_cfg,
            request,
            include_benchmark_variables=include_benchmark_variables,
            staging_spec=staging_spec,
        ):
            _remove_temporary_tile(
                tmp_path, reason="after another writer published the tile"
            )
            return destination
        if destination.exists():
            raise ValueError(f"Refusing to overwrite unregistered tile: {destination}")
        tmp_path.replace(destination)
        _register_tile(
            root,
            tile_id,
            rel_path,
            metadata,
            source_cfg,
            request,
            include_benchmark_variables,
        )
    return destination


def _remove_temporary_tile(tmp_path: str | Path, *, reason: str) -> None:
    path = Path(tmp_path)
    if not path.exists():
        return
    _log_cache_write(f"removing temporary zarr store {path} {reason}")
    shutil.rmtree(path)


def cache_has_coverage(
    cache_root: str | Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool = False,
    requirements: specs.InputRequirements = specs.DEFAULT_INPUT_REQUIREMENTS,
) -> bool:
    try:
        ds = load_cache_dataset(
            cache_root,
            source_cfg,
            request,
            include_benchmark_variables=include_benchmark_variables,
            requirements=requirements,
        )
        ds.close()
    except OfflineCoverageError:
        return False
    return True


def load_cache_dataset(
    cache_root: str | Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool = False,
    requirements: specs.InputRequirements = specs.DEFAULT_INPUT_REQUIREMENTS,
) -> xr.Dataset:
    root = Path(cache_root)
    cfg = _cache_source_cfg_for_lookup(source_cfg)
    opened = []
    try:
        candidates = _candidate_tile_records(
            root, cfg, request, include_benchmark_variables, requirements
        )
        records = _select_tile_records_for_request(
            cfg, request, candidates, include_benchmark_variables
        )
        if not records:
            raise OfflineCoverageError(
                "No staged ARCO cache tiles cover the requested source/time/domain capabilities."
            )
        tiles = []
        for record in records:
            if (
                record.payload_sha256
                and _payload_digest(record.path) != record.payload_sha256
            ):
                raise ValueError(
                    f"Staged tile integrity check failed: {record.tile_id}"
                )
            raw = xr.open_zarr(
                str(record.path), decode_timedelta=False, consolidated=False
            )
            opened.append(raw)
            actual = contracts.validate_tile_contract(raw)
            observed = _tile_write_metadata(raw)
            for name in (
                "lat_min",
                "lat_max",
                "lon_min",
                "lon_max",
                "level_min",
                "level_max",
            ):
                if getattr(observed, name) != getattr(record, name):
                    raise ValueError(f"Catalog {name} disagrees with tile payload.")
            if any(
                np.datetime64(getattr(observed, name))
                != np.datetime64(getattr(record, name))
                for name in ("time_start", "time_end")
            ):
                raise ValueError("Catalog times disagree with tile payload.")
            if actual != record.staging:
                raise ValueError("Tile and catalog staging contracts disagree.")
            contracts.require_capabilities(raw, requirements)
            if actual is not None:
                _validate_staging_request(
                    raw, specs.DomainRequest(**record.request), actual
                )
            contracts.validate_finite_coverage(
                raw, surface_fields=requirements.surface_fields
            )
            tiles.append(
                _select_cached_coverage(
                    raw,
                    cfg,
                    request,
                    require_time_bounds=False,
                    requirements=requirements,
                )
            )
        combined = _combine_time_tiles(tiles)
        if combined is None:
            raise OfflineCoverageError("No staged tiles could be combined.")
        _require_time_coverage(combined, cfg)
        spec = contracts.read_tile_contract(combined)
        if spec is not None and spec.cube_mode == "full-cube":
            _validate_full_cube_coverage(combined)
        else:
            _validate_wall_coverage(combined, request)
        if include_benchmark_variables:
            result = selection.reconstruct_benchmark_dataset(combined, request)
        elif spec is not None and spec.cube_mode == "full-cube":
            result = selection.reconstruct_full_cube_dataset(combined, request)
        else:
            result = selection.reconstruct_sparse_cube_dataset(combined, request)
        result.set_close(lambda: [item.close() for item in opened])
        return result
    except (ValueError, KeyError, FileNotFoundError, sqlite3.Error) as exc:
        for item in opened:
            item.close()
        raise OfflineCoverageError(str(exc)) from exc
    except BaseException:
        for item in opened:
            item.close()
        raise


def _validate_full_cube_coverage(ds: xr.Dataset) -> None:
    for name in ("u", "v"):
        if name not in ds or ds[name].dims != ("time", "level", "lat", "lon"):
            raise OfflineCoverageError(
                f"Full cube is missing complete {name} coordinates."
            )


def build_arco_cache_tile(
    ds: xr.Dataset,
    request: specs.DomainRequest,
    *,
    include_benchmark_variables: bool,
    staging_spec: specs.StagingSpec = specs.DEFAULT_STAGING_SPEC,
) -> xr.Dataset:
    staging_spec = contracts.normalize_staging_spec(staging_spec)
    ds = selection.select_staging_extent(ds, request, staging_spec)
    builder = (
        selection.select_full_cube_tile
        if staging_spec.cube_mode == "full-cube"
        else selection.select_wall_only_tile
    )
    tile = builder(ds, request, include_benchmark_variables=include_benchmark_variables)
    tile.attrs.update(
        ehb_cache_schema=CACHE_SCHEMA,
        ehb_cube_mode=staging_spec.cube_mode,
        ehb_staging_spec=contracts.staging_json(staging_spec),
        ehb_velocity_storage="full_volume"
        if staging_spec.cube_mode == "full-cube"
        else "wall_only",
    )
    contracts.validate_tile_contract(tile, expected=staging_spec)
    return tile


def _select_cached_coverage(
    ds: xr.Dataset,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    *,
    require_time_bounds: bool = True,
    requirements: specs.InputRequirements = specs.DEFAULT_INPUT_REQUIREMENTS,
) -> xr.Dataset:
    if source_cfg.time_start is not None or source_cfg.time_end is not None:
        ds = ds.sel(time=slice(source_cfg.time_start, source_cfg.time_end))
    if not ds.sizes.get("time", 0):
        raise OfflineCoverageError(
            "Staged ARCO cache does not cover the requested time window."
        )
    try:
        ds = selection.select_staging_horizontal_extent(ds, request.bbox)
        if requirements.pressure_view == "core":
            ds = selection.select_staging_vertical_extent(ds, request)
        else:
            core, _, coverage = selection.vertical_coverage_indices(
                ds, request, halo_levels=1
            )
            ds = ds.copy()
            ds.attrs["ehb_input_core_levels_pa"] = json.dumps(
                coverage["core_levels_pa"]
            )
            ds.attrs["ehb_input_core_indices"] = json.dumps(core.tolist())
    except ValueError as exc:
        raise OfflineCoverageError(str(exc)) from exc
    if require_time_bounds:
        _require_time_coverage(ds, source_cfg)
    return ds


def _validate_wall_coverage(ds: xr.Dataset, request: specs.DomainRequest) -> None:
    try:
        indexers = selection.wall_stencil_indices(ds, request)
    except ValueError as exc:
        raise OfflineCoverageError(str(exc)) from exc

    required_u_lon = set(
        np.asarray(ds["lon"].isel(lon=indexers["u_lon"]).values, dtype=float)
    )
    required_v_lat = set(
        np.asarray(ds["lat"].isel(lat=indexers["v_lat"]).values, dtype=float)
    )
    required_u_lat = set(
        np.asarray(ds["lat"].isel(lat=indexers["domain_lat"]).values, dtype=float)
    )
    required_v_lon = set(
        np.asarray(ds["lon"].isel(lon=indexers["domain_lon"]).values, dtype=float)
    )
    available_u_lon = (
        set(np.asarray(ds["u_wall"]["u_lon"].values, dtype=float))
        if "u_wall" in ds
        else set()
    )
    available_v_lat = (
        set(np.asarray(ds["v_wall"]["v_lat"].values, dtype=float))
        if "v_wall" in ds
        else set()
    )
    available_u_lat = _available_wall_coord_values(
        ds, "u_wall", compact_coord="u_lat", canonical_coord="lat"
    )
    available_v_lon = _available_wall_coord_values(
        ds, "v_wall", compact_coord="v_lon", canonical_coord="lon"
    )

    if not required_u_lon.issubset(available_u_lon):
        missing = sorted(required_u_lon - available_u_lon)
        raise OfflineCoverageError(
            f"Staged ARCO cache missing u_wall lon stencils: {missing}"
        )
    if not required_v_lat.issubset(available_v_lat):
        missing = sorted(required_v_lat - available_v_lat)
        raise OfflineCoverageError(
            f"Staged ARCO cache missing v_wall lat stencils: {missing}"
        )
    if not required_u_lat.issubset(available_u_lat):
        missing = sorted(required_u_lat - available_u_lat)
        raise OfflineCoverageError(
            f"Staged ARCO cache missing u_wall domain lat coverage: {missing}"
        )
    if not required_v_lon.issubset(available_v_lon):
        missing = sorted(required_v_lon - available_v_lon)
        raise OfflineCoverageError(
            f"Staged ARCO cache missing v_wall domain lon coverage: {missing}"
        )


def _available_wall_coord_values(
    ds: xr.Dataset,
    variable: str,
    *,
    compact_coord: str,
    canonical_coord: str,
) -> set[float]:
    if variable not in ds:
        return set()
    da = ds[variable]
    if compact_coord in da.coords:
        values = da[compact_coord].values
    elif canonical_coord in da.coords:
        values = da[canonical_coord].values
    else:
        return set()
    return set(np.asarray(values, dtype=float))


def _normalize_zarr_chunks(
    tile: xr.Dataset, source_cfg: specs.DataSourceConfig
) -> xr.Dataset:
    chunk_spec: dict[str, int] = {}
    for dim, size in tile.sizes.items():
        if dim == "time":
            chunk_spec[dim] = max(1, min(int(size), int(source_cfg.chunks_time)))
        elif dim == "level":
            chunk_spec[dim] = int(size)
        elif dim in {"lat", "lon", "u_lat", "v_lat", "u_lon", "v_lon"}:
            base = config.n_lat if dim in {"lat", "u_lat", "v_lat"} else config.n_lon
            chunk_spec[dim] = max(1, min(int(size), int(base)))
        else:
            chunk_spec[dim] = int(size)
    rechunked = tile.chunk(chunk_spec)
    return _clear_inherited_zarr_chunk_encoding(rechunked)


def _clear_inherited_zarr_chunk_encoding(tile: xr.Dataset) -> xr.Dataset:
    tile = tile.copy()
    for variable in tile.variables.values():
        variable.encoding.clear()
    return tile


def _require_time_bounds(ds: xr.Dataset, source_cfg: specs.DataSourceConfig) -> None:
    if source_cfg.time_start is None and source_cfg.time_end is None:
        return

    time_values = ds["time"].values
    if time_values.size == 0:
        raise OfflineCoverageError(
            "Staged ARCO cache does not contain requested times."
        )

    if source_cfg.time_start is not None:
        start = np.datetime64(source_cfg.time_start)
        if np.asarray(time_values).min() > start:
            raise OfflineCoverageError(
                f"Staged ARCO cache starts after requested time_start={source_cfg.time_start}."
            )
    if source_cfg.time_end is not None:
        end = np.datetime64(source_cfg.time_end)
        if np.asarray(time_values).max() < end:
            raise OfflineCoverageError(
                f"Staged ARCO cache ends before requested time_end={source_cfg.time_end}."
            )


def _require_time_coverage(ds: xr.Dataset, source_cfg: specs.DataSourceConfig) -> None:
    _require_time_bounds(ds, source_cfg)

    if source_cfg.time_start is None or source_cfg.time_end is None:
        return

    start = np.datetime64(source_cfg.time_start, "ns")
    end = np.datetime64(source_cfg.time_end, "ns")
    hour = np.timedelta64(1, "h")
    if end < start:
        raise OfflineCoverageError(
            f"Requested time_end={source_cfg.time_end} is before time_start={source_cfg.time_start}."
        )
    if (end - start) % hour != np.timedelta64(0, "ns"):
        raise OfflineCoverageError(
            "Staged ARCO cache coverage checks require hourly-aligned requested time bounds."
        )

    available = np.unique(np.asarray(ds["time"].values).astype("datetime64[ns]"))
    expected = np.arange(start, end + hour, hour, dtype="datetime64[ns]")
    missing = np.setdiff1d(expected, available, assume_unique=True)
    if missing.size:
        preview = ", ".join(str(value) for value in missing[:5])
        if missing.size > 5:
            preview = f"{preview}, ..."
        raise OfflineCoverageError(
            f"Staged ARCO cache is missing {missing.size} requested hourly time(s): {preview}"
        )


def _cache_source_cfg_for_lookup(
    source_cfg: specs.DataSourceConfig,
) -> specs.DataSourceConfig:
    if source_cfg.kind == "staged_arco_cache":
        return specs.DataSourceConfig(
            kind="arco_era5",
            arco_path=source_cfg.arco_path or config.DEFAULT_ARCO_PATH,
            arco_storage_token=source_cfg.arco_storage_token,
            chunks_time=source_cfg.chunks_time,
            time_start=source_cfg.time_start,
            time_end=source_cfg.time_end,
        )
    return source_cfg


def _record_capabilities_match(record, requirements, request):
    if requirements.winds == "full" and (
        record.staging is None or record.staging.cube_mode != "full-cube"
    ):
        return False
    if requirements.surface_fields and record.staging is None:
        return False
    if requirements.pressure_view == "support":
        available = contracts.NATIVE_PRESSURE_LEVELS_PA
        available = available[
            (available >= record.level_min) & (available <= record.level_max)
        ]
        try:
            selection.vertical_coverage_indices(
                xr.Dataset(coords={"level": available}), request, halo_levels=1
            )
        except ValueError:
            return False
    return True


def _candidate_tile_records(
    root: Path,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    include_benchmark_variables: bool,
    requirements: specs.InputRequirements = specs.DEFAULT_INPUT_REQUIREMENTS,
) -> list[_TileRecord]:
    with _connect_readonly(root) as conn:
        profile = catalog.read_staging_spec(conn)
        rows = conn.execute("SELECT * FROM tiles ORDER BY created_at ASC").fetchall()
    records = [_tile_record_from_row(root, row) for row in rows]
    if any(record.staging != profile for record in records):
        raise ValueError("Catalog mixes incompatible staging identities.")
    return [
        record
        for record in records
        if record.path.exists()
        and _record_source_matches(record, source_cfg)
        and _record_benchmark_matches(record, include_benchmark_variables)
        and _record_benchmark_contract_matches(record, include_benchmark_variables)
        and _record_horizontal_covers(record, request)
        and _record_vertical_covers(record, request)
        and _record_time_overlaps(record, source_cfg)
        and _record_capabilities_match(record, requirements, request)
    ]


def _record_benchmark_contract_matches(
    record: _TileRecord, include_benchmark_variables: bool
) -> bool:
    if not include_benchmark_variables and record.staging is None:
        return True
    source = specs.DataSourceConfig(**record.source)
    request = specs.DomainRequest(**record.request)
    return record.tile_id == tile_id_for_request(
        source,
        request,
        include_benchmark_variables=record.include_benchmark,
        staging_spec=record.staging,
    )


def _tile_record_from_row(root: Path, row) -> _TileRecord:
    if len(row) not in (len(catalog.LEGACY_COLUMNS), len(catalog.TILE_COLUMNS)):
        raise ValueError("Unsupported tile catalog row.")
    path = Path(row[1])
    if (
        path.is_absolute()
        or ".." in path.parts
        or not (root / path).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Tile path escapes its cache root.")
    staging = None
    digest = None
    if len(row) == len(catalog.TILE_COLUMNS):
        staging = contracts.spec_from_identity(row[16])
        digest = str(row[17])
        if row[14] != CACHE_SCHEMA or row[15] != staging.cube_mode or len(digest) != 64:
            raise ValueError("Invalid v3 catalog metadata.")
    return _TileRecord(
        tile_id=str(row[0]),
        path=root / path,
        time_start=row[2],
        time_end=row[3],
        lat_min=float(row[4]),
        lat_max=float(row[5]),
        lon_min=float(row[6]),
        lon_max=float(row[7]),
        level_min=float(row[8]),
        level_max=float(row[9]),
        include_benchmark=bool(row[10]),
        request=json.loads(row[11]),
        source=json.loads(row[12]),
        created_at=str(row[13]),
        staging=staging,
        payload_sha256=digest,
    )


def _select_tile_records_for_request(
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    candidates: list[_TileRecord],
    include_benchmark_variables: bool,
) -> list[_TileRecord]:
    exact_id = tile_id_for_request(
        source_cfg,
        request,
        include_benchmark_variables=include_benchmark_variables,
        staging_spec=candidates[0].staging if candidates else specs.StagingSpec(),
    )
    exact = [record for record in candidates if record.tile_id == exact_id]
    if exact:
        return [_sort_tile_records(exact, request, include_benchmark_variables)[0]]

    full_cover = [
        record for record in candidates if _record_time_covers(record, source_cfg)
    ]
    if full_cover:
        return [_sort_tile_records(full_cover, request, include_benchmark_variables)[0]]

    return _select_time_mosaic_records(
        candidates,
        source_cfg,
        request,
        include_benchmark_variables,
    )


def _sort_tile_records(
    records: list[_TileRecord],
    request: specs.DomainRequest,
    include_benchmark_variables: bool,
) -> list[_TileRecord]:
    return sorted(
        records,
        key=lambda record: (
            _benchmark_sort_penalty(record, include_benchmark_variables),
            0 if _record_vertical_request_matches(record, request) else 1,
            _record_vertical_span(record),
            _record_horizontal_area(record),
            _record_time_span(record),
            -_created_at_timestamp(record.created_at),
            record.tile_id,
        ),
    )


def _select_time_mosaic_records(
    candidates: list[_TileRecord],
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    include_benchmark_variables: bool,
) -> list[_TileRecord]:
    benchmark_classes = [False, True] if not include_benchmark_variables else [True]
    for include_benchmark in benchmark_classes:
        selected: list[_TileRecord] = []
        covered_end: np.datetime64 | None = None
        class_candidates = [
            record
            for record in candidates
            if record.include_benchmark == include_benchmark
        ]
        time_sorted = sorted(
            class_candidates,
            key=lambda record: (
                _datetime_sort_value(
                    _to_datetime64(record.time_start), none_first=True
                ),
                _datetime_sort_value(_to_datetime64(record.time_end), none_first=False),
                _record_vertical_span(record),
                _record_horizontal_area(record),
                record.tile_id,
            ),
        )
        for record in time_sorted:
            record_end = _to_datetime64(record.time_end)
            if (
                covered_end is not None
                and record_end is not None
                and record_end <= covered_end
            ):
                continue
            selected.append(record)
            if record_end is not None:
                covered_end = (
                    record_end if covered_end is None else max(covered_end, record_end)
                )

        if selected and _records_time_bound_request(selected, source_cfg):
            return selected
    return []


def _record_source_matches(
    record: _TileRecord, source_cfg: specs.DataSourceConfig
) -> bool:
    return (
        record.source.get("kind") == source_cfg.kind
        and record.source.get("arco_path") == source_cfg.arco_path
    )


def _record_benchmark_matches(
    record: _TileRecord, include_benchmark_variables: bool
) -> bool:
    if include_benchmark_variables:
        return record.include_benchmark
    return True


def _record_horizontal_covers(
    record: _TileRecord, request: specs.DomainRequest
) -> bool:
    lat_min, lat_max, lon_min, lon_max = map(float, request.bbox)
    return (
        record.lat_min <= lat_min
        and record.lat_max >= lat_max
        and record.lon_min <= lon_min
        and record.lon_max >= lon_max
    )


def _record_vertical_covers(record: _TileRecord, request: specs.DomainRequest) -> bool:
    p_top = float(request.zg_top_pressure)
    if request.zg_bottom == "pressure_level":
        if request.zg_bottom_pressure is None:
            return False
        return record.level_min <= p_top and record.level_max >= float(
            request.zg_bottom_pressure
        )
    if record.staging is not None:
        return record.level_min <= p_top and record.level_max >= 100000.0
    return (
        record.request.get("zg_bottom") == "surface_pressure"
        and record.level_min <= p_top
    )


def _record_vertical_request_matches(
    record: _TileRecord, request: specs.DomainRequest
) -> bool:
    return (
        float(record.request.get("zg_top_pressure")) == float(request.zg_top_pressure)
        and record.request.get("zg_bottom") == request.zg_bottom
        and _optional_float_equal(
            record.request.get("zg_bottom_pressure"),
            request.zg_bottom_pressure,
        )
    )


def _record_time_overlaps(
    record: _TileRecord, source_cfg: specs.DataSourceConfig
) -> bool:
    request_start = _to_datetime64(source_cfg.time_start)
    request_end = _to_datetime64(source_cfg.time_end)
    record_start = _to_datetime64(record.time_start)
    record_end = _to_datetime64(record.time_end)
    return (
        record_end is None or request_start is None or record_end >= request_start
    ) and (record_start is None or request_end is None or record_start <= request_end)


def _record_time_covers(
    record: _TileRecord, source_cfg: specs.DataSourceConfig
) -> bool:
    request_start = _to_datetime64(source_cfg.time_start)
    request_end = _to_datetime64(source_cfg.time_end)
    record_start = _to_datetime64(record.time_start)
    record_end = _to_datetime64(record.time_end)
    return (
        request_start is None or record_start is None or record_start <= request_start
    ) and (request_end is None or record_end is None or record_end >= request_end)


def _records_time_bound_request(
    records: list[_TileRecord], source_cfg: specs.DataSourceConfig
) -> bool:
    if not records:
        return False
    request_start = _to_datetime64(source_cfg.time_start)
    request_end = _to_datetime64(source_cfg.time_end)
    starts = [_to_datetime64(record.time_start) for record in records]
    ends = [_to_datetime64(record.time_end) for record in records]
    finite_starts = [value for value in starts if value is not None]
    finite_ends = [value for value in ends if value is not None]
    return (
        request_start is None
        or not finite_starts
        or min(finite_starts) <= request_start
    ) and (request_end is None or not finite_ends or max(finite_ends) >= request_end)


def _record_vertical_span(record: _TileRecord) -> float:
    return abs(record.level_max - record.level_min)


def _record_horizontal_area(record: _TileRecord) -> float:
    return abs(record.lat_max - record.lat_min) * abs(record.lon_max - record.lon_min)


def _record_time_span(record: _TileRecord) -> int:
    start = _to_datetime64(record.time_start)
    end = _to_datetime64(record.time_end)
    if start is None or end is None:
        return 0
    return int((end - start) / np.timedelta64(1, "ns"))


def _benchmark_sort_penalty(
    record: _TileRecord, include_benchmark_variables: bool
) -> int:
    if include_benchmark_variables:
        return 0
    return 1 if record.include_benchmark else 0


def _created_at_timestamp(value: str) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return 0.0


def _optional_float_equal(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return float(left) == float(right)


def _to_datetime64(value: str | None) -> np.datetime64 | None:
    if value is None:
        return None
    return np.datetime64(value)


def _datetime_sort_value(value: np.datetime64 | None, *, none_first: bool) -> int:
    if value is None:
        return -1 if none_first else 2**63 - 1
    return int(value.astype("datetime64[ns]").astype(np.int64))


def _combine_time_tiles(tiles: list[xr.Dataset]) -> xr.Dataset | None:
    if not tiles:
        return None
    combined = tiles[0]
    for tile in tiles[1:]:
        _validate_non_time_coords_match(combined, tile)
        _validate_time_overlap_compatible(combined, tile)
        tile = _drop_existing_times(tile, combined["time"].values)
        if tile.sizes.get("time", 0) == 0:
            continue
        combined = xr.concat([combined, tile], dim="time").sortby("time")
    return combined


def _drop_existing_times(tile: xr.Dataset, existing_times: np.ndarray) -> xr.Dataset:
    keep = ~np.isin(tile["time"].values, existing_times)
    return tile.isel(time=keep)


def _validate_non_time_coords_match(left: xr.Dataset, right: xr.Dataset) -> None:
    if contracts.read_tile_contract(left) != contracts.read_tile_contract(right) or set(
        left.data_vars
    ) != set(right.data_vars):
        raise OfflineCoverageError(
            "Cannot mosaic different schemas, storage modes or field inventories."
        )
    for coord in left.coords:
        if coord == "time":
            continue
        if coord not in right.coords:
            raise OfflineCoverageError(
                f"Staged ARCO cache tile is missing coordinate {coord!r}."
            )
        if left[coord].dims != right[coord].dims or not np.array_equal(
            left[coord].values, right[coord].values
        ):
            raise OfflineCoverageError(
                "Staged ARCO cache cannot mosaic tiles with different horizontal or vertical coordinates."
            )


def _validate_time_overlap_compatible(left: xr.Dataset, right: xr.Dataset) -> None:
    common_times = np.intersect1d(left["time"].values, right["time"].values)
    if common_times.size == 0:
        return
    left_overlap = left.sel(time=common_times)
    right_overlap = right.sel(time=common_times)
    for name in sorted(set(left_overlap.data_vars) & set(right_overlap.data_vars)):
        left_var = left_overlap[name]
        right_var = right_overlap[name]
        if left_var.dims != right_var.dims:
            raise OfflineCoverageError(
                f"Staged ARCO cache variable {name!r} has incompatible dimensions."
            )
        if not np.issubdtype(left_var.dtype, np.number) or not np.issubdtype(
            right_var.dtype, np.number
        ):
            continue
        if not np.allclose(
            left_var.values,
            right_var.values,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        ):
            raise OfflineCoverageError(
                f"Staged ARCO cache conflict while combining overlapping tile values for {name!r}."
            )


def _register_tile(
    root: Path,
    tile_id: str,
    rel_path: Path,
    metadata: _TileWriteMetadata,
    source_cfg: specs.DataSourceConfig,
    request: specs.DomainRequest,
    include_benchmark_variables: bool,
) -> None:
    profile = contracts.spec_from_identity(metadata.staging_json)
    values = (
        tile_id,
        str(rel_path),
        metadata.time_start,
        metadata.time_end,
        metadata.lat_min,
        metadata.lat_max,
        metadata.lon_min,
        metadata.lon_max,
        metadata.level_min,
        metadata.level_max,
        int(include_benchmark_variables),
        json.dumps(asdict(request), sort_keys=True),
        json.dumps(asdict(source_cfg), sort_keys=True),
        datetime.now(timezone.utc).isoformat(),
        CACHE_SCHEMA,
        profile.cube_mode,
        metadata.staging_json,
        metadata.payload_sha256,
    )
    with _connect(root) as conn:
        if catalog.read_staging_spec(conn) != profile:
            raise ValueError("Tile does not match the catalog's acquisition identity.")
        columns = ", ".join(catalog.TILE_COLUMNS)
        placeholders = ", ".join("?" for _ in values)
        conn.execute(f"INSERT INTO tiles ({columns}) VALUES ({placeholders})", values)


def _tile_write_metadata(tile: xr.Dataset) -> _TileWriteMetadata:
    return _TileWriteMetadata(
        sizes=tuple(sorted((str(dim), int(size)) for dim, size in tile.sizes.items())),
        variables=tuple(sorted(str(name) for name in tile.data_vars)),
        time_start=_coord_min_as_str(tile, "time"),
        time_end=_coord_max_as_str(tile, "time"),
        lat_min=float(tile["lat"].min().values),
        lat_max=float(tile["lat"].max().values),
        lon_min=float(tile["lon"].min().values),
        lon_max=float(tile["lon"].max().values),
        level_min=float(tile["level"].min().values),
        level_max=float(tile["level"].max().values),
        staging_json=str(tile.attrs.get("ehb_staging_spec", "")),
    )


def _coord_min_as_str(ds: xr.Dataset, coord: str) -> str | None:
    if coord not in ds.coords or ds[coord].size == 0:
        return None
    return str(ds[coord].min().values)


def _coord_max_as_str(ds: xr.Dataset, coord: str) -> str | None:
    if coord not in ds.coords or ds[coord].size == 0:
        return None
    return str(ds[coord].max().values)


def _connect_readonly(root: Path):
    return catalog.connect_readonly(root)


def _read_catalog_version(root: Path) -> int:
    with _connect_readonly(root) as conn:
        return catalog.read_version(conn)


@contextmanager
def _connect(root: Path):
    conn = sqlite3.connect(root / DB_NAME, timeout=30)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _new_tmp_tile_path(root: Path, tile_id: str) -> Path:
    tmp_dir = tempfile.mkdtemp(
        prefix=f".{tile_id}.",
        suffix=".tmp.zarr",
        dir=root / TILES_DIR,
    )
    return Path(tmp_dir)


def _validated_tmp_tile_path(root: Path, tmp_path: str | Path, tile_id: str) -> Path:
    path = Path(tmp_path)
    expected_parent = (root / TILES_DIR).resolve()
    if path.parent.resolve() != expected_parent:
        raise ValueError(
            f"Temporary staged tile must be inside {expected_parent}: {path}"
        )
    if not path.name.startswith(f".{tile_id}.") or not path.name.endswith(".tmp.zarr"):
        raise ValueError(
            f"Unexpected temporary staged tile name for {tile_id}: {path.name}"
        )
    return path


class _cache_write_lock:
    def __init__(
        self, root: Path, *, timeout_seconds: float = 300.0, poll_seconds: float = 1.0
    ):
        self.lock_dir = root / LOCK_DIR
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds

    def __enter__(self):
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                self.lock_dir.mkdir()
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for staged cache write lock: {self.lock_dir}"
                    )
                time.sleep(self.poll_seconds)

    def __exit__(self, exc_type, exc, tb):
        try:
            self.lock_dir.rmdir()
        except OSError as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Cache lock cleanup also failed: {cleanup_error}")
        return False
