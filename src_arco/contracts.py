"""Versioned raw-data contracts shared by acquisition, catalogs and readers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict

import numpy as np
import xarray as xr

from src.specs import InputRequirements, StagingSpec

from . import variables

LEGACY_CACHE_SCHEMA = "staged_arco_cache_v2"
CACHE_SCHEMA = "staged_arco_cache_v3"
NATIVE_PRESSURE_LEVELS_PA = (
    np.array(
        [
            1000,
            975,
            950,
            925,
            900,
            875,
            850,
            825,
            800,
            775,
            750,
            700,
            650,
            600,
            550,
            500,
            450,
            400,
            350,
            300,
            250,
            225,
            200,
            175,
            150,
            125,
            100,
            70,
            50,
            30,
            20,
            10,
            7,
            5,
            3,
            2,
            1,
        ],
        dtype=np.float64,
    )
    * 100.0
)
NATIVE_PRESSURE_LEVELS_PA.flags.writeable = False


def normalize_staging_spec(value: StagingSpec | Mapping | None = None) -> StagingSpec:
    if value is None:
        return StagingSpec()
    if isinstance(value, StagingSpec):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("Staging settings must be a mapping.")
    if set(value) != {"cube_mode", "pressure_coverage"}:
        raise ValueError(
            "Staging settings require exactly cube_mode and pressure_coverage."
        )
    return StagingSpec(**value)


def staging_identity(value: StagingSpec) -> dict:
    spec = normalize_staging_spec(value)
    return {
        **asdict(spec),
        "surface_fields": list(variables.SURFACE_VAR_NAMES),
        "vertical_halo_levels": 1 if spec.pressure_coverage == "integration" else 0,
        "source_pressure_limits_pa": [100.0, 100000.0],
    }


def staging_json(value: StagingSpec) -> str:
    return json.dumps(staging_identity(value), sort_keys=True, separators=(",", ":"))


def spec_from_identity(value: str | Mapping) -> StagingSpec:
    try:
        identity = json.loads(value) if isinstance(value, str) else dict(value)
        spec = StagingSpec(
            cube_mode=identity["cube_mode"],
            pressure_coverage=identity["pressure_coverage"],
        )
        if identity != staging_identity(spec):
            raise ValueError(
                "Staging inventory or pressure policy does not match its contract."
            )
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid serialized staging contract.") from exc
    return spec


def read_tile_contract(tile: xr.Dataset) -> StagingSpec | None:
    schema = tile.attrs.get("ehb_cache_schema")
    if schema == LEGACY_CACHE_SCHEMA:
        if tile.attrs.get("ehb_velocity_storage") != "wall_only":
            raise ValueError("Legacy v2 tiles must declare wall_only winds.")
        return None
    if schema != CACHE_SCHEMA:
        raise ValueError(f"Unsupported staged cache schema: {schema!r}")
    spec = spec_from_identity(tile.attrs.get("ehb_staging_spec", ""))
    expected_storage = "wall_only" if spec.cube_mode == "flux-cube" else "full_volume"
    if (
        tile.attrs.get("ehb_cube_mode") != spec.cube_mode
        or tile.attrs.get("ehb_velocity_storage") != expected_storage
    ):
        raise ValueError("Contradictory staged wind-storage declarations.")
    return spec


def require_hourly_time(ds: xr.Dataset) -> None:
    if "time" not in ds.coords or ds.time.dims != ("time",) or not ds.time.size:
        raise ValueError("Input must have a nonempty one-dimensional time coordinate.")
    if not np.issubdtype(ds.time.dtype, np.datetime64):
        raise ValueError("ERA5 input requires decoded datetime64 samples.")
    times = np.asarray(ds.time.values, dtype="datetime64[ns]")
    hour_ns = 3_600_000_000_000
    if (
        np.isnat(times).any()
        or np.any(times.astype(np.int64) % hour_ns)
        or np.any(np.diff(times).astype("timedelta64[ns]").astype(np.int64) != hour_ns)
    ):
        raise ValueError(
            "Input samples must be unique, ordered and exactly hourly on UTC hours."
        )


def require_capabilities(tile: xr.Dataset, requirements: InputRequirements) -> None:
    spec = read_tile_contract(tile)
    if requirements.winds == "full" and (spec is None or spec.cube_mode != "full-cube"):
        raise ValueError(
            "Full interior winds are required; this cache contains only wall winds."
        )
    if requirements.surface_fields:
        if spec is None:
            raise ValueError(
                "Legacy v2 caches do not provide surface fields T2m, u10 and v10."
            )
        missing = set(variables.SURFACE_VAR_NAMES) - set(tile.data_vars)
        if missing:
            raise ValueError(f"Missing required surface fields: {sorted(missing)}")


def validate_tile_contract(
    tile: xr.Dataset, *, expected: StagingSpec | None = None
) -> StagingSpec | None:
    """Validate stored layout, not the atmospheric validity of raw donor values."""
    spec = read_tile_contract(tile)
    if expected is not None and spec != expected:
        raise ValueError("Tile contract does not match the requested staging settings.")
    require_hourly_time(tile)
    for coord in ("level", "lat", "lon"):
        if (
            coord not in tile.coords
            or tile[coord].dims != (coord,)
            or not tile[coord].size
        ):
            raise ValueError(f"Missing or invalid coordinate {coord!r}.")
        values = np.asarray(tile[coord].values, dtype=float)
        difference = np.diff(values)
        if not np.isfinite(values).all() or not np.all(
            difference < 0 if coord == "level" else difference > 0
        ):
            raise ValueError(f"Invalid ordered coordinate {coord!r}.")
    mode = "flux-cube" if spec is None else spec.cube_mode
    names = variables.stored_variable_names(mode)
    if spec is None:
        names = tuple(name for name in names if name not in variables.SURFACE_VAR_NAMES)
    for name in names:
        if name not in tile:
            raise ValueError(f"Staged tile is missing required field {name!r}.")
        if name == "u_wall":
            allowed = {
                ("time", "level", "u_lat", "u_lon"),
                ("time", "level", "lat", "u_lon"),
            }
        elif name == "v_wall":
            allowed = {
                ("time", "level", "v_lat", "v_lon"),
                ("time", "level", "v_lat", "lon"),
            }
        elif name in ("sp", *variables.SURFACE_VAR_NAMES):
            allowed = {("time", "lat", "lon")}
        else:
            allowed = {("time", "level", "lat", "lon")}
        if tile[name].dims not in allowed or not np.issubdtype(
            tile[name].dtype, np.number
        ):
            raise ValueError(f"Invalid dimensions or dtype for staged field {name!r}.")
    if spec is not None:
        forbidden = {"u", "v"} if mode == "flux-cube" else {"u_wall", "v_wall"}
        if forbidden.intersection(tile.data_vars):
            raise ValueError("Tile mixes full and sparse wind storage.")
        try:
            coverage = json.loads(tile.attrs["ehb_vertical_coverage"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Missing or invalid vertical-coverage provenance."
            ) from exc
        if not np.array_equal(coverage.get("acquired_levels_pa"), tile.level.values):
            raise ValueError(
                "Stored pressure levels disagree with coverage provenance."
            )
        if spec.pressure_coverage == "native-all" and not np.array_equal(
            tile.level.values, NATIVE_PRESSURE_LEVELS_PA
        ):
            raise ValueError("native-all requires all 37 native ERA5 pressure levels.")
        for name in ("p_start", "p_end", "p_mid"):
            if name not in tile.coords or tile[name].dims != ("level",):
                raise ValueError(f"Missing original pressure bounds: {name}")
        native = NATIVE_PRESSURE_LEVELS_PA
        edges = np.r_[
            native[0] + (native[0] - native[1]) / 2,
            (native[:-1] + native[1:]) / 2,
            native[-1] - (native[-2] - native[-1]) / 2,
        ]
        index = np.searchsorted(-native, -tile.level.values)
        if np.any(index >= native.size) or not np.array_equal(
            native[index], tile.level.values
        ):
            raise ValueError("Staged pressure centers must be native ERA5 levels.")
        for name, expected_values in [
            ("p_start", edges[:-1][index]),
            ("p_end", edges[1:][index]),
            ("p_mid", native[index]),
        ]:
            if not np.array_equal(tile[name].values, expected_values):
                raise ValueError(
                    f"{name} differs from the original native pressure bounds."
                )
        if tile.level.attrs.get("units") != "Pa":
            raise ValueError("Staged pressure coordinates must be in Pa.")
        for name in ("T", "T2m"):
            if tile[name].attrs.get("units") != "K":
                raise ValueError(f"{name} must declare Kelvin units.")
    return spec


def validate_finite_coverage(tile: xr.Dataset, *, surface_fields: bool = False) -> None:
    """Reject missing atmospheric samples without modifying raw underground values.

    This is an input completeness check, not an endorsement of any below-surface
    donor or surface reconstruction. Those numerical choices remain deferred.
    """
    if not bool((np.isfinite(tile.sp) & (tile.sp > 0)).all().compute()):
        raise ValueError("Surface pressure must be finite and positive.")
    for name in ("T", "w", "u", "v", "u_wall", "v_wall"):
        if name not in tile:
            continue
        field = tile[name]
        pressure = tile.sp
        if name == "u_wall":
            latitude = "u_lat" if "u_lat" in field.dims else "lat"
            pressure = pressure.sel(lat=field[latitude].values, lon=field.u_lon.values)
            pressure = pressure.rename({"lat": latitude, "lon": "u_lon"})
        elif name == "v_wall":
            longitude = "v_lon" if "v_lon" in field.dims else "lon"
            pressure = pressure.sel(lat=field.v_lat.values, lon=field[longitude].values)
            pressure = pressure.rename({"lat": "v_lat", "lon": longitude})
        atmospheric = tile.level <= pressure
        if not bool((np.isfinite(field) | ~atmospheric).all().compute()):
            raise ValueError(f"Missing finite atmospheric coverage for {name}.")
    if surface_fields:
        for name in variables.SURFACE_VAR_NAMES:
            if name not in tile or not bool(np.isfinite(tile[name]).all().compute()):
                raise ValueError(f"Missing finite surface coverage for {name}.")
