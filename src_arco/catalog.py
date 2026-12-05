"""SQLite schema versions shared by cache readers and shard consolidation."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from src.specs import StagingSpec

from . import contracts

DB_NAME = "cache.sqlite"
LEGACY_COLUMNS = (
    "tile_id",
    "path",
    "time_start",
    "time_end",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
    "level_min",
    "level_max",
    "include_benchmark",
    "request_json",
    "source_json",
    "created_at",
)
TILE_COLUMNS = (
    *LEGACY_COLUMNS,
    "cache_schema",
    "cube_mode",
    "staging_json",
    "payload_sha256",
)
BASE_TABLE_SQL = """
CREATE TABLE tiles (
    tile_id TEXT PRIMARY KEY, path TEXT NOT NULL,
    time_start TEXT, time_end TEXT, lat_min REAL, lat_max REAL,
    lon_min REAL, lon_max REAL, level_min REAL, level_max REAL,
    include_benchmark INTEGER NOT NULL, request_json TEXT NOT NULL,
    source_json TEXT NOT NULL, created_at TEXT NOT NULL
    {extra}
)
"""


@contextmanager
def connect_readonly(root: str | Path):
    path = Path(root) / DB_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Staged catalog does not exist: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def read_version(conn: sqlite3.Connection) -> int:
    columns = tuple(row[1] for row in conn.execute("PRAGMA table_info(tiles)"))
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0 and columns == LEGACY_COLUMNS:
        return 2
    if version == 3 and columns == TILE_COLUMNS:
        return 3
    raise ValueError(f"Unsupported staged catalog schema/version: {version}, {columns}")


def read_staging_spec(conn: sqlite3.Connection) -> StagingSpec | None:
    if read_version(conn) == 2:
        return None
    row = conn.execute(
        "SELECT value FROM cache_metadata WHERE key = 'staging'"
    ).fetchone()
    if row is None:
        raise ValueError("Catalog is missing its staging identity.")
    return contracts.spec_from_identity(row[0])


def create_schema(conn: sqlite3.Connection, staging_spec: StagingSpec | None) -> None:
    extra = (
        ", cache_schema TEXT NOT NULL, cube_mode TEXT NOT NULL, "
        "staging_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL"
        if staging_spec is not None
        else ""
    )
    conn.execute(BASE_TABLE_SQL.format(extra=extra))
    if staging_spec is not None:
        conn.execute(
            "CREATE TABLE cache_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO cache_metadata VALUES ('staging', ?)",
            (contracts.staging_json(staging_spec),),
        )
        conn.execute("PRAGMA user_version = 3")


def initialize(root: str | Path, staging_spec: StagingSpec) -> Path:
    root = Path(root)
    database = root / DB_NAME
    if not database.exists():
        root.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".catalog.", suffix=".tmp", dir=root)
        os.close(descriptor)
        temporary = Path(name)
        try:
            with closing(sqlite3.connect(temporary)) as conn, conn:
                create_schema(conn, staging_spec)
            try:
                os.link(temporary, database)
            except FileExistsError:
                pass  # Another writer won; validate its identity below.
        finally:
            temporary.unlink(missing_ok=True)
    with connect_readonly(root) as conn:
        existing = read_staging_spec(conn)
    if existing is None:
        raise ValueError("Legacy catalogs are read-only; use a new v3 cache root.")
    if existing != staging_spec:
        raise ValueError("Cache root is bound to a different staging identity.")
    (root / "tiles").mkdir(exist_ok=True)
    return root
