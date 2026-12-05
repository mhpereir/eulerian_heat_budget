"""Campaign-level provenance for staged ARCO production submissions."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src_arco.campaign import Campaign

SCHEMA_VERSION = 1
MANIFEST_NAME = "production_run.json"
LOCK_NAME = ".production_run.lock"
RESEARCH_MANIFEST_NAME = "research_run.json"
RESEARCH_CONTEXT = "flux-gradients-comparison"


def manifest_name(execution_context: str = "production") -> str:
    if execution_context == "production":
        return MANIFEST_NAME
    if execution_context == RESEARCH_CONTEXT:
        return RESEARCH_MANIFEST_NAME
    raise StagedRunManifestError("Unsupported execution context.")


def _require_research_git(provenance, commit=None):
    expected = {
        "branch": "project/flux-gradients-comparison",
        "upstream": "origin/project/flux-gradients-comparison",
        "dirty": False,
    }
    if not isinstance(provenance, dict) or any(
        provenance.get(k) != v for k, v in expected.items()
    ):
        raise StagedRunManifestError(
            "Dependency research Git provenance does not match."
        )
    actual = _require_commit(provenance.get("commit"))
    if commit is not None and actual != _require_commit(commit):
        raise StagedRunManifestError("Research execution commit does not match.")


def _require_execution_context(payload, context, commit=None):
    manifest_name(context)
    if payload.get("execution_context", "production") != context:
        raise StagedRunManifestError("Execution context does not match.")
    if context == RESEARCH_CONTEXT:
        _require_research_git(payload.get("git"), commit)
        # Import here to keep the generic manifest module usable independently.
        from scripts.flux_gradients_project import ProjectPaths, validate_project_paths

        try:
            raw = payload["research_paths"]
            paths = ProjectPaths(
                **{
                    key: tuple(Path(p).resolve() for p in value)
                    if key == "protected_roots"
                    else Path(value).resolve()
                    for key, value in raw.items()
                }
            )
            validate_project_paths(paths)
            if (
                payload["paths"]["staged_cache_root"] != str(paths.cache)
                or payload["paths"]["project_root"] != str(paths.project)
                or payload["paths"]["log_dir"] != str(paths.logs)
            ):
                raise ValueError("Research manifest path declarations disagree.")
            if not re.fullmatch("[0-9a-f]{64}", payload.get("settings_sha256", "")):
                raise ValueError("Research settings digest is missing.")
        except (TypeError, KeyError, ValueError) as exc:
            raise StagedRunManifestError(
                f"Invalid research paths or settings: {exc}"
            ) from exc
    else:
        _require_production_git(payload.get("git"), commit)


class StagedRunManifestError(RuntimeError):
    """Raised when staged production provenance is invalid or inconsistent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _require_nonempty(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StagedRunManifestError(f"{field} must be a non-empty string.")
    return value


def _require_commit(value: str) -> str:
    commit = _require_nonempty(value, "git.commit")
    if len(commit) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in commit
    ):
        raise StagedRunManifestError(
            "git.commit must be a full lowercase hexadecimal Git object ID."
        )
    return commit


def _require_absolute_path(value: str | Path, field: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        raise StagedRunManifestError(f"{field} must be an absolute path.")
    return str(path)


def build_staged_run_manifest(
    *,
    campaign: Campaign,
    run_id: str,
    git_branch: str,
    git_commit: str,
    git_upstream: str,
    git_origin_url: str,
    project_root: str | Path,
    settings_file: str | Path,
    staged_cache_root: str | Path,
    log_dir: str | Path,
    mamba_environment: str,
    source_arco_path: str,
    first_task_index: int,
    last_task_index: int,
    max_parallel: int,
    retrieval_select: str,
    retrieval_walltime: str,
    consolidation_select: str,
    consolidation_walltime: str,
    now: str | None = None,
    execution_context: str = "production",
    research_paths: Mapping[str, Any] | None = None,
    settings_sha256: str | None = None,
) -> dict[str, Any]:
    """Build one normalized immutable staged-run identity."""
    if first_task_index < 0 or last_task_index < first_task_index:
        raise StagedRunManifestError("scheduler array indices are invalid.")
    if max_parallel < 1:
        raise StagedRunManifestError("scheduler max_parallel must be positive.")
    if campaign.task_count != last_task_index - first_task_index + 1:
        raise StagedRunManifestError(
            "scheduler array size does not match the campaign year count."
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_type": "staged_arco_retrieval",
        "created_at": now or utc_now(),
        "run_id": _require_nonempty(run_id, "run_id"),
        "campaign": {
            "sha256": campaign.sha256(),
            "configuration": campaign.to_mapping(),
        },
        "source": {
            "kind": "arco_era5",
            "arco_path": _require_nonempty(source_arco_path, "source.arco_path"),
        },
        "git": {
            "branch": _require_nonempty(git_branch, "git.branch"),
            "commit": _require_commit(git_commit),
            "dirty": False,
            "upstream": _require_nonempty(git_upstream, "git.upstream"),
            "origin_url": _require_nonempty(git_origin_url, "git.origin_url"),
        },
        "paths": {
            "project_root": _require_absolute_path(project_root, "paths.project_root"),
            "settings_file": _require_absolute_path(
                settings_file, "paths.settings_file"
            ),
            "staged_cache_root": _require_absolute_path(
                staged_cache_root, "paths.staged_cache_root"
            ),
            "log_dir": _require_absolute_path(log_dir, "paths.log_dir"),
        },
        "runtime": {
            "mamba_environment": _require_nonempty(
                mamba_environment, "runtime.mamba_environment"
            ),
        },
        "scheduler": {
            "system": "openpbs",
            "array": {
                "first_task_index": first_task_index,
                "last_task_index": last_task_index,
                "task_count": campaign.task_count,
                "max_parallel": max_parallel,
            },
            "retrieval_resources": {
                "select": _require_nonempty(
                    retrieval_select, "scheduler.retrieval_resources.select"
                ),
                "walltime": _require_nonempty(
                    retrieval_walltime, "scheduler.retrieval_resources.walltime"
                ),
            },
            "consolidation_resources": {
                "select": _require_nonempty(
                    consolidation_select,
                    "scheduler.consolidation_resources.select",
                ),
                "walltime": _require_nonempty(
                    consolidation_walltime,
                    "scheduler.consolidation_resources.walltime",
                ),
            },
        },
        "submissions": [],
    }

    if execution_context != "production":
        manifest_name(execution_context)
        if campaign.staging_spec is None or research_paths is None:
            raise StagedRunManifestError(
                "Research execution requires new staging and resolved project paths."
            )
        if not isinstance(settings_sha256, str) or not re.fullmatch(
            "[0-9a-f]{64}", settings_sha256
        ):
            raise StagedRunManifestError(
                "Research execution requires a settings SHA-256."
            )
        payload.update(
            execution_context=execution_context,
            research_paths=dict(research_paths),
            settings_sha256=settings_sha256,
        )
    _require_execution_context(payload, execution_context)
    return payload


def _load_manifest(
    path: Path, *, execution_context: str = "production"
) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StagedRunManifestError(
            f"Staged run manifest does not exist: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise StagedRunManifestError(
            f"Staged run manifest is not valid JSON: {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise StagedRunManifestError("Staged run manifest must be a JSON object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise StagedRunManifestError(
            f"Staged run manifest schema_version must be {SCHEMA_VERSION}."
        )
    if payload.get("run_type") != "staged_arco_retrieval":
        raise StagedRunManifestError(
            "Staged run manifest run_type must be staged_arco_retrieval."
        )
    submissions = payload.get("submissions")
    if not isinstance(submissions, list):
        raise StagedRunManifestError("Staged run manifest submissions must be a list.")
    if not all(isinstance(entry, dict) for entry in submissions):
        raise StagedRunManifestError("Staged run manifest submissions must be objects.")
    if payload.get(
        "execution_context", "production"
    ) != execution_context or path.name != manifest_name(execution_context):
        raise StagedRunManifestError(
            "Manifest filename or execution context does not match."
        )
    _require_execution_context(payload, execution_context)
    if (
        path.resolve()
        != (
            Path(payload["paths"]["staged_cache_root"])
            / manifest_name(execution_context)
        ).resolve()
    ):
        raise StagedRunManifestError(
            "Manifest path does not belong to its declared cache."
        )
    return payload


def _identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in {"created_at", "submissions"}
    }


def _require_production_git(provenance: Any, commit: str | None = None) -> None:
    expected = {
        "branch": "production_development_staged",
        "upstream": "origin/production_development_staged",
        "dirty": False,
    }
    if commit is not None:
        expected["commit"] = _require_commit(commit)
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != value for key, value in expected.items()
    ):
        raise StagedRunManifestError(
            "Dependency production Git provenance does not match."
        )
    _require_commit(provenance.get("commit"))


def verify_consolidation_dependency(
    manifest_path: str | Path,
    *,
    campaign: Campaign,
    staged_cache_root: str | Path,
    git_commit: str,
    consolidation_job_id: str,
    execution_context: str = "production",
) -> str:
    """Fail closed unless a pending calculation names its own consolidation."""
    if not re.fullmatch(r"[0-9]+\.[A-Za-z0-9][A-Za-z0-9_.-]*", consolidation_job_id):
        raise StagedRunManifestError(
            "Consolidation dependency must be a fully qualified serial PBS job ID."
        )
    path = Path(manifest_path)
    cache_root = Path(_require_absolute_path(staged_cache_root, "staged_cache_root"))
    if path.resolve() != (cache_root / manifest_name(execution_context)).resolve():
        raise StagedRunManifestError(
            "Dependency manifest must belong to the staged cache."
        )
    payload = _load_manifest(path, execution_context=execution_context)
    if payload.get("campaign") != {
        "sha256": campaign.sha256(),
        "configuration": campaign.to_mapping(),
    }:
        raise StagedRunManifestError(
            "Dependency campaign configuration does not match."
        )
    _require_execution_context(payload, execution_context)
    paths = payload.get("paths")
    if not isinstance(paths, dict) or paths.get("staged_cache_root") != str(cache_root):
        raise StagedRunManifestError("Dependency staged cache root does not match.")
    matches = [
        entry
        for entry in payload["submissions"]
        if isinstance(entry, dict)
        and entry.get("consolidation_job_id") == consolidation_job_id
        and isinstance(entry.get("retrieval_job_id"), str)
        and entry.get("retrieval_job_id")
        and entry.get("dependency") == f"afterok:{entry['retrieval_job_id']}"
    ]
    if len(matches) != 1:
        raise StagedRunManifestError(
            "Dependency is not a recorded consolidation job for this campaign."
        )
    entry = matches[0]
    provenance = payload["git"]
    if entry.get("kind") == "consolidation_retry":
        execution = entry.get("execution")
        if not isinstance(execution, dict):
            raise StagedRunManifestError(
                "Consolidation retry execution provenance is missing."
            )
        _verify_retry(
            path,
            payload,
            {**payload, **execution},
            entry["retrieval_job_id"],
            execution_context=execution_context,
        )
        provenance = execution.get("git")
    _require_execution_context(
        {**payload, "git": provenance}, execution_context, git_commit
    )
    return str(path)


def _verify_retry(
    path: Path,
    existing: Mapping[str, Any],
    desired: Mapping[str, Any],
    retrieval_job_id: str,
    *,
    execution_context: str = "production",
) -> None:
    if not isinstance(retrieval_job_id, str) or not re.fullmatch(
        r"[0-9]+(?:\[\])?\.[A-Za-z0-9][A-Za-z0-9_.-]*", retrieval_job_id
    ):
        raise StagedRunManifestError(
            "Retry requires a fully qualified retrieval PBS job ID."
        )
    for key in ("campaign", "source"):
        if existing.get(key) != desired.get(key):
            raise StagedRunManifestError(f"Consolidation retry {key} does not match.")
    paths = desired.get("paths")
    existing_paths = existing.get("paths")
    if not isinstance(paths, Mapping) or not isinstance(existing_paths, Mapping):
        raise StagedRunManifestError("Consolidation retry paths must be objects.")
    cache_root = _require_absolute_path(
        paths.get("staged_cache_root", ""), "staged_cache_root"
    )
    if (
        existing_paths.get("staged_cache_root") != cache_root
        or path.resolve()
        != (Path(cache_root) / manifest_name(execution_context)).resolve()
    ):
        raise StagedRunManifestError("Consolidation retry staged cache does not match.")
    for payload in (existing, desired):
        _require_execution_context(payload, execution_context)
    if existing["git"].get("origin_url") != desired["git"].get("origin_url"):
        raise StagedRunManifestError("Consolidation retry Git origin does not match.")
    if not any(
        isinstance(entry, dict)
        and entry.get("kind") != "consolidation_retry"
        and entry.get("retrieval_job_id") == retrieval_job_id
        for entry in existing["submissions"]
    ):
        raise StagedRunManifestError(
            "Retry retrieval job is not recorded for this campaign."
        )


def verify_consolidation_retry(
    manifest_path: str | Path,
    payload: Mapping[str, Any],
    *,
    retrieval_job_id: str,
    execution_context: str = "production",
) -> str:
    """Check a consolidation-only submission without changing producer identity."""
    path = Path(manifest_path)
    _verify_retry(
        path,
        _load_manifest(path, execution_context=execution_context),
        payload,
        retrieval_job_id,
        execution_context=execution_context,
    )
    return str(path)


def record_consolidation_retry(
    manifest_path: str | Path,
    payload: Mapping[str, Any],
    *,
    retrieval_job_id: str,
    consolidation_job_id: str,
    submission_host: str | None = None,
    submitted_at: str | None = None,
    execution_context: str = "production",
) -> str:
    """Append a retry's execution provenance, preserving the original attempt."""
    if not re.fullmatch(r"[0-9]+\.[A-Za-z0-9][A-Za-z0-9_.-]*", consolidation_job_id):
        raise StagedRunManifestError(
            "Retry requires a fully qualified serial PBS job ID."
        )
    path = Path(manifest_path)
    entry = {
        "kind": "consolidation_retry",
        "submitted_at": submitted_at or utc_now(),
        "submission_host": submission_host,
        "retrieval_job_id": retrieval_job_id,
        "consolidation_job_id": consolidation_job_id,
        "dependency": f"afterok:{retrieval_job_id}",
        "execution": {
            key: payload[key] for key in ("run_id", "git", "paths", "runtime")
        },
    }
    if execution_context == RESEARCH_CONTEXT:
        entry["execution"].update(
            {
                key: payload[key]
                for key in ("execution_context", "research_paths", "settings_sha256")
            }
        )
    entry["execution"]["resources"] = payload["scheduler"]["consolidation_resources"]
    with _manifest_lock(path):
        existing = _load_manifest(path, execution_context=execution_context)
        _verify_retry(
            path,
            existing,
            payload,
            retrieval_job_id,
            execution_context=execution_context,
        )
        for recorded in existing["submissions"]:
            if recorded.get("consolidation_job_id") == consolidation_job_id:
                if any(
                    recorded.get(key) != value
                    for key, value in entry.items()
                    if key != "submitted_at"
                ):
                    raise StagedRunManifestError(
                        "Consolidation job already has different provenance."
                    )
                return str(path)
        existing["submissions"].append(entry)
        _atomic_write_json(path, existing)
    return str(path)


@contextmanager
def _manifest_lock(manifest_path: Path) -> Iterator[None]:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.parent / ("." + manifest_path.stem + ".lock")
    with lock_path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def prepare_staged_run_manifest(
    manifest_path: str | Path,
    payload: Mapping[str, Any],
    *,
    execution_context: str = "production",
) -> str:
    """Atomically create a manifest or validate an identical run identity."""
    path = Path(manifest_path)
    desired = dict(payload)
    paths = desired.get("paths")
    if not isinstance(paths, Mapping):
        raise StagedRunManifestError("Staged run manifest paths must be an object.")
    cache_root = paths.get("staged_cache_root")
    if not isinstance(cache_root, str):
        raise StagedRunManifestError(
            "Staged run manifest paths.staged_cache_root must be a string."
        )
    if desired.get("execution_context", "production") != execution_context:
        raise StagedRunManifestError(
            "Execution context does not match desired manifest."
        )
    _require_execution_context(desired, execution_context)
    expected_path = Path(cache_root) / manifest_name(execution_context)
    if path != expected_path:
        raise StagedRunManifestError(
            f"Staged run manifest must be stored at {expected_path}, not {path}."
        )
    with _manifest_lock(path):
        if path.exists():
            existing = _load_manifest(path, execution_context=execution_context)
            if _identity(existing) != _identity(desired):
                raise StagedRunManifestError(
                    f"Staged run manifest is bound to different production settings: {path}"
                )
            return str(path)
        _atomic_write_json(path, desired)
    return str(path)


def record_staged_submission(
    manifest_path: str | Path,
    *,
    retrieval_job_id: str,
    consolidation_job_id: str | None = None,
    submission_host: str | None = None,
    submitted_at: str | None = None,
    execution_context: str = "production",
) -> str:
    """Append or complete one idempotent OpenPBS submission record."""
    path = Path(manifest_path)
    retrieval_job_id = _require_nonempty(
        retrieval_job_id, "submission.retrieval_job_id"
    )
    if consolidation_job_id is not None:
        consolidation_job_id = _require_nonempty(
            consolidation_job_id, "submission.consolidation_job_id"
        )

    _load_manifest(path, execution_context=execution_context)
    with _manifest_lock(path):
        payload = _load_manifest(path, execution_context=execution_context)
        submissions = payload["submissions"]
        existing = next(
            (
                entry
                for entry in submissions
                if isinstance(entry, dict)
                and entry.get("retrieval_job_id") == retrieval_job_id
            ),
            None,
        )
        if existing is None:
            existing = {
                "submitted_at": submitted_at or utc_now(),
                "submission_host": submission_host,
                "retrieval_job_id": retrieval_job_id,
                "consolidation_job_id": consolidation_job_id,
                "dependency": (
                    f"afterok:{retrieval_job_id}"
                    if consolidation_job_id is not None
                    else None
                ),
            }
            submissions.append(existing)
        else:
            recorded = existing.get("consolidation_job_id")
            if (
                recorded is not None
                and consolidation_job_id is not None
                and recorded != consolidation_job_id
            ):
                raise StagedRunManifestError(
                    f"Retrieval job {retrieval_job_id} is already paired with "
                    f"consolidation job {recorded}."
                )
            if consolidation_job_id is not None:
                existing["consolidation_job_id"] = consolidation_job_id
                existing["dependency"] = f"afterok:{retrieval_job_id}"
            if submission_host is not None and existing.get("submission_host") is None:
                existing["submission_host"] = submission_host
        _atomic_write_json(path, payload)
    return str(path)
