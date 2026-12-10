import json
from pathlib import Path

import pytest

from src_arco.campaign import Campaign, initialize_campaign
from src_arco.run_manifest import (
    StagedRunManifestError,
    build_staged_run_manifest,
    prepare_staged_run_manifest,
    record_consolidation_retry,
    record_staged_submission,
    verify_consolidation_dependency,
    verify_consolidation_retry,
)


def _campaign() -> Campaign:
    return Campaign.from_mapping(
        {
            "schema_version": 1,
            "campaign_id": "alaska-test",
            "years": {"start": 1940, "end": 1941},
            "season": {
                "start_month_day": "05-01",
                "end_month_day": "10-31",
            },
            "domain": {
                "region": "alaska",
                "margin_n": 1,
                "zg_top_pa": 70000,
                "zg_bottom": "surface_pressure",
                "allow_bottom_overflow": True,
            },
            "staging": {
                "time_chunk": "month",
                "attempt_timeout_seconds": 20800,
                "include_benchmark_variables": False,
            },
        }
    )


def _payload(
    tmp_path: Path, *, commit: str = "a" * 40, now: str = "2026-07-27T22:00:00+00:00"
):
    cache_root = tmp_path / "staged-zarr" / "alaska" / "alaska-test"
    return build_staged_run_manifest(
        campaign=_campaign(),
        run_id="alaska-test",
        git_branch="production_development_staged",
        git_commit=commit,
        git_upstream="origin/production_development_staged",
        git_origin_url="git@example.invalid:eulerian_heat_budget.git",
        project_root="/home/user/eulerian-heat-budget/production/repo-abcdef0",
        settings_file="/home/user/eulerian-heat-budget/production/repo-abcdef0/settings.sh",
        staged_cache_root=cache_root,
        log_dir=tmp_path / "logs" / "alaska-test",
        mamba_environment="dev_env",
        source_arco_path="gs://example/arco.zarr",
        first_task_index=0,
        last_task_index=1,
        max_parallel=2,
        retrieval_select="1:ncpus=8:mem=8gb",
        retrieval_walltime="48:00:00",
        consolidation_select="1:ncpus=1:mem=4gb",
        consolidation_walltime="12:00:00",
        now=now,
    )


def _manifest_path(tmp_path: Path) -> Path:
    return tmp_path / "staged-zarr" / "alaska" / "alaska-test" / "production_run.json"


def test_prepare_staged_run_manifest_records_complete_provenance(tmp_path):
    manifest_path = _manifest_path(tmp_path)

    prepare_staged_run_manifest(manifest_path, _payload(tmp_path))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["run_type"] == "staged_arco_retrieval"
    assert payload["campaign"]["configuration"]["years"] == {
        "start": 1940,
        "end": 1941,
    }
    assert payload["campaign"]["sha256"] == _campaign().sha256()
    assert payload["git"] == {
        "branch": "production_development_staged",
        "commit": "a" * 40,
        "dirty": False,
        "origin_url": "git@example.invalid:eulerian_heat_budget.git",
        "upstream": "origin/production_development_staged",
    }
    assert payload["runtime"]["mamba_environment"] == "dev_env"
    assert payload["scheduler"]["array"] == {
        "first_task_index": 0,
        "last_task_index": 1,
        "max_parallel": 2,
        "task_count": 2,
    }
    assert payload["scheduler"]["retrieval_resources"]["walltime"] == "48:00:00"
    assert payload["submissions"] == []

    campaign_path = initialize_campaign(manifest_path.parent, _campaign())
    assert campaign_path == manifest_path.parent / "campaign.json"


def test_prepare_staged_run_manifest_is_idempotent_but_rejects_new_commit(tmp_path):
    manifest_path = _manifest_path(tmp_path)
    prepare_staged_run_manifest(manifest_path, _payload(tmp_path))
    record_staged_submission(
        manifest_path,
        retrieval_job_id="100[].venus",
        submitted_at="2026-07-27T22:05:00+00:00",
    )

    prepare_staged_run_manifest(
        manifest_path,
        _payload(tmp_path, now="2026-07-28T00:00:00+00:00"),
    )
    preserved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(preserved["submissions"]) == 1

    with pytest.raises(StagedRunManifestError, match="different production settings"):
        prepare_staged_run_manifest(
            manifest_path,
            _payload(tmp_path, commit="b" * 40),
        )


def test_record_staged_submission_appends_and_completes_idempotently(tmp_path):
    manifest_path = _manifest_path(tmp_path)
    prepare_staged_run_manifest(manifest_path, _payload(tmp_path))

    record_staged_submission(
        manifest_path,
        retrieval_job_id="100[].venus",
        submission_host="venus",
        submitted_at="2026-07-27T22:05:00+00:00",
    )
    record_staged_submission(
        manifest_path,
        retrieval_job_id="100[].venus",
        consolidation_job_id="101.venus",
        submission_host="venus",
    )
    record_staged_submission(
        manifest_path,
        retrieval_job_id="100[].venus",
        consolidation_job_id="101.venus",
        submission_host="venus",
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["submissions"] == [
        {
            "submitted_at": "2026-07-27T22:05:00+00:00",
            "submission_host": "venus",
            "retrieval_job_id": "100[].venus",
            "consolidation_job_id": "101.venus",
            "dependency": "afterok:100[].venus",
        }
    ]

    with pytest.raises(StagedRunManifestError, match="already paired"):
        record_staged_submission(
            manifest_path,
            retrieval_job_id="100[].venus",
            consolidation_job_id="102.venus",
        )


def test_verify_consolidation_dependency_accepts_pending_cache(tmp_path):
    manifest_path = _manifest_path(tmp_path)
    prepare_staged_run_manifest(manifest_path, _payload(tmp_path))
    record_staged_submission(
        manifest_path, retrieval_job_id="100[].venus", consolidation_job_id="101.venus"
    )
    before = manifest_path.read_bytes()
    assert verify_consolidation_dependency(
        manifest_path,
        campaign=_campaign(),
        staged_cache_root=manifest_path.parent,
        git_commit="a" * 40,
        consolidation_job_id="101.venus",
    ) == str(manifest_path)
    assert manifest_path.read_bytes() == before
    assert not (manifest_path.parent / "cache.sqlite").exists()


def _retry_fixture(tmp_path):
    path = _manifest_path(tmp_path)
    prepare_staged_run_manifest(path, _payload(tmp_path))
    record_staged_submission(
        path,
        retrieval_job_id="100[].venus",
        consolidation_job_id="101.venus",
    )
    retry = _payload(tmp_path, commit="b" * 40)
    retry["run_id"] = "alaska-consolidation-retry"
    retry["scheduler"]["consolidation_resources"]["walltime"] = "24:00:00"
    return path, retry


def test_consolidation_retry_preserves_producer_and_records_execution(tmp_path):
    path, retry = _retry_fixture(tmp_path)
    original = json.loads(path.read_text())
    before = path.read_bytes()
    verify_consolidation_retry(path, retry, retrieval_job_id="100[].venus")
    assert path.read_bytes() == before
    for _ in range(2):
        record_consolidation_retry(
            path,
            retry,
            retrieval_job_id="100[].venus",
            consolidation_job_id="102.venus",
            submission_host="venus",
        )
    result = json.loads(path.read_text())
    assert len(result["submissions"]) == 2
    recorded = result["submissions"].pop()
    assert result == original
    assert recorded["execution"]["git"]["commit"] == "b" * 40
    assert recorded["execution"]["resources"]["walltime"] == "24:00:00"
    assert recorded["dependency"] == "afterok:100[].venus"
    verify_consolidation_dependency(
        path,
        campaign=_campaign(),
        staged_cache_root=path.parent,
        git_commit="b" * 40,
        consolidation_job_id="102.venus",
    )
    with pytest.raises(StagedRunManifestError, match="Git provenance"):
        verify_consolidation_dependency(
            path,
            campaign=_campaign(),
            staged_cache_root=path.parent,
            git_commit="a" * 40,
            consolidation_job_id="102.venus",
        )
    retry["scheduler"]["consolidation_resources"]["walltime"] = "36:00:00"
    with pytest.raises(StagedRunManifestError, match="different provenance"):
        record_consolidation_retry(
            path,
            retry,
            retrieval_job_id="100[].venus",
            consolidation_job_id="102.venus",
            submission_host="venus",
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "campaign",
        "source",
        "cache",
        "branch",
        "dirty",
        "commit",
        "origin",
        "unknown_job",
        "injected_job",
        "manifest_path",
        "missing",
    ],
)
def test_consolidation_retry_rejects_mismatches_before_mutation(tmp_path, mutation):
    path, retry = _retry_fixture(tmp_path)
    original_path = path
    before = path.read_bytes()
    retrieval = "100[].venus"
    if mutation in {"campaign", "source"}:
        retry[mutation] = {}
    elif mutation == "cache":
        retry["paths"]["staged_cache_root"] = str(tmp_path / "wrong-cache")
    elif mutation in {"branch", "dirty", "commit", "origin"}:
        key = "origin_url" if mutation == "origin" else mutation
        retry["git"][key] = True if mutation == "dirty" else "wrong"
    elif mutation == "unknown_job":
        retrieval = "200[].venus"
    elif mutation == "injected_job":
        retrieval = "100[].venus,other=value"
    elif mutation == "manifest_path":
        path = path.parent / "other.json"
        path.write_bytes(before)
    elif mutation == "missing":
        path = tmp_path / "missing.json"
    with pytest.raises(StagedRunManifestError):
        verify_consolidation_retry(path, retry, retrieval_job_id=retrieval)
    with pytest.raises(StagedRunManifestError):
        record_consolidation_retry(
            path,
            retry,
            retrieval_job_id=retrieval,
            consolidation_job_id="102.venus",
        )
    assert original_path.read_bytes() == before


@pytest.mark.parametrize(
    "job_id", ["101.venus", "102[].venus", "102.venus,other=value"]
)
def test_consolidation_retry_rejects_job_id_conflicts(tmp_path, job_id):
    path, retry = _retry_fixture(tmp_path)
    before = path.read_bytes()
    with pytest.raises(StagedRunManifestError):
        record_consolidation_retry(
            path,
            retry,
            retrieval_job_id="100[].venus",
            consolidation_job_id=job_id,
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "mutation",
    ["execution", "commit", "dirty", "origin", "cache", "retrieval", "duplicate"],
)
def test_retry_dependency_rejects_inconsistent_execution(tmp_path, mutation):
    path, retry = _retry_fixture(tmp_path)
    record_consolidation_retry(
        path,
        retry,
        retrieval_job_id="100[].venus",
        consolidation_job_id="102.venus",
    )
    payload = json.loads(path.read_text())
    entry = payload["submissions"][-1]
    if mutation == "execution":
        entry.pop("execution")
    elif mutation in {"commit", "dirty", "origin"}:
        key = "origin_url" if mutation == "origin" else mutation
        entry["execution"]["git"][key] = True if mutation == "dirty" else "wrong"
    elif mutation == "cache":
        entry["execution"]["paths"]["staged_cache_root"] = str(tmp_path / "other")
    elif mutation == "retrieval":
        entry["retrieval_job_id"] = "200[].venus"
        entry["dependency"] = "afterok:200[].venus"
    elif mutation == "duplicate":
        payload["submissions"].append(entry)
    path.write_text(json.dumps(payload))
    with pytest.raises(StagedRunManifestError):
        verify_consolidation_dependency(
            path,
            campaign=_campaign(),
            staged_cache_root=path.parent,
            git_commit="b" * 40,
            consolidation_job_id="102.venus",
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "campaign",
        "hash",
        "commit",
        "branch",
        "dirty",
        "cache",
        "unrecorded",
        "unpaired",
        "array_id",
        "injected_id",
        "missing",
        "manifest_path",
    ],
)
def test_verify_consolidation_dependency_rejects_mismatches(tmp_path, mutation):
    manifest_path = _manifest_path(tmp_path)
    prepare_staged_run_manifest(manifest_path, _payload(tmp_path))
    record_staged_submission(
        manifest_path, retrieval_job_id="100[].venus", consolidation_job_id="101.venus"
    )
    payload = json.loads(manifest_path.read_text())
    job_id = "101.venus"
    if mutation == "campaign":
        payload["campaign"]["configuration"]["domain"]["zg_top_pa"] = 50000
    elif mutation == "hash":
        payload["campaign"]["sha256"] = "b" * 64
    elif mutation in {"commit", "branch", "dirty"}:
        invalid_git = {"commit": "b" * 40, "branch": "feature", "dirty": True}
        payload["git"][mutation] = invalid_git[mutation]
    elif mutation == "cache":
        payload["paths"]["staged_cache_root"] = str(tmp_path / "other-cache")
    elif mutation == "unrecorded":
        job_id = "102.venus"
    elif mutation == "unpaired":
        payload["submissions"][0]["dependency"] = "afterok:other"
    elif mutation == "array_id":
        job_id = "100[].venus"
    elif mutation == "injected_id":
        job_id = "101.venus,other=value"
    manifest_path.write_text(json.dumps(payload))
    if mutation == "missing":
        manifest_path.unlink()
    if mutation == "manifest_path":
        manifest_path = manifest_path.parent / "other.json"
    with pytest.raises(StagedRunManifestError):
        verify_consolidation_dependency(
            manifest_path,
            campaign=_campaign(),
            staged_cache_root=_manifest_path(tmp_path).parent,
            git_commit="a" * 40,
            consolidation_job_id=job_id,
        )
