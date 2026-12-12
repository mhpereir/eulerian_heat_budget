"""Isolated project paths, provenance and scheduler submissions (no live qsub)."""

import hashlib
import json
from dataclasses import replace

import pytest
from test_staged_arco_shards import _campaign

from scripts import flux_gradients_project as project
from src import specs
from src_arco import run_manifest


def paths(tmp_path, **changes):
    workspace = tmp_path / "ehb-flux-gradients-comparison"
    arguments = {
        "workspace_root": workspace,
        "project_root": workspace / "production" / "checkout",
        "protected_roots": [tmp_path / "eulerian-heat-budget", tmp_path / "old-data"],
        "region": "test",
        "cube_mode": "full-cube",
        "campaign_id": "test-campaign",
        "run_id": "run-1",
    }
    arguments.update(changes)
    return project.resolve_project_paths(**arguments)


def test_isolated_paths_and_allowlisted_environment(tmp_path, monkeypatch):
    resolved = paths(tmp_path)
    monkeypatch.setenv("STAGED_CACHE_ROOT", str(tmp_path / "old-data"))
    monkeypatch.setenv("EHB_WORKSPACE_ROOT", str(tmp_path / "eulerian-heat-budget"))
    assert (
        resolved.cache
        == resolved.workspace / "campaign-data/staged-zarr/test/full-cube/test-campaign"
    )
    env = project.build_job_environment(
        resolved,
        settings_file=resolved.workspace / "settings.json",
        settings_sha256="b" * 64,
        expected_commit="a" * 40,
        mamba_root=str(tmp_path / "mamba"),
        mamba_environment="dev_env",
        staging_spec=specs.StagingSpec("full-cube"),
        campaign_id="test-campaign",
        run_id="run-1",
    )
    assert all(key.startswith("EHB_FG_") for key in env)
    assert "STAGED_CACHE_ROOT" not in env and "EHB_WORKSPACE_ROOT" not in env
    assert env["EHB_FG_DATA_ROOT"] == str(resolved.data)
    assert not resolved.workspace.exists()


@pytest.mark.parametrize(
    "action,kind,cpus",
    [
        ("retrieve", "retrieval", 2),
        ("consolidate", "consolidation", 1),
        ("validate", "validation", 2),
        ("budget", "budget", 4),
    ],
)
def test_worker_threads_follow_role_allocation(
    tmp_path, monkeypatch, action, kind, cpus
):
    import dask

    _, _, configuration, _, _ = settings(tmp_path)
    configuration["resources"][kind]["select"] = f"1:ncpus={cpus}:mem=8gb"
    monkeypatch.setenv("DASK_NUM_WORKERS", "99")
    monkeypatch.setitem(dask.config.config, "num_workers", 99)
    assert project.configure_worker_threads(action, configuration) == cpus
    assert dask.config.get("num_workers") == cpus
    assert project.os.environ["DASK_NUM_WORKERS"] == str(cpus)


def test_worker_rejects_zero_cpu_allocation(tmp_path):
    _, _, configuration, _, _ = settings(tmp_path)
    configuration["resources"]["budget"]["select"] = "1:ncpus=0:mem=8gb"
    with pytest.raises(ValueError, match="positive"):
        project.configure_worker_threads("budget", configuration)


@pytest.mark.parametrize(
    "case",
    [
        "old_root",
        "sibling_prefix",
        "source_data",
        "traversal",
        "symlink",
        "ancestor",
        "empty_protected",
        "wrong_mode",
        "bad_component",
    ],
)
def test_unsafe_paths_rejected_before_writes(tmp_path, case):
    workspace = tmp_path / "ehb-flux-gradients-comparison"
    changes = {}
    if case == "old_root":
        changes["workspace_root"] = tmp_path / "eulerian-heat-budget"
    elif case == "sibling_prefix":
        changes["data_root"] = tmp_path / "ehb-flux-gradients-comparison-extra" / "data"
    elif case == "source_data":
        changes["data_root"] = workspace / "production" / "checkout" / "data"
    elif case == "traversal":
        changes["data_root"] = workspace / "child" / ".." / "data"
    elif case == "symlink":
        workspace.mkdir()
        (workspace / "campaign-data").symlink_to(tmp_path / "old-data")
    elif case == "ancestor":
        changes["protected_roots"] = [workspace / "campaign-data" / "accepted"]
    elif case == "empty_protected":
        changes["protected_roots"] = []
    elif case == "wrong_mode":
        changes["cube_mode"] = "other"
    else:
        changes["campaign_id"] = "../escape"
    with pytest.raises(ValueError):
        paths(tmp_path, **changes)
    assert not (workspace / "campaign-data/staged-zarr").exists()


def test_checkout_authority(tmp_path, monkeypatch):
    resolved = paths(tmp_path)
    values = {
        ("branch", "--show-current"): project.BRANCH,
        ("rev-parse", "HEAD"): "a" * 40,
        ("rev-parse", "--abbrev-ref", "@{upstream}"): "origin/" + project.BRANCH,
        ("remote", "get-url", "origin"): "git@example/research.git",
        ("status", "--porcelain"): "",
        ("rev-parse", "@{upstream}"): "a" * 40,
        ("ls-remote", "--exit-code", "origin", "refs/heads/" + project.BRANCH): "a" * 40
        + "\trefs/heads/"
        + project.BRANCH,
    }
    monkeypatch.setattr(
        project.subprocess,
        "check_output",
        lambda command, **kw: values[tuple(command[3:])],
    )
    assert (
        project.validate_project_checkout(
            resolved,
            expected_commit="a" * 40,
            expected_origin="git@example/research.git",
            check_remote=True,
        )["dirty"]
        is False
    )
    for key, bad in [
        (("branch", "--show-current"), "production_development_staged"),
        (("status", "--porcelain"), " M changed.py"),
        (("rev-parse", "HEAD"), "b" * 40),
        (
            ("rev-parse", "--abbrev-ref", "@{upstream}"),
            "origin/production_development_staged",
        ),
    ]:
        old = values[key]
        values[key] = bad
        with pytest.raises((ValueError, run_manifest.StagedRunManifestError)):
            project.validate_project_checkout(
                resolved,
                expected_commit="a" * 40,
                expected_origin="git@example/research.git",
            )
        values[key] = old


def settings(tmp_path, end_year=1940):
    resolved = paths(tmp_path)
    campaign = replace(
        _campaign(end_year=end_year), staging_spec=specs.StagingSpec("full-cube")
    )
    settings = {
        "run_id": "run-1",
        "campaign": campaign.to_mapping(),
        "expected_commit": "a" * 40,
        "origin_url": "git@example/research.git",
        "protected_roots": [str(p) for p in resolved.protected_roots],
        "region_label": "test",
        "mamba_root": str(tmp_path / "mamba"),
        "max_parallel": 2,
        "calculation": {"use_surface_variables": False},
        "resources": {
            kind: {"select": "1:ncpus=2:mem=4gb", "walltime": "00:30:00"}
            for kind in ("retrieval", "consolidation", "budget", "validation")
        },
    }
    resolved.workspace.mkdir(parents=True, exist_ok=True)
    file = resolved.workspace / "settings.json"
    file.write_text(json.dumps(settings))
    return (
        resolved,
        campaign,
        settings,
        file,
        hashlib.sha256(file.read_bytes()).hexdigest(),
    )


@pytest.mark.parametrize("end_year", [1940, 1941])
def test_research_submission_identity_and_dependencies(tmp_path, monkeypatch, end_year):
    resolved, campaign, configuration, file, digest = settings(tmp_path, end_year)
    commands = []

    def qsub(command, **kwargs):
        commands.append(command)
        return (
            ("100[].venus" if end_year > 1940 else "100.venus")
            if len(commands) == 1
            else "101.venus"
        )

    monkeypatch.setattr(project.subprocess, "check_output", qsub)
    provenance = {
        "branch": project.BRANCH,
        "upstream": "origin/" + project.BRANCH,
        "commit": "a" * 40,
        "dirty": False,
        "origin_url": configuration["origin_url"],
    }
    project._submit(
        "submit-retrieval", file, digest, configuration, campaign, resolved, provenance
    )
    assert len(commands) == 2
    assert ("-J" in commands[0]) == (end_year > 1940)
    assert "-V" not in commands[0]
    retrieval = "100[].venus" if end_year > 1940 else "100.venus"
    assert "depend=afterok:" + retrieval in commands[1]
    manifest = resolved.cache / "research_run.json"
    payload = json.loads(manifest.read_text())
    assert (
        payload["campaign"]["configuration"]["staging"]["data_contract"]["cube_mode"]
        == "full-cube"
    )
    assert payload["submissions"][0]["consolidation_job_id"] == "101.venus"
    assert (resolved.cache / ".research_run.lock").exists()
    assert not (resolved.cache / "production_run.json").exists()
    run_manifest.verify_consolidation_dependency(
        manifest,
        campaign=campaign,
        staged_cache_root=resolved.cache,
        git_commit="a" * 40,
        consolidation_job_id="101.venus",
        execution_context=project.CONTEXT,
    )
    with pytest.raises(run_manifest.StagedRunManifestError):
        run_manifest.verify_consolidation_dependency(
            manifest,
            campaign=campaign,
            staged_cache_root=resolved.cache,
            git_commit="a" * 40,
            consolidation_job_id="101.venus",
        )
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="different.*run|different execution settings"):
        project._submit(
            "submit-retrieval",
            file,
            "c" * 64,
            configuration,
            campaign,
            resolved,
            provenance,
        )
    assert manifest.read_bytes() == before and len(commands) == 2
    # New calculation identity, same acquisition campaign, explicit surface-use gate.
    calculation = replace(
        resolved,
        output=resolved.output.parent / "surface-on",
        logs=resolved.logs.parent / "surface-on",
        validation=resolved.validation.parent / "surface-on",
    )
    configuration = {
        **configuration,
        "run_id": "surface-on",
        "consolidation_job_id": "101.venus",
        "calculation": {"use_surface_variables": True},
        "budget_request": {
            "zg_top_pa": 70000.0,
            "zg_bottom": "surface_pressure",
            "zg_bottom_pa": None,
            "allow_bottom_overflow": True,
        },
    }
    project._submit(
        "submit-budget", file, digest, configuration, campaign, calculation, provenance
    )
    assert len(commands) == 3 and "depend=afterok:101.venus" in commands[-1]
    assert (
        json.loads((calculation.output / "research_execution.json").read_text())[
            "settings"
        ]["calculation"]["use_surface_variables"]
        is True
    )
    record = json.loads((calculation.output / "research_execution.json").read_text())
    assert record["resolved_budget_request"]["zg_top_pa"] == 70000.0
    assert record["settings"]["campaign"] == campaign.to_mapping()
    with pytest.raises(ValueError, match="already exists"):
        project._submit(
            "submit-budget",
            file,
            digest,
            configuration,
            campaign,
            calculation,
            provenance,
        )
    assert len(commands) == 3


def test_configuration_conflicts_and_queued_settings_tampering(tmp_path):
    resolved, _campaign, _configuration, file, digest = settings(tmp_path)
    env = {
        "EHB_FG_WORKSPACE_ROOT": str(resolved.workspace),
        "EHB_FG_PROJECT_ROOT": str(resolved.project),
        "EHB_FG_SETTINGS_FILE": str(file),
        "EHB_FG_SETTINGS_SHA256": digest,
        "STAGED_CACHE_ROOT": str(tmp_path / "old-data"),
        "LOG_DIR": str(tmp_path / "old-data"),
    }
    assert project._configuration(env)[-1] == resolved
    with pytest.raises(ValueError, match="conflicts"):
        project._configuration({**env, "EHB_FG_CUBE_MODE": "flux-cube"})
    file.write_text(file.read_text() + "\n")
    with pytest.raises(ValueError, match="changed after submission"):
        project._configuration(env)


def test_cross_mode_symlink_is_rejected(tmp_path):
    resolved = paths(tmp_path)
    redirect = resolved.data / "staged-zarr/test/flux-cube"
    redirect.mkdir(parents=True)
    (resolved.data / "staged-zarr/test/full-cube").symlink_to(
        redirect, target_is_directory=True
    )
    with pytest.raises(ValueError, match="symlink redirects"):
        paths(tmp_path)


def test_research_retry_retains_separate_context_and_execution(tmp_path, monkeypatch):
    resolved, campaign, configuration, file, digest = settings(tmp_path)
    ids = iter(["100.venus", "101.venus"])
    monkeypatch.setattr(
        project.subprocess, "check_output", lambda *args, **kwargs: next(ids)
    )
    provenance = {
        "branch": project.BRANCH,
        "upstream": "origin/" + project.BRANCH,
        "commit": "a" * 40,
        "dirty": False,
        "origin_url": configuration["origin_url"],
    }
    project._submit(
        "submit-retrieval", file, digest, configuration, campaign, resolved, provenance
    )
    path = resolved.cache / "research_run.json"
    payload = json.loads(path.read_text())
    retry = {**payload, "git": {**payload["git"], "commit": "b" * 40}}
    run_manifest.verify_consolidation_retry(
        path, retry, retrieval_job_id="100.venus", execution_context=project.CONTEXT
    )
    run_manifest.record_consolidation_retry(
        path,
        retry,
        retrieval_job_id="100.venus",
        consolidation_job_id="102.venus",
        execution_context=project.CONTEXT,
    )
    run_manifest.verify_consolidation_dependency(
        path,
        campaign=campaign,
        staged_cache_root=resolved.cache,
        git_commit="b" * 40,
        consolidation_job_id="102.venus",
        execution_context=project.CONTEXT,
    )
    assert json.loads(path.read_text())["git"]["commit"] == "a" * 40
    with pytest.raises(run_manifest.StagedRunManifestError):
        run_manifest.verify_consolidation_retry(
            path, retry, retrieval_job_id="100.venus"
        )


def test_worker_scratch_isolated_and_not_reused(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    for variable in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
        monkeypatch.setenv(variable, str(tmp_path / "old-unused"))
    resolved = paths(tmp_path)
    scratch = project.prepare_worker_scratch(resolved, "retrieve", "123[1].venus")
    assert scratch.is_relative_to(resolved.logs)
    assert all(
        Path(os.environ[name]).is_relative_to(scratch)
        for name in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR")
    )
    with pytest.raises(FileExistsError):
        project.prepare_worker_scratch(resolved, "retrieve", "123[1].venus")
    with pytest.raises(ValueError):
        project.prepare_worker_scratch(resolved, "retrieve", "../escape")


@pytest.mark.parametrize("override", [False, True])
def test_budget_worker_writes_netcdf_and_records_distinct_input_producer(
    tmp_path, monkeypatch, override
):
    resolved, campaign, configuration, _file, _digest = settings(tmp_path)
    if override:
        configuration["budget_request"] = {
            "zg_top_pa": 70000.0,
            "zg_bottom": "surface_pressure",
            "zg_bottom_pa": None,
            "allow_bottom_overflow": True,
        }
    configuration["input_producer_commit"] = "b" * 40
    configuration["consolidation_job_id"] = "101.venus"
    provenance = {"commit": "a" * 40}
    resolved.output.mkdir(parents=True)
    (resolved.output / "research_execution.json").write_text(
        json.dumps(
            {
                "git": provenance,
                "settings": configuration,
                "paths": resolved.to_mapping(),
                "resolved_budget_request": project.resolve_budget_request(
                    configuration, campaign
                ),
            }
        )
    )
    monkeypatch.setenv("PBS_JOBID", "102.venus")
    monkeypatch.setattr(project, "prepare_worker_scratch", lambda *a: None)
    verified = []
    monkeypatch.setattr(
        project.run_manifest,
        "verify_consolidation_dependency",
        lambda *a, **kw: verified.append(kw),
    )
    monkeypatch.setattr(project, "validate_consolidated_campaign", lambda *a: None)
    commands = []
    monkeypatch.setattr(
        project.subprocess, "run", lambda command, **kw: commands.append(command)
    )
    project._worker("budget", configuration, campaign, resolved, provenance)
    assert "--write-netcdf" in commands[0]
    assert "--no-use-surface-variables" in commands[0]
    assert verified[0]["git_commit"] == "b" * 40

    assert verified[0]["campaign"] is campaign
    assert commands[0][commands[0].index("--zg-top-pa") + 1] == (
        "70000.0" if override else "80000.0"
    )
    assert commands[0][commands[0].index("--zg-bottom") + 1] == (
        "surface_pressure" if override else "pressure_level"
    )
    assert (
        "--allow-bottom-overflow" in commands[0]
        if override
        else "--no-allow-bottom-overflow" in commands[0]
    )
    if override:
        assert "--zg-bottom-pa" not in commands[0]
        record_path = resolved.output / "research_execution.json"
        record = json.loads(record_path.read_text())
        record["resolved_budget_request"]["zg_top_pa"] = 50000.0
        record_path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="budget request differs"):
            project._worker("budget", configuration, campaign, resolved, provenance)


def test_budget_request_reuses_native_cube_without_changing_campaign(tmp_path):
    _, campaign, configuration, _, _ = settings(tmp_path)
    campaign = replace(
        campaign,
        start_year=2021,
        end_year=2022,
        start_month_day="05-01",
        end_month_day="10-31",
    )
    original = campaign.to_mapping()
    configuration["budget_request"] = {
        "zg_top_pa": 70000.0,
        "zg_bottom": "surface_pressure",
        "zg_bottom_pa": None,
        "allow_bottom_overflow": True,
        "end_month_day": "05-02",
    }
    request = project.resolve_budget_request(configuration, campaign)
    assert campaign.to_mapping() == original
    assert project.budget_time_window(request, 2021) == (
        "2021-05-01T00:00:00",
        "2021-05-02T23:00:00",
    )
    assert project.budget_time_window(request, 2022) == (
        "2022-05-01T00:00:00",
        "2022-05-02T23:00:00",
    )
    # Retrieval still receives its original fixed pressure bounds.
    acquisition = project._domain_args(campaign)
    assert acquisition[acquisition.index("--zg-top-pa") + 1] == "80000.0"
    assert "--zg-bottom-pa" in acquisition
    for staging in (
        specs.StagingSpec("flux-cube"),
        specs.StagingSpec("full-cube", "integration"),
    ):
        with pytest.raises(ValueError, match="full-cube native-all"):
            project.resolve_budget_request(
                configuration, replace(campaign, staging_spec=staging)
            )


@pytest.mark.parametrize(
    "override",
    [
        None,
        [],
        {"region": "pnw_bartusek"},
        {"zg_top_pa": True},
        {"zg_top_pa": float("nan")},
        {"zg_top_pa": 99.0},
        {"zg_bottom_pa": 100001.0},
        {"zg_top_pa": 100000.0},
        {"zg_bottom": "unknown"},
        {"zg_bottom": "surface_pressure"},
        {"zg_bottom_pa": None},
        {"allow_bottom_overflow": "true"},
        {"start_month_day": "6-01"},
        {"start_month_day": "02-30"},
        {"start_month_day": "05-31"},
        {"end_month_day": "06-02"},
        {"start_month_day": "06-02", "end_month_day": "06-01"},
    ],
)
def test_invalid_budget_request_rejected_before_submission(tmp_path, override):
    resolved, _, configuration, file, _ = settings(tmp_path)
    configuration["budget_request"] = override
    file.write_text(json.dumps(configuration))
    environment = {
        "EHB_FG_SETTINGS_FILE": str(file),
        "EHB_FG_WORKSPACE_ROOT": str(resolved.workspace),
        "EHB_FG_PROJECT_ROOT": str(resolved.project),
    }
    with pytest.raises(ValueError):
        project._configuration(environment)
    assert not resolved.output.exists()
    assert not resolved.logs.exists()
