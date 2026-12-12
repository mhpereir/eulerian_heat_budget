"""Isolated preflight and execution adapter for the flux-gradient research project."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import config, specs
from src_arco import run_manifest
from src_arco.campaign import Campaign, initialize_campaign
from src_arco.consolidation import (
    consolidate,
    finalize_year_shard,
    validate_consolidated_campaign,
    year_shard_root,
)
from src_arco.shard_artifacts import atomic_write_json

BRANCH = "project/flux-gradients-comparison"
CONTEXT = run_manifest.RESEARCH_CONTEXT


def _component(value: str, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-z0-9][a-z0-9_-]*", value):
        raise ValueError(f"{field} must be a single lowercase path component.")
    return value


def _resolved(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"An absolute path without traversal is required: {value}")
    return path.resolve()


def _overlap(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


@dataclass(frozen=True)
class ProjectPaths:
    workspace: Path
    data: Path
    project: Path
    cache: Path
    output: Path
    validation: Path
    logs: Path
    protected_roots: tuple[Path, ...]

    def to_mapping(self) -> dict:
        return {
            key: [str(p) for p in value] if isinstance(value, tuple) else str(value)
            for key, value in asdict(self).items()
        }


def resolve_project_paths(
    *,
    workspace_root,
    project_root,
    protected_roots,
    region,
    cube_mode,
    campaign_id,
    run_id,
    data_root=None,
) -> ProjectPaths:
    workspace = _resolved(workspace_root)
    data = (
        _resolved(data_root) if data_root is not None else workspace / "campaign-data"
    )
    region = _component(region, "region")
    mode = specs.StagingSpec(cube_mode=cube_mode).cube_mode
    campaign_id = _component(campaign_id, "campaign_id")
    run_id = _component(run_id, "run_id")
    paths = ProjectPaths(
        workspace,
        data,
        _resolved(project_root),
        (data / "staged-zarr" / region / mode / campaign_id).resolve(),
        (data / "run-budget" / region / mode / run_id).resolve(),
        (data / "validation" / region / mode / run_id).resolve(),
        (data / "logs" / region / mode / run_id).resolve(),
        tuple(_resolved(p) for p in protected_roots),
    )
    expected = [
        ("cache", "staged-zarr", campaign_id),
        ("output", "run-budget", run_id),
        ("validation", "validation", run_id),
        ("logs", "logs", run_id),
    ]
    for name, category, identity in expected:
        if getattr(paths, name) != data / category / region / mode / identity:
            raise ValueError(
                "Artifact symlink redirects the configured mode or identity."
            )
    validate_project_paths(paths)
    return paths


def validate_project_paths(paths: ProjectPaths) -> None:
    if not paths.protected_roots:
        raise ValueError(
            "Record the existing project and data roots before deployment."
        )
    if paths.data == paths.workspace or not paths.data.is_relative_to(paths.workspace):
        raise ValueError("Research data must remain inside its workspace.")
    if not any(
        paths.project.is_relative_to((paths.workspace / name).resolve())
        for name in ("development", "production")
    ):
        raise ValueError("Research checkout must be below development/ or production/.")
    for value in (
        paths.workspace,
        paths.data,
        paths.project,
        paths.cache,
        paths.output,
        paths.validation,
        paths.logs,
    ):
        if "eulerian-heat-budget" in value.parts or any(
            _overlap(value, root) for root in paths.protected_roots
        ):
            raise ValueError("Research paths overlap the protected original project.")
    if any(
        _overlap(paths.data, (paths.workspace / name).resolve())
        for name in ("development", "production")
    ):
        raise ValueError("Research data and source directories must be separate.")
    for value in (
        paths.workspace,
        paths.data,
        paths.project,
        paths.cache,
        paths.output,
        paths.validation,
        paths.logs,
    ):
        if not value.is_absolute() or value != value.resolve():
            raise ValueError("Project paths must be absolute and resolved.")
    artifacts = (paths.cache, paths.output, paths.validation, paths.logs)
    for index, path in enumerate(artifacts):
        if path == paths.data or not path.is_relative_to(paths.data):
            raise ValueError("Artifact path escapes the approved data root.")
        if any(_overlap(path, other) for other in artifacts[index + 1 :]):
            raise ValueError("Research artifact paths overlap.")
    relative = [path.relative_to(paths.data).parts for path in artifacts]
    if any(len(parts) != 4 for parts in relative):
        raise ValueError(
            "Research artifact paths must use category/region/mode/identity."
        )
    if [parts[0] for parts in relative] != [
        "staged-zarr",
        "run-budget",
        "validation",
        "logs",
    ]:
        raise ValueError("Research artifact categories do not match their roles.")
    if len({parts[1:3] for parts in relative}) != 1 or relative[0][2] not in (
        "flux-cube",
        "full-cube",
    ):
        raise ValueError("Research paths mix regions or cube modes.")
    if len({parts[3] for parts in relative[1:]}) != 1:
        raise ValueError("Calculation, validation and log identities must agree.")


def validate_project_checkout(
    paths: ProjectPaths,
    *,
    expected_commit: str,
    expected_origin: str,
    check_remote: bool = False,
) -> dict:
    validate_project_paths(paths)
    if not paths.project.is_relative_to((paths.workspace / "production").resolve()):
        raise ValueError(
            "Execution requires a named immutable checkout below production/."
        )

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(paths.project), *args], text=True
        ).strip()

    provenance = {
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "upstream": git("rev-parse", "--abbrev-ref", "@{upstream}"),
        "origin_url": git("remote", "get-url", "origin"),
        "dirty": bool(git("status", "--porcelain")),
    }
    run_manifest._require_research_git(provenance, expected_commit)
    if provenance["origin_url"] != expected_origin or not expected_origin:
        raise ValueError("Research repository origin does not match settings.")
    if git("rev-parse", "@{upstream}") != expected_commit:
        raise ValueError("Research checkout differs from its recorded upstream commit.")
    if check_remote:
        remote = git(
            "ls-remote", "--exit-code", "origin", f"refs/heads/{BRANCH}"
        ).split()
        if not remote or remote[0] != expected_commit:
            raise ValueError("Research checkout is not at the live project branch tip.")
    return provenance


def build_job_environment(
    paths: ProjectPaths,
    *,
    settings_file: Path,
    settings_sha256: str,
    expected_commit: str,
    mamba_root: str,
    mamba_environment: str,
    staging_spec: specs.StagingSpec,
    campaign_id: str,
    run_id: str,
) -> dict[str, str]:
    validate_project_paths(paths)
    result = {
        "EHB_FG_WORKSPACE_ROOT": str(paths.workspace),
        "EHB_FG_DATA_ROOT": str(paths.data),
        "EHB_FG_PROJECT_ROOT": str(paths.project),
        "EHB_FG_SETTINGS_FILE": str(settings_file.resolve()),
        "EHB_FG_SETTINGS_SHA256": settings_sha256,
        "EHB_FG_EXPECTED_COMMIT": expected_commit,
        "EHB_FG_MAMBA_ROOT": str(_resolved(mamba_root)),
        "EHB_FG_MAMBA_ENV": mamba_environment,
        "EHB_FG_CUBE_MODE": staging_spec.cube_mode,
        "EHB_FG_PRESSURE_COVERAGE": staging_spec.pressure_coverage,
        "EHB_FG_CAMPAIGN_ID": campaign_id,
        "EHB_FG_RUN_ID": run_id,
    }
    if any(any(c in value for c in ",\n\r") for value in result.values()):
        raise ValueError("PBS environment values cannot contain commas or newlines.")
    return result


def _configuration(environ=os.environ):
    settings_file = _resolved(environ["EHB_FG_SETTINGS_FILE"])
    data = settings_file.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if environ.get("EHB_FG_SETTINGS_SHA256", digest) != digest:
        raise ValueError("Queued research settings changed after submission.")
    settings = json.loads(data)
    campaign = Campaign.from_mapping(settings["campaign"])
    if "input_producer_commit" in settings and not re.fullmatch(
        r"[0-9a-f]{40}", str(settings["input_producer_commit"])
    ):
        raise ValueError("Input producer must be an explicit full Git commit.")
    if campaign.staging_spec is None:
        raise ValueError("Research execution requires a v2 campaign.")
    for key, expected in {
        "EHB_FG_CUBE_MODE": campaign.staging_spec.cube_mode,
        "EHB_FG_PRESSURE_COVERAGE": campaign.staging_spec.pressure_coverage,
        "EHB_FG_CAMPAIGN_ID": campaign.campaign_id,
        "EHB_FG_RUN_ID": settings["run_id"],
        "EHB_FG_EXPECTED_COMMIT": settings["expected_commit"],
    }.items():
        if key in environ and environ[key] != expected:
            raise ValueError(f"{key} conflicts with the immutable settings.")
    paths = resolve_project_paths(
        workspace_root=environ["EHB_FG_WORKSPACE_ROOT"],
        project_root=environ["EHB_FG_PROJECT_ROOT"],
        data_root=environ.get("EHB_FG_DATA_ROOT"),
        protected_roots=settings["protected_roots"],
        region=campaign.region or settings["region_label"],
        cube_mode=campaign.staging_spec.cube_mode,
        campaign_id=campaign.campaign_id,
        run_id=settings["run_id"],
    )
    if not settings_file.is_relative_to(paths.workspace):
        raise ValueError(
            "Research settings must reside inside the dedicated workspace."
        )
    for kind in ("retrieval", "consolidation", "budget", "validation"):
        resources = settings["resources"][kind]
        if not re.fullmatch(r"\d+:ncpus=\d+:mem=\d+(?:gb|mb)", resources["select"]):
            raise ValueError(f"{kind} must declare select, ncpus and memory.")
        if not re.fullmatch(r"\d+:\d{2}:\d{2}", resources["walltime"]):
            raise ValueError(f"{kind} must declare walltime.")
    if type(settings["max_parallel"]) is not int or settings["max_parallel"] < 1:
        raise ValueError("max_parallel must be a positive integer.")
    resolve_calculation_settings(
        settings["calculation"], campaign.staging_spec.cube_mode
    )
    resolve_budget_request(settings, campaign)
    return settings_file, digest, settings, campaign, paths


def resolve_calculation_settings(calculation, cube_mode):
    """Validate immutable research settings and resolve the per-method contract."""
    from src.gradient_advection import comparison_metadata
    from src.specs import AdvectionComparisonSpec, GradientAdvectionSpec

    if "advection_comparison" in calculation:
        allowed = {
            "advection_comparison",
            "vertical_gradient_method",
            "diagnostic_plots",
        }
        if set(calculation) - allowed:
            raise ValueError(
                "Comparison uses per-method settings; omit the legacy surface gate."
            )
        if cube_mode != "full-cube":
            raise ValueError("The advection comparison requires full-cube staging.")
        spec = AdvectionComparisonSpec(
            preset=calculation["advection_comparison"],
            gradient=GradientAdvectionSpec(
                vertical_method=calculation.get("vertical_gradient_method", "Q")
            ),
        )
        resolved = comparison_metadata(spec)
        arguments = [
            "--advection-comparison",
            spec.preset,
            "--vertical-gradient-method",
            "Q",
        ]
    else:
        if set(calculation) - {"use_surface_variables", "diagnostic_plots"}:
            raise ValueError("Unknown legacy calculation settings.")
        gate = calculation.get("use_surface_variables")
        if type(gate) is not bool:
            raise ValueError(
                "Calculation surface gate must be explicitly true or false."
            )
        resolved = {"use_surface_variables": gate}
        arguments = [
            "--use-surface-variables" if gate else "--no-use-surface-variables"
        ]
        if gate:
            arguments += ["--surface-variable-mode", "combined"]
    plots = calculation.get("diagnostic_plots", False)
    if type(plots) is not bool:
        raise ValueError("diagnostic_plots must be explicitly true or false.")
    arguments.append("--diagnostic-plots" if plots else "--no-diagnostic-plots")
    return resolved, arguments


def budget_time_window(request, year):
    """Resolve inclusive hourly bounds without extending acquisition coverage."""
    days = []
    for key in ("start_month_day", "end_month_day"):
        value = request[key]
        if not isinstance(value, str) or not re.fullmatch(r"\d{2}-\d{2}", value):
            raise ValueError(f"budget_request.{key} must use MM-DD.")
        days.append(date.fromisoformat(f"{year:04d}-{value}"))
    return days[0].isoformat() + "T00:00:00", days[1].isoformat() + "T23:00:00"


def resolve_budget_request(settings, campaign):
    """Keep calculation bounds separate from the immutable acquisition campaign."""
    vertical_keys = ("zg_top_pa", "zg_bottom", "zg_bottom_pa", "allow_bottom_overflow")
    keys = (*vertical_keys, "start_month_day", "end_month_day")
    request = {key: getattr(campaign, key) for key in keys}
    override = settings.get("budget_request", {})
    if not isinstance(override, dict) or set(override) - set(keys):
        raise ValueError("Unknown or invalid budget_request settings.")
    request.update(override)
    for key in ("zg_top_pa", "zg_bottom_pa"):
        value = request[key]
        if key == "zg_bottom_pa" and value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 100 <= value <= 100000
        ):
            raise ValueError(
                f"budget_request.{key} must be a pressure in 100-100000 Pa."
            )
        request[key] = float(value)
    if request["zg_bottom"] not in ("surface_pressure", "pressure_level"):
        raise ValueError("budget_request.zg_bottom is invalid.")
    if request["zg_bottom"] == "surface_pressure":
        if request["zg_bottom_pa"] is not None:
            raise ValueError("A surface budget_request must have zg_bottom_pa=null.")
    elif (
        request["zg_bottom_pa"] is None
        or request["zg_bottom_pa"] <= request["zg_top_pa"]
    ):
        raise ValueError(
            "A fixed budget_request needs bottom pressure greater than top."
        )
    if type(request["allow_bottom_overflow"]) is not bool:
        raise ValueError("budget_request.allow_bottom_overflow must be boolean.")
    changed_vertical = any(
        request[key] != getattr(campaign, key) for key in vertical_keys
    )
    if changed_vertical and campaign.staging_spec != specs.StagingSpec(
        "full-cube", "native-all"
    ):
        raise ValueError(
            "Changed budget pressure bounds require full-cube native-all input."
        )
    for year in range(campaign.start_year, campaign.end_year + 1):
        start, end = budget_time_window(request, year)
        acquired_start, acquired_end = campaign.time_window(year)
        if not acquired_start <= start <= end <= acquired_end:
            raise ValueError("budget_request time window must lie within acquisition.")
    return request


def _domain_args(campaign, *, budget_request=None):
    vertical = budget_request or asdict(campaign)
    if campaign.region is not None:
        args = ["--region", campaign.region]
    else:
        args = [
            item
            for flag, value in zip(
                ("--lat-min", "--lat-max", "--lon-min", "--lon-max"), campaign.bbox
            )
            for item in (flag, str(value))
        ]
    args += [
        "--margin-n",
        str(campaign.margin_n),
        "--zg-top-pa",
        str(vertical["zg_top_pa"]),
        "--zg-bottom",
        vertical["zg_bottom"],
    ]
    if vertical["zg_bottom_pa"] is not None:
        args += ["--zg-bottom-pa", str(vertical["zg_bottom_pa"])]
    args += [
        "--allow-bottom-overflow"
        if vertical["allow_bottom_overflow"]
        else "--no-allow-bottom-overflow"
    ]
    if campaign.include_benchmark_variables:
        args += ["--include-benchmark-variables"]
    return args


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "preflight",
            "submit-retrieval",
            "submit-budget",
            "submit-validation",
            "retrieve",
            "consolidate",
            "budget",
            "validate",
        ),
    )
    return parser


def main():
    args = _build_parser().parse_args()
    settings_file, digest, settings, campaign, paths = _configuration()
    submitting = args.action.startswith("submit-")
    provenance = validate_project_checkout(
        paths,
        expected_commit=settings["expected_commit"],
        expected_origin=settings["origin_url"],
        check_remote=submitting,
    )
    print(
        json.dumps(
            {
                "action": args.action,
                "budget_request": resolve_budget_request(settings, campaign),
                "git": provenance,
                "paths": paths.to_mapping(),
                "python": sys.executable,
                "job_id": os.environ.get("PBS_JOBID"),
                "host": socket.gethostname(),
                "time": run_manifest.utc_now(),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if args.action == "preflight":
        return
    if not submitting and "PBS_JOBID" not in os.environ:
        raise ValueError("Research workers must execute in OpenPBS.")
    if not submitting and Path(sys.prefix).name != settings.get(
        "mamba_environment", "dev_env"
    ):
        raise ValueError(
            "Worker interpreter does not match the recorded Mamba environment."
        )
    if submitting:
        _submit(
            args.action, settings_file, digest, settings, campaign, paths, provenance
        )
    else:
        _worker(args.action, settings, campaign, paths, provenance)


def _submit(action, settings_file, digest, settings, campaign, paths, provenance):
    env = build_job_environment(
        paths,
        settings_file=settings_file,
        settings_sha256=digest,
        expected_commit=provenance["commit"],
        mamba_root=settings["mamba_root"],
        mamba_environment=settings.get("mamba_environment", "dev_env"),
        staging_spec=campaign.staging_spec,
        campaign_id=campaign.campaign_id,
        run_id=settings["run_id"],
    )
    manifest = paths.cache / run_manifest.RESEARCH_MANIFEST_NAME

    def qsub(kind, *, yearly=False, dependency=None):
        resources = settings["resources"][kind]
        worker_name = {
            "retrieval": "retrieve",
            "consolidation": "consolidate",
            "validation": "validate",
        }.get(kind, kind)
        command = [
            "qsub",
            "-N",
            f"ehb_fg_{kind}",
            "-j",
            "oe",
            "-o",
            str(paths.logs),
            "-l",
            "select=" + resources["select"],
            "-l",
            "walltime=" + resources["walltime"],
            "-v",
            ",".join(f"{key}={value}" for key, value in env.items()),
        ]
        if yearly and campaign.task_count > 1:
            command += ["-J", f"0-{campaign.task_count - 1}%{settings['max_parallel']}"]
        if dependency:
            command += ["-W", "depend=afterok:" + dependency]
        command += [
            str(
                paths.project
                / "schedulers/flux_gradients_comparison"
                / (worker_name + ".pbs")
            )
        ]
        job = subprocess.check_output(command, text=True).strip()
        if not re.fullmatch(r"\d+(?:\[\])?\.[A-Za-z0-9_.-]+", job):
            raise ValueError(f"Unexpected qsub job identity: {job!r}")
        print(f"{kind}_job_id={job}", flush=True)
        return job

    if action == "submit-retrieval":
        namespace_identity = {
            "campaign_sha256": campaign.sha256(),
            "run_id": settings["run_id"],
            "git_commit": provenance["commit"],
            "settings_sha256": digest,
        }
        log_binding = paths.logs / "research_namespace.json"
        if paths.logs.exists() and (
            not log_binding.is_file()
            or json.loads(log_binding.read_text()) != namespace_identity
        ):
            raise ValueError(
                "Research logs are already owned by a different or unknown run."
            )
        payload = run_manifest.build_staged_run_manifest(
            campaign=campaign,
            run_id=settings["run_id"],
            git_branch=provenance["branch"],
            git_commit=provenance["commit"],
            git_upstream=provenance["upstream"],
            git_origin_url=provenance["origin_url"],
            project_root=paths.project,
            settings_file=settings_file,
            staged_cache_root=paths.cache,
            log_dir=paths.logs,
            mamba_environment=settings.get("mamba_environment", "dev_env"),
            source_arco_path=config.DEFAULT_ARCO_PATH,
            first_task_index=0,
            last_task_index=campaign.task_count - 1,
            max_parallel=settings["max_parallel"],
            retrieval_select=settings["resources"]["retrieval"]["select"],
            retrieval_walltime=settings["resources"]["retrieval"]["walltime"],
            consolidation_select=settings["resources"]["consolidation"]["select"],
            consolidation_walltime=settings["resources"]["consolidation"]["walltime"],
            execution_context=CONTEXT,
            research_paths=paths.to_mapping(),
            settings_sha256=digest,
        )
        # Validate an existing identity before creating any additional artifacts.
        if manifest.exists() and run_manifest._identity(
            run_manifest._load_manifest(manifest, execution_context=CONTEXT)
        ) != run_manifest._identity(payload):
            raise ValueError(
                "Research campaign is bound to different execution settings."
            )
        initialize_campaign(paths.cache, campaign)
        run_manifest.prepare_staged_run_manifest(
            manifest, payload, execution_context=CONTEXT
        )
        paths.logs.mkdir(parents=True, exist_ok=True)
        atomic_write_json(log_binding, namespace_identity)
        retrieval = qsub("retrieval", yearly=True)
        run_manifest.record_staged_submission(
            manifest, retrieval_job_id=retrieval, execution_context=CONTEXT
        )
        consolidation = qsub("consolidation", dependency=retrieval)
        run_manifest.record_staged_submission(
            manifest,
            retrieval_job_id=retrieval,
            consolidation_job_id=consolidation,
            execution_context=CONTEXT,
        )
        return
    if action == "submit-budget":
        dependency = settings["consolidation_job_id"]
        run_manifest.verify_consolidation_dependency(
            manifest,
            campaign=campaign,
            staged_cache_root=paths.cache,
            git_commit=settings.get("input_producer_commit", provenance["commit"]),
            consolidation_job_id=dependency,
            execution_context=CONTEXT,
        )
        destination = paths.output
        kind = "budget"
    else:
        dependency = None
        if "acceptance" in settings:
            from scripts.validate_staging_acceptance import acceptance_dependencies

            dependency = acceptance_dependencies(settings, paths)
        destination = paths.validation
        kind = "validation"
    if destination.exists() or paths.logs.exists():
        raise ValueError(
            "Calculation/validation run or log path already exists; select a fresh run ID."
        )
    destination.mkdir(parents=True, exist_ok=False)
    paths.logs.mkdir(parents=True, exist_ok=False)
    record = {
        "git": provenance,
        "settings_sha256": digest,
        "settings": settings,
        "paths": paths.to_mapping(),
        "created_at": run_manifest.utc_now(),
        "dependency": dependency,
    }
    if "advection_comparison" in settings["calculation"]:
        record["resolved_calculation"], _ = resolve_calculation_settings(
            settings["calculation"], campaign.staging_spec.cube_mode
        )
    if kind == "budget" and "budget_request" in settings:
        record["resolved_budget_request"] = resolve_budget_request(settings, campaign)
    record_path = destination / "research_execution.json"
    atomic_write_json(record_path, record)
    record["job_id"] = qsub(kind, yearly=kind == "budget", dependency=dependency)
    atomic_write_json(record_path, record)


def prepare_worker_scratch(paths: ProjectPaths, action: str, job_id: str) -> Path:
    """Reserve one recorded scratch namespace without touching prior attempts."""
    validate_project_paths(paths)
    if action not in (
        "retrieve",
        "consolidate",
        "budget",
        "validate",
    ) or not re.fullmatch(r"[0-9]+(?:\[[0-9]*\])?\.[A-Za-z0-9_.-]+", job_id):
        raise ValueError("Invalid worker action or PBS identity for scratch storage.")
    name = action + "-" + job_id.replace("[", "_").replace("]", "_")
    scratch = paths.logs / "scratch" / name
    if scratch.resolve() != scratch or not scratch.is_relative_to(paths.logs):
        raise ValueError("Worker scratch path escapes its research log namespace.")
    scratch.mkdir(parents=True, exist_ok=False)
    for variable, subdirectory in [
        ("TMPDIR", "tmp"),
        ("XDG_CACHE_HOME", "cache"),
        ("MPLCONFIGDIR", "matplotlib"),
    ]:
        directory = scratch / subdirectory
        directory.mkdir()
        os.environ[variable] = str(directory)
    print(json.dumps({"scratch": str(scratch), "job_id": job_id}), flush=True)
    return scratch


def configure_worker_threads(action, settings):
    """Limit Dask to the CPUs reserved on the worker's PBS node."""
    import dask

    kind = {
        "retrieve": "retrieval",
        "consolidate": "consolidation",
        "validate": "validation",
    }.get(action, action)
    selection = settings["resources"][kind]["select"]
    match = re.fullmatch(r"[1-9]\d*:ncpus=([1-9]\d*):mem=[1-9]\d*(?:gb|mb)", selection)
    if match is None:
        raise ValueError(
            "Worker resources must declare positive node, CPU and memory counts."
        )
    workers = int(match.group(1))
    os.environ["DASK_NUM_WORKERS"] = str(workers)
    dask.config.set({"num_workers": workers})
    print(
        json.dumps({"dask_num_workers": workers, "resource_selection": selection}),
        flush=True,
    )
    return workers


def _worker(action, settings, campaign, paths, provenance):
    manifest = paths.cache / run_manifest.RESEARCH_MANIFEST_NAME
    if action in ("retrieve", "consolidate"):
        payload = run_manifest._load_manifest(manifest, execution_context=CONTEXT)
        run_manifest._require_execution_context(payload, CONTEXT, provenance["commit"])
        if payload["campaign"]["sha256"] != campaign.sha256() or payload["paths"][
            "staged_cache_root"
        ] != str(paths.cache):
            raise ValueError("Worker campaign does not match its research manifest.")
    if action in ("validate", "budget"):
        destination = paths.validation if action == "validate" else paths.output
        execution = json.loads((destination / "research_execution.json").read_text())
        if (
            execution["git"] != provenance
            or execution["settings"] != settings
            or execution["paths"] != paths.to_mapping()
        ):
            raise ValueError("Worker execution differs from its reserved run identity.")
        if "advection_comparison" in settings["calculation"]:
            resolved, _ = resolve_calculation_settings(
                settings["calculation"], campaign.staging_spec.cube_mode
            )
            if execution.get("resolved_calculation") != resolved:
                raise ValueError(
                    "Worker comparison policy/environment differs from its reserved identity."
                )
    if (
        action == "budget"
        and "budget_request" in settings
        and execution.get("resolved_budget_request")
        != resolve_budget_request(settings, campaign)
    ):
        raise ValueError("Worker budget request differs from its reserved identity.")
    configure_worker_threads(action, settings)
    prepare_worker_scratch(paths, action, os.environ["PBS_JOBID"])
    if action == "consolidate":
        consolidate(paths.cache)
        return
    if action == "validate" and "acceptance" in settings:
        from scripts.validate_staging_acceptance import acceptance_dependencies

        acceptance_dependencies(settings, paths)
        with (paths.validation / "acceptance.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(paths.project / "scripts/validate_staging_acceptance.py"),
                    "--settings",
                    os.environ["EHB_FG_SETTINGS_FILE"],
                    "--output",
                    str(paths.validation),
                ],
                cwd=paths.project,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return
    if action == "validate":
        with (paths.validation / "pytest.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-W",
                    "error",
                    "-p",
                    "no:cacheprovider",
                ],
                cwd=paths.project,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return
    index = int(os.environ.get("PBS_ARRAY_INDEX", "0"))
    if not 0 <= index < campaign.task_count:
        raise ValueError("PBS task index is outside the campaign.")
    year = campaign.start_year + index
    start, end = campaign.time_window(year)
    common = _domain_args(campaign) + ["--time-start", start, "--time-end", end]
    if action == "retrieve":
        command = [
            sys.executable,
            str(paths.project / "scripts/staged_arco_retrieval.py"),
            *common,
            "--data-source",
            "arco_era5",
            "--staged-cache-root",
            str(year_shard_root(paths.cache, year)),
            "--cube-mode",
            campaign.staging_spec.cube_mode,
            "--pressure-coverage",
            campaign.staging_spec.pressure_coverage,
            "--stage-time-chunk",
            campaign.time_chunk,
            "--stage-attempt-timeout-seconds",
            str(campaign.attempt_timeout_seconds),
        ]
        subprocess.run(command, cwd=paths.project, check=True)
        finalize_year_shard(
            paths.cache,
            year,
            git_commit=provenance["commit"],
            pbs_job_id=os.environ["PBS_JOBID"],
            pbs_array_index=str(index),
        )
    else:
        run_manifest.verify_consolidation_dependency(
            manifest,
            campaign=campaign,
            staged_cache_root=paths.cache,
            git_commit=settings.get("input_producer_commit", provenance["commit"]),
            consolidation_job_id=settings["consolidation_job_id"],
            execution_context=CONTEXT,
        )
        # Revalidate the full immutable campaign and payloads before calculation.
        validate_consolidated_campaign(paths.cache)
        request = resolve_budget_request(settings, campaign)
        start, end = budget_time_window(request, year)
        common = _domain_args(campaign, budget_request=request) + [
            "--time-start",
            start,
            "--time-end",
            end,
        ]
        _, calculation_arguments = resolve_calculation_settings(
            settings["calculation"], campaign.staging_spec.cube_mode
        )
        command = [
            sys.executable,
            str(paths.project / "scripts/run_budget.py"),
            *common,
            "--data-source",
            "staged_arco_cache",
            "--staged-cache-root",
            str(paths.cache),
            "--output-root",
            str(paths.output / str(year)),
            "--write-netcdf",
            *calculation_arguments,
        ]
        subprocess.run(command, cwd=paths.project, check=True)


if __name__ == "__main__":
    main()
