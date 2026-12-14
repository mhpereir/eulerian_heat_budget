# Flux-gradient research execution

This adapter belongs to `project/flux-gradients-comparison`. Its Python
preflight and submission code is in `scripts/flux_gradients_project.py`.
The original production wrappers retain their branch and path guards.
Local tests use fake Git and PBS responses. Paired staging acceptance is
recorded in the [ERA5 acceptance results](../../docs/flux-gradients-comparison/era5-acceptance-results.md).
The new gradient calculation has separate local validation and still needs
queued ERA5 acceptance.

## Workspace and settings

Use the dedicated workspace created for this project:

```text
ehb-flux-gradients-comparison/
  development/<editable-checkout>/
  production/<named-commit-checkout>/
  settings/<immutable-settings>.json
  campaign-data/
    staged-zarr/<region>/<cube-mode>/<campaign-id>/
    run-budget/<region>/<cube-mode>/<run-id>/
    validation/<region>/<cube-mode>/<run-id>/
    logs/<region>/<cube-mode>/<run-id>/
```

Set `EHB_FG_WORKSPACE_ROOT`, `EHB_FG_PROJECT_ROOT`, `EHB_FG_SETTINGS_FILE`,
and `EHB_FG_MAMBA_ROOT` explicitly. `EHB_FG_DATA_ROOT` defaults to the new
workspace's `campaign-data/` and must resolve within that workspace.
`EHB_FG_MAMBA_ENV` defaults to `dev_env` and must agree with the JSON runtime
setting. Old production environment variables cannot redirect project jobs.

The settings file is JSON, not a shell file to source. `settings.sh` only
bootstraps the interpreter and the project-prefixed variables. Keep settings
inside the new workspace, use absolute resolved paths, and preserve each file
unchanged while jobs reference it. Worker jobs verify its SHA-256.

The following template uses placeholders requiring replacement. Use the
campaign CLI to create the canonical v2 `campaign` object, including its fixed
`data_contract`, rather than inventing field names. `region_label` is required
only when the campaign uses a bounding box instead of a named region.

```json
{
  "expected_commit": "REPLACE_WITH_FULL_PROJECT_COMMIT",
  "origin_url": "REPLACE_WITH_VERIFIED_ORIGIN_URL",
  "protected_roots": ["REPLACE_WITH_ORIGINAL_WORKSPACE", "REPLACE_WITH_ORIGINAL_DATA_ROOT"],
  "run_id": "native-full-canary-01",
  "region_label": "comparison",
  "campaign": {},
  "mamba_root": "REPLACE_WITH_MAMBA_ROOT",
  "mamba_environment": "dev_env",
  "max_parallel": 1,
  "resources": {
    "retrieval": {"select": "1:ncpus=2:mem=8gb", "walltime": "01:00:00"},
    "consolidation": {"select": "1:ncpus=1:mem=4gb", "walltime": "01:00:00"},
    "budget": {"select": "1:ncpus=2:mem=8gb", "walltime": "01:00:00"},
    "validation": {"select": "1:ncpus=2:mem=4gb", "walltime": "00:30:00"}
  },
  "calculation": {"use_surface_variables": false}
}
```

Resource values above are initial bounded canary examples, not measured
full-volume requirements. Record the resolved original workspace and its
actual data backing roots by read-only inspection before deploying. Preflight
rejects overlap, source/data nesting, traversal, symlink escapes, and mixed
mode/identity paths. The execution checkout must be clean, on the named
project branch, track its matching origin branch, and match the recorded
commit. Submission also verifies the live origin branch tip.

## Acquisition and calculation

New direct acquisition accepts:

```bash
python scripts/staged_arco_retrieval.py --help
python scripts/staged_arco_campaign.py init --help
```

Use `--cube-mode full-cube` or `--cube-mode flux-cube`, together with
`--pressure-coverage native-all` or `--pressure-coverage integration`.
Defaults are `flux-cube` and `native-all`. Research campaign JSON records both
choices explicitly. Both modes always acquire T2m, u10 and v10. Retrieval no
longer accepts `--use-surface-variables`, `--no-use-surface-variables`, or
`--surface-variable-mode`; these remain calculation controls.

`integration` acquires the core plus one native pressure neighbor on each
side, clipped at 1000 and 1 hPa. `native-all` retains all 37 levels. The face
budget receives the original core view in either case. New tiles require
explicit, exact hourly acquisition bounds. Automatic seasonal time padding remains deferred. The calculation retains
its centered hourly time stencil.

The calculation gate defaults off. Enable it with `--use-surface-variables
--surface-variable-mode combined`, or set `calculation.use_surface_variables`
to `true` in a fresh calculation settings file. This exercises the inherited
surface treatment. It does not resolve the later surface reconstruction
questions. Use a new run ID for every change in numerical settings; reuse the
unchanged acquisition campaign.

For the three-method comparison, use a full-cube campaign and replace that
legacy calculation object with:

```json
{
  "advection_comparison": "flux-gradient-surface",
  "vertical_gradient_method": "Q",
  "diagnostic_plots": true
}
```

Do not include `use_surface_variables` with this preset. It always evaluates
legacy surface off, legacy surface on, and surface-aware gradient Q, sharing
storage and compression. The default output aliases remain legacy surface off.
Use `advection_comparison: "flux-gradient"` for just legacy surface-off flux
and surface-aware gradient Q. The three-method preset remains unchanged.
For the full-column benchmark, use a fresh benchmark-enabled campaign with a
100 Pa top, surface-pressure bottom and overflow enabled. Follow the
[fixed 2021 plan](../../docs/flux-gradients-comparison/full-column-advection-2021-plan.md).
Gradient intermediates are evaluated in 168-output-hour batches with the
original neighboring time samples retained across boundaries.
Method I is rejected. Preflight resolves the per-method metadata and workers
verify it against the reserved execution identity, including the NumPy version.
Use fresh immutable settings and run IDs. This change deploys no code and
submits no jobs by itself.

See the [gradient validation record](../../docs/flux-gradients-comparison/gradient-advection-validation.md)
for numerical policies, local controls and comparison artifact profiles. New
profiles validate stored artifacts and identities; scientific closure requires
the separately declared real-data evaluation.

## Reuse native-all inputs for a different calculation volume

The optional top-level `budget_request` describes calculation boundaries and
season independently of the immutable `campaign` that produced the input:

```json
{
  "budget_request": {
    "zg_top_pa": 70000.0,
    "zg_bottom": "surface_pressure",
    "zg_bottom_pa": null,
    "allow_bottom_overflow": true,
    "start_month_day": "05-01",
    "end_month_day": "10-31"
  }
}
```

Omitted fields inherit the acquisition settings. The horizontal footprint,
margin and years always remain those of the input campaign. Changed pressure
bounds require `full-cube` with `native-all` support; the normal loader and
geometry checks still verify actual coverage in the worker. Dates must stay
within the acquired season. A two-day smoke may use `end_month_day: "05-02"`
in its own immutable settings and run ID. Retrieval and consolidation continue
to use only the original campaign, without changing its ID, hash or producer.

Budget execution records include `resolved_budget_request`; workers revalidate
it before calculation. The original consolidation dependency and full payload
checks remain mandatory. The surface-700 annual artifact profile is
`gradient-surface-700-2021`. See the
[surface experiment plan](../../docs/flux-gradients-comparison/gradient-advection-surface-700-2021-plan.md)
for the fixed evaluation sequence and scientific interpretation.

## Future submissions

Invoke the Venus and command-center workflows before deployment or submission.
Record each returned job ID immediately in the canonical command center.
From the named clean execution checkout, the entry points are:

```bash
python scripts/flux_gradients_project.py preflight
bash schedulers/flux_gradients_comparison/submit_validation.sh
bash schedulers/flux_gradients_comparison/submit_retrieval.sh
bash schedulers/flux_gradients_comparison/submit_budget.sh
```

Each entry point requires the explicit environment settings above. Use separate
run IDs and settings files for validation, retrieval, and each calculation.
Retrieval creates `campaign.json` and `research_run.json` before submission,
then records retrieval and dependent consolidation IDs. It submits one year
as a serial PBS job and multiple years as a bounded array. Consolidation uses
`afterok:<retrieval-parent-id>`. No wrapper uses `qsub -V`.

Budget submission requires `consolidation_job_id` in its settings file. It
checks that ID against the research manifest before submitting with an
`afterok` dependency, then verifies the catalog and all shards read-only in
the worker. Calculation and validation reserve fresh directories and record
`research_execution.json`; existing output/log identities are rejected.
Budget workers write one independent ad hoc output namespace per year.
Retrieval resume accepts only an identical acquisition and execution identity;
completed tile files must still match their checksums and actual contracts.

The generic `staged_arco_run_manifest.py` CLI also supports explicit
`--execution-context flux-gradients-comparison` for research dependency and
consolidation-retry operations. Preparation/retry requires
`--research-paths-json` and `--settings-sha256`. Production remains the default
context. A retry preserves the original producer and records its new execution
identity. The research submission wrapper does not yet offer a separate
consolidation-only convenience mode; use the generic validated provenance
interface when that operation is needed, under a reviewed scheduler workflow.

Workers require PBS, print commit/interpreter/host/job/path provenance, and
recheck the settings and checkout. PBS logs stay in the new namespace.
Workers set Dask's worker count from the role's recorded `ncpus` allocation,
both for in-process operations and child Python processes, and print the limit.
Threaded numerical libraries remain limited to one thread per Dask worker.
The worker reserves a job-specific scratch directory under its research logs
and records it before setting `TMPDIR`, `XDG_CACHE_HOME`, and `MPLCONFIGDIR`.
Scratch directories are retained with their attempts; cleanup is a separate action.

The next acceptance gate is a small queued validation job followed by matched,
bounded ERA5 retrievals in both modes. Validate actual field coverage, units,
hours, bounds, checksums, memory, disk and elapsed time before a larger run.
Scheduler success alone does not establish scientific closure.

## Real-data acceptance worker

A `submit_validation.sh` settings file may include an `acceptance` object
instead of requesting the ordinary test suite. This runs
`scripts/validate_staging_acceptance.py`, reserves fresh validation artifacts,
and adds `afterok` dependencies on both recorded budget jobs. It checks
legacy reference paths against the configured protected roots and reads them
without publishing catalogs or modifying their acceptance records.

The acceptance object requires `year`, `producer_commit`, `calculation_commit`,
`legacy_commit`, `flux-cube_cache`, `full-cube_cache`, `legacy_cache`,
`flux-cube_output`, `full-cube_output`, and `legacy_budget`. Output entries are
the research budget run roots containing `research_execution.json`; the
legacy budget entry is the annual NetCDF. This first profile is specifically
PNW Bartusek, May-October, fixed 500-300 hPa, native-all, with surface use off.
See the [fixed acceptance plan](../../docs/flux-gradients-comparison/era5-acceptance-plan.md).

Budget settings can explicitly pin `input_producer_commit` when calculations
use a later compatible code commit than retrieval. It must match the acquisition
manifest and recorded consolidation. Both commits remain recorded; this does
not relabel old inputs as newly produced. Budget workers explicitly request
NetCDF output, including when diagnostic plots are disabled.
