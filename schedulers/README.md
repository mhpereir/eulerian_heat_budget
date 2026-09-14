# Venus Production Staged ARCO Workflow

Production code and production data have separate lifecycles on Venus. The
default workspace is:

```text
~/eulerian-heat-budget/
├── development/
│   └── <editable-git-checkout>/
├── production/
│   └── <commit-specific-git-checkout>/
└── campaign-data/
    ├── staged-zarr/
    │   └── <region>/<campaign-id>/
    ├── run-budget/
    │   └── <region>/<run-id>/
    └── logs/
        └── <region>/<run-id>/
```

`campaign-data` may be a symlink to backed-up project storage. It must never
point into a Git checkout. Every Venus production checkout must be
commit-specific, live below `~/eulerian-heat-budget/production/`, use the named
`production_development_staged` branch, and track
`origin/production_development_staged`. It must not change branch or commit
while any associated PBS job is queued or running. Development checkouts remain
independent and may be changed without affecting production.

Production ARCO staging uses one immutable campaign directory and one isolated
cache shard per year:

```text
campaign-data/staged-zarr/<region>/<campaign-id>/
├── campaign.json
├── production_run.json
├── cache.sqlite
├── consolidation.json
└── shards/year=YYYY/
    ├── cache.sqlite
    ├── shard-manifest.json
    ├── _SUCCESS.json
    └── tiles/
```

Each array task owns one `year=YYYY` directory. No retrieval task writes the
campaign-level SQLite database. A dependent consolidation job validates every
year and atomically publishes that database after all retrieval tasks succeed.

Before `qsub`, the submission wrapper atomically creates or validates
`production_run.json`. It records the normalized campaign settings and hash,
ARCO source, authoritative Git branch and commit, checkout and output paths,
Mamba environment, array shape, requested resources, and an appendable history
of retrieval and consolidation job IDs. Resubmission is accepted only when the
stored production identity is unchanged.

## Configure a campaign

Edit or override the values in `production_run_cli_settings.sh`:

- `CAMPAIGN_ID`
- `START_YEAR` and `END_YEAR`
- `RUN_START_MONTH_DAY` and `RUN_END_MONTH_DAY`
- `REGION` and `MARGIN_N`
- `ZG_TOP_PA`, `ZG_BOTTOM`, and optional `ZG_BOTTOM_PA`
- `ALLOW_BOTTOM_OVERFLOW`
- `ENABLE_BENCHMARK_VARIABLES`
- `EHB_WORKSPACE_ROOT` and `EHB_CAMPAIGN_DATA_ROOT`
- `EHB_STAGED_ZARR_ROOT`, `EHB_RUN_BUDGET_ROOT`, and `EHB_LOG_ROOT`
- `STAGED_CACHE_BASE_ROOT`
- `RUN_ID` and `PRODUCTION_OUTPUT_DIR`
- `RUN_BUDGET_WALLTIME` for the per-year calculation limit, defaulting to two
  hours
- `CONSOLIDATION_WALLTIME` for consolidation, defaulting to `12:00:00`

The default campaign cache root is
`${STAGED_CACHE_BASE_ROOT}/${CAMPAIGN_ID}`. A campaign ID is permanently bound
to its normalized `campaign.json`. Use a new campaign ID when any domain,
season, year, vertical-boundary, benchmark, chunking, or timeout setting
changes.

## Submit on Venus

Integrate and push every intended production change onto
`production_development_staged`, then create or fast-forward a clean,
commit-specific Venus checkout below `~/eulerian-heat-budget/production/`.
From that checkout:

```bash
PROJECT_ROOT=/home/USER/eulerian-heat-budget/production/eulerian_heat_budget-COMMIT \
  schedulers/submit_staged_arco_production.sh
```

The submission wrapper queries the live remote and requires all of these
conditions without an override:

- the checkout is below `${EHB_WORKSPACE_ROOT}/production/`;
- the named branch is exactly `production_development_staged`;
- its upstream is exactly `origin/production_development_staged`;
- the checkout is clean; and
- `HEAD` equals the live remote branch tip.

An otherwise valid feature commit ahead of `production_development_staged` is
intentionally rejected. Merge, validate, and push it to the authoritative
branch first. Google Batch and Alliance Slurm use their separate authoritative
branches and submission workflows; they do not bypass this Venus preflight.

After preflight, the wrapper submits:

1. the yearly retrieval array; and
2. `schedule_consolidate_staged_arco_cache.sh` with an `afterok`
   dependency on that array.

For a one-year campaign, Venus cannot accept a one-element PBS array. The
wrapper therefore disables embedded PBS directives and submits the retrieval
as an explicitly resourced serial job with logical task index zero. Multi-year
campaigns continue to use bounded arrays.

It prints both PBS job IDs. Record them with the campaign ID, Git commit, cache
root, log directory, and production configuration. The wrapper also records
both IDs in campaign-level `production_run.json`. It creates
`${LOG_DIR}` under `campaign-data/logs/<region>/<run-id>/` and passes it to
`qsub -o`, so PBS spool output and the scripts' detailed `tee` logs remain
outside the Git checkout and the submission shell's working directory.

The retrieval jobs and consolidation job activate
`${VENUS_MAMBA_ENV:-dev_env}`. Retrieval requests 8 GB per yearly task.
Consolidation requests 4 GB and reads manifests and Zarr metadata
sequentially.

## Validate staged-wall graph changes

Before a full-season validation of staged-wall reconstruction changes, submit
`schedule_staged_wall_graph_smoke.sh` from the clean candidate checkout. The
smoke requires `PROJECT_ROOT` and `EXPECTED_COMMIT`, activates `dev_env`, and
runs the focused Dask graph, reconstruction-equivalence, empty diagnostic-bin,
and artifact-validator tests with warnings treated as errors. It requests one
CPU, 4 GB, and 15 minutes, and accepts an external `LOG_DIR` for durable PBS
logs.

## Resume and consume

Resubmitting an unchanged campaign is safe. Existing exact tiles are skipped,
and completed shards must still pass checksum, coverage, campaign, and Git
validation. Incomplete shards remain isolated from the campaign catalog.

To retry only consolidation after retrieval has completed, use the same
campaign settings and the recorded retrieval job ID:

```bash
PROJECT_ROOT=/home/USER/eulerian-heat-budget/production/eulerian_heat_budget-COMMIT \
  CONSOLIDATION_ONLY=1 RETRIEVAL_JOB_ID='RETRIEVAL_ARRAY_ID[].venus' \
  CONSOLIDATION_WALLTIME=24:00:00 \
  schedulers/submit_staged_arco_production.sh
```

This submits no retrieval tasks and does not delete or rewrite yearly shards.
It retains `afterok` on the original retrieval job, which must still be known
to PBS (including successful job history). The full checksum, coverage, and
producer-provenance checks run again in the consolidation job. The original
manifest identity and submissions remain unchanged; an appended retry entry
records the new execution commit, paths, environment, resources, and job ID.
This permits a reviewed scheduler-only update without relabelling the shards'
producer commit. Verify scientific compatibility before retrying from a newer
production tip. Use a fresh `RUN_ID` for the retry logs and calculation outputs.
Queue calculation with `RUN_BUDGET_AFTEROK_JOB_ID` set to the new consolidation
ID, from that retry's production commit.

Do not start production heat-budget jobs until the consolidation job succeeds.
The calculation uses the campaign root:

```text
--data-source staged_arco_cache \
--staged-cache-root /path/to/<campaign-id>
```

The consolidated catalog points into the yearly shard directories. The
canonical staged dataset and heat-budget calculation are unchanged by the
storage layout.

Submit the heat-budget array through its wrapper so the commit, external data
paths, and PBS log destination are verified:

```bash
PROJECT_ROOT=/home/USER/eulerian-heat-budget/production/eulerian_heat_budget-COMMIT \
  schedulers/submit_run_budget_production.sh
```

To queue calculation while retrieval is still running, set
`RUN_BUDGET_AFTEROK_JOB_ID` to the consolidation job ID printed by the staging
wrapper, using the same campaign settings:

```bash
PROJECT_ROOT=/home/USER/eulerian-heat-budget/production/eulerian_heat_budget-COMMIT \
  RUN_BUDGET_AFTEROK_JOB_ID=CONSOLIDATION_JOB_ID \
  schedulers/submit_run_budget_production.sh
```

This opt-in path verifies that the dependency is a recorded consolidation job
in the staged `production_run.json`, with matching campaign configuration,
cache root, and production commit (the recorded execution commit for a
consolidation-only retry). It submits an `afterok` dependency for both
serial jobs and arrays. Without this option, submission still requires an
already consolidated cache. In either mode the calculation checks for the
consolidated catalog again at runtime before initializing output or computing.

The default result directory is
`campaign-data/run-budget/<region>/<run-id>/`.
Each yearly calculation explicitly requests the configured
`RUN_BUDGET_WALLTIME`; the default two-hour limit provides substantial
headroom over the observed runtimes of the established regional campaigns.
Resubmitting the same run is gap-safe: a year with an existing nonempty
`annual/heat_budget_<year>.nc` is skipped, while a missing or empty annual file
is recomputed. A one-year calculation is submitted as a serial PBS job for the
same reason as one-year retrieval.
