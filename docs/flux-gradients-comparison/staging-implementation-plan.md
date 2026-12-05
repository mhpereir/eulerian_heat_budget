# Staging implementation plan: flux-cube and full-cube

Status: plan for review, 2026-12-04. No runtime changes have been implemented.
Inspected project commit: `423674eb69d4e02c9d6406c303bb12d9f99b9207`.
Runtime baseline: `c7c5e9f860516101533cf4173ee0a2f6f1412c19`.
Working branch: `project/flux-gradients-comparison`.

This is the primary implementation resource for agents working on the staging
changes. Read it with the [project scope](project-scope.md), the supporting
[retrieval investigation](data-retrieval-and-staging.md), and the
[deferred numerical questions](numerical-design-questions.md). This plan
supersedes the investigation's tentative full-volume-only acquisition proposal.

Existing function names below were checked against the inspected source.
Names marked **new** are proposed interfaces, not available functions. Refresh
the checkout and inspect the actual definitions before editing. Subsequent
changes to this plan must preserve the user's decisions in section 1.

## 1. Decisions and implementation scope

The user has specified:

1. Two selectable staging modes: `full-cube` and `flux-cube`.
2. Both modes retrieve `T2m`, `u10`, and `v10` alongside the core state.
3. Calculation settings, independently of retrieval, control whether those
   surface fields are used.
4. All Venus deployments and writable artifacts for this project use the
   separate `ehb-flux-gradients-comparison/` workspace.
5. Surface-value placement, derivative stencils, and treatment of partially
   atmospheric cells remain later numerical-design work.
6. Produce and review this detailed plan before making code changes.

The first implementation delivers staging, loading, provenance, isolated
execution configuration, and regression validation. It does not implement
gradient advection, change the face-flux algorithm, choose a new surface
reconstruction, or modify storage/compression quadrature. Enabling the existing
surface calculation gate exercises its inherited treatment, whose scientific
adequacy remains a separate question.

Proposed implementation defaults are explicit: new retrieval CLI calls default
to `flux-cube`; research launch settings always specify the mode. Both modes
use the same chosen pressure coverage. The recommended first comparison uses
all 37 native levels in both modes. Retain an explicit `integration` pressure
selection for reference comparisons; it is not a promise of adequate gradient
support. These defaults can be revised during plan review without changing
the six user decisions above.

## 2. Dataset contracts

### 2.1 Storage modes

| Property | `flux-cube` | `full-cube` |
| --- | --- | --- |
| `T`, `w`, `sp` | Full selected horizontal grid | Same grid and values |
| Horizontal pressure-level winds | Existing compact `u_wall` and `v_wall` stencils | Full `u` and `v` on the `T` grid |
| `T2m`, `u10`, `v10` | Full selected horizontal grid, including halo | Same grid and values |
| Canonical loaded winds | Sparse `u`/`v` with deliberate interior NaNs | Complete interior `u`/`v` |
| Existing face calculation | Supported | Supported through the same face routine |
| Future full horizontal gradient calculation | Reject for insufficient interior coverage | Eligible after its other support checks pass |

`cube_mode` controls horizontal wind storage. It does not select a budget
formulation, change pressure/time coverage, or activate surface variables.
Both modes retain raw source values, units, coordinate meaning, and original
pressure bounds. Do not cache `T'`, gradients, blended surface fields, or
underground donor replacements. The common mean and `T'` belong to calculation.

The surface fields remain `(time, lat, lon)` samples associated with source
columns. Their availability does not declare them to be finite-volume cell
averages, lateral-face values, or values exactly at `p_s`. Preserve their
source identities and 2 m/10 m height information. Do not add a pressure
coordinate or synthetic cell-center value to them during staging.

### 2.2 Compatibility and calculation gate

| Cache | Face budget, surface gate off | Face budget, surface gate on | Future full-gradient request |
| --- | --- | --- | --- |
| Existing v2 wall cache without surface fields | Read using legacy interpretation | Reject missing surface fields | Reject missing interior winds |
| New v3 `flux-cube` | Accept; extra fields remain unused | Accept using inherited surface treatment | Reject missing interior winds |
| New v3 `full-cube` | Accept | Accept using inherited surface treatment | Require complete fields and appropriate stencil support |

All new project writes use the v3 contract and include all three surface
fields. There is no new acquisition switch that excludes them. Legacy v2
reading remains supported; existing caches are not upgraded in place.
Creation of new research data must never modify a legacy cache.

Retain `run_budget.py --use-surface-variables` and
`--no-use-surface-variables` as calculation controls. Their default remains
off. The retrieval CLI must not present these as acquisition controls.
Remove them from its parser with a clear CLI migration note; the new retrieval
command always acquires the surface fields. Independent temperature/wind
calculation sensitivities are deferred, as is resolution of the currently
parsed but incompletely implemented `surface_variable_mode` semantics.
Remove that calculation-only mode option from the retrieval parser as well.
For the inherited surface-enabled calculation, use the explicit combination
`--use-surface-variables --surface-variable-mode combined`; retain its current
argument validation until the later numerical redesign.

### 2.3 Coverage policy

Introduce `pressure_coverage = native-all | integration`, independently of
`cube_mode`. `native-all` retains all source pressure levels; `integration`
retains the current overlap selection. Preserve full-source `p_start`, `p_end`,
and `p_mid` in both cases. The research pilot settings select `native-all`.
Changing the pressure policy requires a different acquisition identity.

**`integration` does not add a vertical halo.** It means zero extra levels
beyond the legacy cell-overlap selection. That selection uses original
pressure-cell bounds, so it can retain a center outside a requested pressure
interval when its cell intersects or touches the interval. This is not an
explicit one-level extension for derivatives.

The distinction was checked against the runtime source and small synthetic
profiles on 2026-12-05, at project commit `3d771ca`:

| Requested integration interval | Legacy staged levels (hPa) | Adjacent levels not retained |
| --- | --- | --- |
| Surface to 700 hPa | 1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700 | 650 above the top boundary |
| 850 to 700 hPa | 850, 825, 800, 775, 750, 700 | 875 below the bottom boundary and 650 above the top boundary |

`grid.determine_domain()` applies `margin_n` and `margin_n - 1` only to
latitude/longitude. `ds_domain` and `ds_halo` retain the same input `level`
coordinate. With an untrimmed 37-level input, both therefore contain all
37 levels; volume weights select the contributing pressure depths. With a
staged 12-level or 6-level input in the examples above, both retain only
those 12 or 6 levels. The halo constructor does not recover discarded levels.

`select_staging_vertical_extent()` performs the overlap selection, and
`cache._select_cached_coverage()` repeats it during loading. Deriving
`p_start`/`p_end` from the complete source coordinate preserves cell geometry,
but does not preserve the neighboring field values. For example, the retained
700 hPa cell still has bounds 675 and 725 hPa without retaining the 650 hPa
temperature sample. The inherited pressure-face flux selects `T` and `w`
directly at the requested boundary level; it does not require the extra
neighbor needed for a centered derivative at that level.

A future compact centered-gradient profile must request explicit stencil
support, for example one extra native level beyond each fixed-pressure
boundary where available. Keep that policy separate from the legacy
`integration` meaning, include it in acquisition identity and loading checks,
and give support outside the integration interval zero integration weight.
One extra level is not a guarantee of valid atmospheric donors near the
surface, or of support at the source-grid endpoints. Those boundary choices
remain deferred numerical work. `native-all` remains the first-pilot policy.

The initial horizontal support is the existing one-cell halo. Preserve the
resolved physical box and `margin_n`. Wider horizontal stencils, compact
derivative-specific pressure padding, and midpoint grids are later numerical
work. A support field must not enlarge the integration domain.

The retrieval time interval remains the actual acquired interval. Do not
silently relabel it as the budget output interval. For bounded pilots, supply
the desired derivative padding explicitly in `--time-start/--time-end` and
record the intended analysis interval in experiment metadata. Preserve the
existing non-overlapping daily/monthly tiles and combine them before any
future differencing.

Automatic seasonal/yearly halo acquisition is a separate follow-up, described
in the investigation. Until that follow-up implements core/support ownership
and validation, campaign season endpoints retain their current meaning and
must reject undeclared outside-season samples. Do not weaken those checks to
make a padded request pass. This keeps the first staging change independent
of the derivative choice.

## 3. Venus namespace and deployment contract

The user reports creating an empty `ehb-flux-gradients-comparison/` directory
on Venus. Its exact absolute location and resolved storage must be checked
before deployment; this planning work has not inspected or modified it.

```text
<EHB_FG_WORKSPACE_ROOT>/                 # ehb-flux-gradients-comparison/
  development/
    <editable-project-checkout>/
  production/
    <commit-specific-project-checkout>/
  campaign-data/
    staged-zarr/<region>/<cube-mode>/<campaign-id>/
      campaign.json
      research_run.json
      cache.sqlite
      consolidation.json
      shards/year=YYYY/
    run-budget/<region>/<cube-mode>/<run-id>/
    validation/<region>/<cube-mode>/<validation-id>/
    logs/<region>/<cube-mode>/<run-id>/
```

Here `production/` means an immutable execution checkout inside the research
workspace. Its source branch is `project/flux-gradients-comparison`; it does
not imply integration into `production_development_staged`.

Use new project-prefixed configuration:

| Setting | Meaning |
| --- | --- |
| `EHB_FG_WORKSPACE_ROOT` | Required, resolved project workspace; no fallback to the original project |
| `EHB_FG_DATA_ROOT` | Defaults to the new workspace's `campaign-data/` |
| `EHB_FG_SETTINGS_FILE` | Explicit project settings file |
| `EHB_FG_CUBE_MODE` | Explicit retrieval mode for a submitted campaign |
| `EHB_FG_CAMPAIGN_ID`, `EHB_FG_RUN_ID` | Immutable acquisition and calculation/log identities |
| `EHB_FG_PRESSURE_COVERAGE` | Explicit pressure policy, initially `native-all` |

Derive the cache, calculation, validation, and log paths from these values in
one place. In the initial adapter, `EHB_FG_DATA_ROOT` must resolve inside the
new workspace and outside its source checkout directories. A different
backing root requires a later explicit configuration decision. Pass resolved
paths explicitly to existing generic Python CLIs.
Do not source `schedulers/production_run_cli_settings.sh`, inherit its path
defaults, or use the old production submission wrappers for this project.
Old variables such as `EHB_WORKSPACE_ROOT`, `STAGED_CACHE_ROOT`,
`PRODUCTION_OUTPUT_DIR`, and `LOG_DIR` must not redirect project jobs. Build
an explicit allowlist for the PBS job environment instead of exporting the
submission shell wholesale.

Before creating directories, writing a manifest, or submitting a job:

- Resolve paths and existing symlink ancestors, using actual path ancestry
  rather than string prefixes. Require every writable artifact below the
  approved new data root, and code below the new workspace.
- Reject any path resolving into the existing `eulerian-heat-budget/` project
  or its data stores. Also reject a new data root that contains or overlaps
  those existing roots. At deployment preflight, identify those protected
  roots read-only and record their resolved locations in the project path
  configuration used by `validate_project_paths()`. Do not source their shell
  settings or link the new workspace to their live caches.
- Keep source checkouts and data roots separate. Reject traversal, mixed
  cube-mode/campaign paths, and output collisions with a different identity.
- Require a clean project checkout at the explicitly recorded commit, with
  the project branch/upstream and expected repository identity. Use separate
  commit-specific checkouts for overlapping jobs. The first adapter should
  use named deployment checkouts, matching the inherited verification model;
  supporting detached checkouts would need an explicit authority check and
  tests. Never change a checkout while one of its jobs is queued or running.
- Repeat path and commit verification in the worker job. Keep PBS output and
  temporary files inside the new namespace or a recorded job-specific scratch
  path with safe cleanup.

If storage capacity later requires a mount or symlink, approve and record a
distinct project-owned backing root before using it. Verify live capacity and
backup/retention needs then. No existing data is moved or adopted implicitly.
Reference inputs may be copied selectively into the new namespace with
provenance when authorized; they are not writable aliases of the old project.

Retain the original production preflight and defaults. The research route has
its own explicit execution context, manifests, paths, and branch checks.
Publication, deployment, transfer, and job submission remain future actions
to perform when requested, following the Venus and command-center workflows.

## 4. Interface design and function change ledger

Use small shared contracts rather than passing an expanding collection of
unrelated booleans. Proposed signatures below are guidance for the first
implementation; keep the responsibilities and serialized semantics fixed
unless a reviewed plan update records a better design.

### 4.1 Types, fields, and validation

| File | Existing function/type to modify | New function/type | Purpose |
| --- | --- | --- | --- |
| `src/specs.py` | Preserve `DomainRequest`, `DomainSpec`, and `SurfaceBehaviour` semantics | **new** `CubeMode`, frozen `StagingSpec`, frozen `InputRequirements` | `StagingSpec` owns storage mode and pressure coverage; `InputRequirements` describes the consumer's required winds, surface fields, and coverage. Numerical treatment stays in `SurfaceBehaviour`. |
| `src_arco/variables.py` | Retire the blanket `require_no_surface_variables()` calls from new staging/loading paths | **new** `ARCO_SURFACE_VAR_MAP`, `staging_variable_map()`, `stored_variable_names(cube_mode)` | One map supplies core plus all surface fields to both modes. Return mode-specific stored wind names. Keep benchmarks independent. |
| `src_arco/contracts.py` (new module) | None | **new** `normalize_staging_spec()`, `staging_identity()`, `read_tile_contract()`, `validate_tile_contract()`, `require_capabilities()` | Centralize v2/v3 interpretation, immutable normalized settings, declared versus actual field checks, and eligibility for consumer requests. |
| `src/validate.py` | Leave the face-compatible `validate_schema()` contract intact | **new** `validate_input_requirements()` | Require exact hourly/unique/aligned coordinates and finite values on the consumer's required support; permit deliberate missing interior winds only for face requests. Distinguish finite from atmospheric stencil coverage. |

`StagingSpec` has `cube_mode` and `pressure_coverage`; surface inventory is a
fixed property of the new schema, not a user-disableable field. Version names
and fingerprints belong to the shared contract, not repeated literals in each
writer. `InputRequirements` must support a full-wind requirement without
implementing a gradient budget in this phase. Its initial fields should
distinguish `winds = faces | full`, required surface fields, and
`pressure_view = integration | stored`. Exact-hourly validation is required
for these research requests. Future stencil-specific requirements need their
own explicit extension rather than an undocumented interpretation of `full`.

`read_tile_contract()` interprets legacy v2 as wall winds without surface
capability. Unknown versions or contradictory declarations fail clearly.
Validate the payload; trusting a `full-cube` attribute alone is insufficient.
Distinguish a complete storage layout from finite atmospheric coverage. Preserve
source NaNs and underground values with their masks; do not reject or alter a
raw value solely because its pressure center is underground. Consumer checks
must state which points their operator actually requires.

### 4.2 Spatial selection and reconstruction

| File | Modify existing functions | Add new functions | Purpose |
| --- | --- | --- | --- |
| `src_arco/selection.py` | `select_wall_only_tile()` | None | Preserve the exact existing `u_wall`/`v_wall` stencil selection; additionally retain the full horizontal `T2m`, `u10`, and `v10` fields for new v3 writes. |
| `src_arco/selection.py` | `select_staging_vertical_extent()` | **new** `select_staging_extent(ds, request, staging_spec)` | Make vertical support policy explicit; `integration` uses the old overlap selection, `native-all` preserves all levels. Both retain original bounds. Horizontal domain/halo semantics stay unchanged. |
| `src_arco/selection.py` | Preserve `wall_stencil_indices()` and sparse expansion helpers | **new** `select_full_cube_tile(ds, request)` | Retain canonical full `u`/`v` plus common fields on the same selected grid, without also storing duplicate wall winds. |
| `src_arco/selection.py` | `reconstruct_budget_dataset()` | **new** `reconstruct_full_cube_dataset()` | Dispatch from the validated tile contract; full cubes return complete winds, flux cubes use the existing sparse reconstruction. Both preserve surface fields and bounds. |
| `src_arco/selection.py` | `reconstruct_benchmark_dataset()`, `_add_wall_only_benchmark_variables()` as needed for dispatch | None unless required to share the existing benchmark selector | Keep optional benchmarks compatible with either wind layout. Benchmark wall arrays may remain compact; full wind storage does not imply new benchmark physics. |
| `src_arco/cache.py` | `build_arco_cache_tile()` | None | Accept `staging_spec`, select support once, and dispatch to the appropriate tile builder. |

No changes to `_adjust_surface_field()`, face averaging, derivative operators,
or occupancy weights belong in these builders. Preserve `T`, `w`, `sp`, and
surface values bitwise between modes built from the same decoded source.

### 4.3 Cache identity, catalog, writes, and lookup

| File | Modify existing functions/types | Add new functions | Purpose |
| --- | --- | --- | --- |
| `src_arco/cache.py` | `tile_id_for_request()`, `exact_tile_path()` | **new** `_tile_identity_payload()` with explicit legacy/new version handling | Include mode, pressure policy, fixed surface inventory, domain, actual acquired times, source, and benchmark inventory in new identities. Preserve legacy v2 hash semantics, including benchmark IDs. |
| `src_arco/cache.py` | `_TileRecord`, `_TileWriteMetadata`, `init_cache_root()`, `_register_tile()`, `_tile_record_from_row()`, `_tile_write_metadata()` | **new** `_read_catalog_version()` | Record and validate v3 contract metadata. Initialize only new-format write roots; read legacy catalogs without upgrading them. |
| `src_arco/cache.py` | `_connect()`, `load_cache_dataset()` | **new** `_connect_readonly()` | Reads must not call write initialization, create a missing catalog, or alter an old cache. Fail for missing roots and unsupported schemas. |
| `src_arco/cache.py` | `write_tile()`, `_create_temporary_tile_path()`, `_write_temporary_tile()`, `_commit_temporary_tile()` | None | Carry the same normalized staging contract through temporary creation, writing, validation, and atomic publication. |
| `src_arco/cache.py` | `exact_tile_exists()` | None | Skip only a tile with matching identity, contract, expected fields, and valid completion/integrity evidence; an existing pathname alone is insufficient. |
| `src_arco/cache.py` | `_candidate_tile_records()`, `_select_tile_records_for_request()`, `_select_time_mosaic_records()`, `cache_has_coverage()` | **new** `_record_capabilities_match()` | Apply consumer requirements to exact, covering, and mosaic lookups. Never supply sparse winds to a full-wind request. |
| `src_arco/cache.py` | `_select_cached_coverage()`, `_record_vertical_covers()`, `_record_benchmark_contract_matches()` | None | Select the consumer's explicit pressure view, distinguish legacy/new contracts, and retain benchmark compatibility. Face-only requests use the legacy integration selection; support requests retain the acquired levels. |
| `src_arco/cache.py` | `load_cache_dataset()` and `_validate_wall_coverage()` dispatch | **new** `_validate_full_cube_coverage()` | Validate dense winds and all surface fields on the required coordinates; retain existing wall-stencil checks for flux cubes. |
| `src_arco/cache.py` | `_combine_time_tiles()`, `_validate_non_time_coords_match()`, `_validate_time_overlap_compatible()` | None | Require compatible schema/mode/field/support contracts across a mosaic as well as matching coordinates and values. |

Use a new catalog schema for new campaign roots. Retain a versioned legacy
reader rather than running `ALTER TABLE` against existing data. Store explicit
`cache_schema`, `cube_mode`, and normalized staging metadata, alongside actual
coverage and inventory. Update `shard_artifacts.TILE_COLUMNS` by catalog version.
Keep a campaign homogeneous in cube mode and pressure policy.

Consumers may use a complete full cube for face calculations. Strict paired
mode tests select their specific cache roots; they must not silently substitute
one mode for another. Mixed-mode acquisition resume is invalid.

Record source metadata digests, observed valid ranges, and output checksums as
provenance. A changing global source metadata timestamp alone should not alter
a historical tile's acquisition identity; an explicit source-snapshot policy,
if later introduced, must define that behavior separately.

### 4.4 Retrieval CLI and child process lifecycle

| File | Modify existing functions | Add new functions | Purpose |
| --- | --- | --- | --- |
| `src/cli.py` | `build_arg_parser()` | Optional keyword `include_surface_controls=True` | Preserve calculation CLI behavior while allowing the retrieval parser to omit calculation-only surface switches. |
| `scripts/staged_arco_retrieval.py` | `parse_args()` | **new** `build_staging_spec_from_cli()` | Add `--cube-mode {flux-cube,full-cube}` and `--pressure-coverage {native-all,integration}`. Default the new retrieval interface to `flux-cube`/`native-all`; require explicit values in submitted settings. |
| `scripts/staged_arco_retrieval.py` | `main()` | None | Remove the blanket surface rejection and dependence on calculation `SurfaceBehaviour`; build one normalized staging contract and use it for skip checks and writes. |
| `scripts/staged_arco_retrieval.py` | `_stage_window_with_retry()`, `_run_stage_attempt_in_child()`, `_stage_attempt_worker()` | None | Pass the frozen staging specification through every retry, child argument, temporary write, and parent publication step. |
| `scripts/staged_arco_retrieval.py` | `_build_tile_from_arco()` | None | Request core plus all three surface variables, standardize without a global Dask graph, select the agreed grid, and build the requested cube. |
| `scripts/staged_arco_retrieval.py` | Preserve `_iter_time_windows()` and `_iter_chunked_time_windows()` semantics initially | None | Keep current acquisition intervals and non-overlapping tiles; do not introduce silent temporal halos. |

Keep `chunks=None` at the remote open, selection before materialization,
source/filesystem closure, bounded retries, and child termination/reaping.
The child writes a temporary store and sends compact metadata; the parent
publishes only after the child exits successfully. Do not send full cubes
through the multiprocessing pipe or remove existing timeout/cleanup guards.

Keep current chunk normalization initially and measure memory before larger
tiles. A bounded writer optimization is a separate justified change if the
first resource measurements show it is needed.

### 4.5 Loading and the existing calculation gate

| File | Modify existing functions | Add new functions | Purpose |
| --- | --- | --- | --- |
| `src/io.py` | `load_dataset()`, `_load_staged_arco_cache()` | None | Replace blanket surface rejection with capability checks based on the requested calculation. Pass requirements to cache lookup and preserve fields returned by either mode. |
| `src/io.py` | `_load_arco_era5()` | None | Reuse the shared surface map; online calculation loading may still request fields according to its calculation gate. The always-retrieve rule applies to the new staged acquisition. |
| `src/io.py` | `standardize_era5_dataset()` | None unless a small alignment helper is warranted | Preserve raw values, units, bounds, and declared support. Prevent late time selection from accidentally discarding explicitly acquired support when requested by a future consumer. |
| `scripts/run_budget.py` | `build_surface_behaviour_from_cli()` | None | Remove its additional blanket staged-surface rejection; retain the existing calculation flag/defaults and mode validation. Missing fields are rejected by capability validation instead. |
| `scripts/run_budget.py` | `main()` loading/validation boundary | **new** `build_input_requirements_from_cli()` | Express face-wind and surface-gate requirements, then validate them before any integrals. Full-gradient requirements are testable as a data contract without adding a gradient calculation. |
| `src/io.py` | `load_era5_merge_dataset()` only if the local pilot uses independently acquired surface files | **new** `require_exact_component_alignment()` | Reject mismatched component coordinates before an outer merge can introduce NaNs. Keep this conditional local-adapter work focused and tested. |

For the current face-only pipeline, return the legacy integration pressure
view even when the stored cube contains all 37 levels. This preserves its
geometry and reduction inputs. A consumer explicitly requesting derivative
support receives that support rather than the face-only crop; the future
gradient calculation will need separate support and integration views. The
stored cube mode must not choose the integration view implicitly.

Apart from removing the staged-input rejection, the existing
`build_surface_behaviour_from_cli()`, temperature-anomaly construction, and
face integration should not change numerically. When the
surface gate is off, the availability of additional fields must not change
storage, compression, face contributions, residuals, or the time coordinates.
When it is on, compare both storage modes against the existing full-input
surface-enabled calculation. That is a compatibility test, not a scientific
endorsement of the inherited surface reconstruction.

### 4.6 Campaigns, shard validation, and run provenance

| File | Modify existing functions/types | Add new functions | Purpose |
| --- | --- | --- | --- |
| `src_arco/campaign.py` | `Campaign.from_mapping()`, `to_mapping()`, `canonical_json()`, `sha256()`, `initialize_campaign()` | Add the normalized `StagingSpec` to new campaign versions | Read v1 without inventing surface capability; write new project campaigns with the two-mode/mandatory-surface contract. Preserve v1 normalization and hashes. |
| `scripts/staged_arco_campaign.py` | `_build_parser()`, `_campaign_from_args()`, `main()` | None | Expose and serialize mode/pressure choices for new campaigns; reject conflicting reinitialization of a root. |
| `scripts/staged_arco_run_manifest.py` | `_add_campaign_arguments()`, `_campaign_from_args()`, `_build_parser()`, `main()` | Research-context arguments | Avoid losing acquisition settings when building or verifying manifests. Production remains the explicit legacy/default context. |
| `src_arco/shard_artifacts.py` | `read_tile_rows()`, `build_shard_manifest()`, `manifest_file_map()`, `validate_completed_shard()` | Versioned column/manifest contracts | Check schema, mode, variable inventory, pressure coverage, file hashes, and provenance for the correct version. Preserve existing legacy verification. |
| `src_arco/consolidation.py` | `_validate_row_campaign()`, `validate_year_shard_content()`, `finalize_year_shard()`, `_create_combined_database()`, `consolidate()` | **new** `_validate_tile_fields()` | Require every tile/shard to match the campaign and actually contain usable required fields. Publish the corresponding catalog version. Retain exact declared hourly coverage, duplicate/conflict rejection, and common producer checks. |
| `src_arco/run_manifest.py` | `build_staged_run_manifest()`, `_load_manifest()`, `_identity()`, `prepare_staged_run_manifest()`, `record_staged_submission()`, `verify_consolidation_dependency()`, `_verify_retry()`, `verify_consolidation_retry()`, `record_consolidation_retry()`, `_manifest_lock()` | **new** `_require_research_git()`, `_require_execution_context()` | Record the research project, mode, paths, exact commit, settings hash, environment, and jobs. Dispatch explicit contexts while leaving `_require_production_git()` strict. |

Use `research_run.json` and its own lock filename for the new research
campaign. Preserve `production_run.json` and its behavior for existing
production. Path and filename selection must be supplied to all prepare,
load, record-submission, dependency, and retry paths; avoid a partial rename
that leaves shared functions writing to the old default name.

Keep acquisition campaign identity separate from numerical surface-use
settings. Switching the calculation gate creates a new calculation/run
identity and output directory, while reusing the same immutable acquired data.
Changing cube mode, pressure coverage, acquired period, or source creates a
new acquisition campaign/root. Do not add the calculation gate to the cache
key and cause needless retrieval of identical fields.

### 4.7 New project execution adapter

Place the project-specific adapter under
`schedulers/flux_gradients_comparison/`. Its future nested `AGENTS.md` and
README must state the research branch and isolated roots. Preserve the old
production scripts and their defaults.

| New file | New functions or entry points | Purpose |
| --- | --- | --- |
| `scripts/flux_gradients_project.py` | `resolve_project_paths()`, `validate_project_paths()`, `validate_project_checkout()`, `build_job_environment()`, `_build_parser()`, `main()` | Central, testable path/checkout preflight and an allowlisted job environment; no scientific calculations or scheduler side effects in the validation helpers. |
| `schedulers/flux_gradients_comparison/settings.sh` | Project-prefixed settings only | Require the new workspace, select mode/pressure policy, and define configurable resources. Do not source old production settings. |
| `schedulers/flux_gradients_comparison/submit_retrieval.sh` | Submission entry point | Preflight, create/verify the research manifest, submit yearly retrieval plus dependent consolidation, record both job IDs. Support a serial one-year canary. |
| `schedulers/flux_gradients_comparison/retrieve.pbs` | Retrieval worker | Verify exact commit/paths, activate `dev_env`, run existing generic retrieval and shard finalization CLIs with the new contract. |
| `schedulers/flux_gradients_comparison/consolidate.pbs` | Consolidation worker | Verify the same research identity and publish only the matching new campaign catalog. |
| `schedulers/flux_gradients_comparison/submit_budget.sh`, `budget.pbs` | Calculation submission/worker | Select the calculation surface gate explicitly, verify the recorded consolidation dependency, and write fresh calculation outputs under the new root. |
| `schedulers/flux_gradients_comparison/validate.pbs` | Bounded validation worker | Run selected regression/offline checks in the actual deployment environment, with resources and evidence recorded. |

Share the generic Python retrieval/cache/manifest implementation; do not copy
its logic into the new shell adapter. Require explicit resources, clean
commit verification, interpreter reporting, external logs, and no `#PBS -V`.
Submissions need command-center records. This plan does not submit or deploy.

## 5. Test matrix and acceptance

Add meaningful fixtures with nonzero interior winds, nonuniform temperature,
nonuniform pressure spacing, all three surface fields, and adjacent columns
with different surface pressure. The staging tests preserve raw values; they
do not choose the deferred numerical reconstruction.

| Test family | Required evidence |
| --- | --- |
| Modes and field maps | Both modes request all surface fields; full mode retains interior winds; flux mode stores the same wall stencils as the baseline; shared fields are identical. |
| Calculation gate | The same cached inputs work with the gate off/on; off preserves the reference result; on matches the existing surface-enabled full-input calculation. |
| Legacy compatibility | Known v2 fixtures load for face/gate-off requests with unchanged hashes and benchmark interpretation; surface/full-wind requirements fail clearly. |
| Identity and resume | Mode/pressure/source/time changes cannot reuse a wrong tile or campaign; missing surface variables or mislabeled dense winds prevent skipping and publication. |
| Offline round trip | Full and flux cubes survive write/read without source-network access; modes, bounds, dtype, coordinates, and values are preserved. |
| Geometry/support | `native-all` retains all levels; `integration` matches current overlap selection; neither changes the integration box or invents midpoint data. |
| Time and alignment | Exact hourly, ordered, unique samples; mismatched surface times/coordinates rejected; daily/monthly mosaics do not create seams or hide conflicts. |
| Failure lifecycle | Retry, timeout, child exit, source closure, temporary cleanup, and atomic publication remain correct in both modes. |
| Shards/manifests | Missing fields, mixed modes/contracts/producer commits, tampering, and incomplete years fail before publication; failed consolidation preserves the existing catalog. |
| Namespace isolation | Dirty/incorrect checkouts, old roots, old inherited variables, symlink escapes, sibling-prefix paths, data inside source, and cross-mode outputs fail before writes or `qsub`. |
| Production protection | Original production branch/path/manifest guards still reject the research branch; research context cannot be accepted as production provenance. |

Extend `test_arco_cache.py`, `test_io.py`, `test_run_budget.py`,
`test_staged_arco_shards.py`, and `test_staged_run_manifest.py` as appropriate.
Add focused `test_staging_contract.py` and `test_flux_gradients_project.py`
modules for the new contracts and path preflight. Prefer tests of observable
contracts to assertions tied to internal helper structure.

Use `dev_env`, warnings-as-errors Pytest, the full local suite, relevant CLI
help checks, and shell syntax checks for changed/new scripts. Address lint,
warning, and flaky failures under the repository instructions. A clean local
suite does not establish real-source or remote-runtime success.

When remote work is requested, first run a bounded canary inside the new
namespace. Verify the source field inventory, actual finite/atmospheric
coverage, hashes, units, sampling, and output references; measure memory,
disk, network, and elapsed time. Read metadata presence separately from actual
sample validation. Preserve rejected attempts and use new run identities.

## 6. Ordered implementation handoffs

1. **Contracts and fixtures:** add the new types, shared maps, v2/v3
   interpretation, and compatibility tests. Freeze a small legacy reference.
2. **Selection and offline cache:** implement both builders, readers, identity,
   read-only legacy lookup, and atomic write validation. Demonstrate exact
   shared fields and unchanged face results from matching integration views.
3. **Acquisition CLI/lifecycle:** propagate the contract through retries and
   child processes; test both modes without network. Document the removal of
   calculation-only flags from retrieval.
4. **Campaign/provenance:** version new campaigns/catalogs/shards and add an
   explicit research context. Prove legacy production contracts remain intact.
5. **Calculation loading gate:** permit new staged surface fields under the
   existing gate and reject insufficient legacy inputs before calculation.
6. **Isolated Venus adapter:** implement the new paths/preflight and scripts;
   test all forbidden-path and inherited-setting cases locally. Configure an
   actual remote root only after verifying it at deployment time.
7. **Bounded deployment validation, when requested:** publish/deploy a clean
   pinned commit, record jobs, run canaries, inspect artifacts and resources,
   then decide whether longer acquisition is justified.

Stages 1-6 implement this staging plan. Numerical issues NUM-01 through NUM-05
in the companion register and automatic campaign temporal halos are separate
follow-ups. Do not opportunistically implement them while changing retrieval.

For each handoff, record the exact branch/commit, tests, remaining limitations,
and paths actually used. Update this plan if function names or interface
decisions change so it remains usable by the next agent. The project branch
and worktree remain active for subsequent implementation and scientific work;
no merge into production or retirement follows automatically.
