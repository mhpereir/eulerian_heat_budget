# Dual staging: implementation and local validation

Date: 2026-12-05.
Branch: `project/flux-gradients-comparison`.
Implementation commit: `b14920fe4c8c4367e8fc3abe96776afbe3eaa6aa`.
Pre-implementation project commit: `2be76b37dfab5a7c6bc46e6cbd11d183e3e4dfdf`.
Scientific runtime baseline: `c7c5e9f860516101533cf4173ee0a2f6f1412c19`.

For the subsequent Venus deployment and 2021 ERA5 acceptance, see the
[real-data acceptance results](era5-acceptance-results.md). The record below
describes the earlier local implementation gate.

The [implementation plan](staging-implementation-plan.md) is implemented for
local staging, loading, provenance, and the isolated research execution adapter.
The numerical face-flux operators remain unchanged. Gradient advection,
derivative stencils, new surface reconstruction, and real-data acceptance
remain subsequent work.

## Delivered behavior

| Area | Implemented contract |
| --- | --- |
| Acquisition | `flux-cube` stores compact lateral winds; `full-cube` stores interior u/v. Both acquire T, w, sp, T2m, u10 and v10. |
| Pressure support | Default `native-all` keeps all 37 ERA5 levels. `integration` retains the core plus one native neighbor on each side, bounded at 1000 and 1 hPa. Original pressure bounds and sp are preserved. |
| Consumer views | The face calculation uses the unpadded core. A support request retains acquired levels and records core indices. Full-wind requirements reject sparse caches. |
| Surface gate | Off by default, independently of acquisition. On requires available finite surface fields and the inherited `combined` treatment. |
| Compatibility | New cache/catalog v3 and campaign/shard v2; legacy cache v2 and campaign v1 remain readable without in-place upgrades. |
| Publication | Exact bounded hourly acquisition, actual inventory/bounds/coverage checks, payload hashes, normalized metadata comparison, atomic catalog initialization, and parent-only publication after successful child exit. |
| Provenance | Acquisition identity, source metadata digest, observed raw ranges, pressure support, surface source heights, checksums, and homogeneous campaign/shard contracts. |
| Research execution | Explicit project roots, named clean commit checks, mode-separated paths, settings digest, allowlisted PBS environment, research manifests, recorded dependencies, fresh calculation outputs and retained job scratch. |

The reconstruction functions are now `reconstruct_sparse_cube_dataset()` and
`reconstruct_full_cube_dataset()`. Retrieval no longer exposes calculation-only
surface switches. See the [adapter guide](../../schedulers/flux_gradients_comparison/README.md)
for the supported CLI and configuration.

## Validation evidence

All validation used the explicitly activated `dev_env` environment. The
interpreter and packages were checked live: Python 3.12.13, Pytest 9.1.1,
NumPy 2.3.5, xarray 2026.7.0, Zarr 3.2.1, and Ruff 0.16.5. `pip check`
reported no broken requirements. Repository dependency declarations were not
changed.

The complete suite passed **307 tests**, with warnings treated as errors, in
128.77 seconds:

```bash
python -m pytest -q -W error -p no:cacheprovider -o faulthandler_timeout=60
```

The tested implementation tree was then committed as the implementation commit
above. Subsequent changes in the documentation commit are documentation only.
These are local software/regression results, not an accepted atmospheric run.

Additional gates passed:

- Ruff checks and format checks on all 24 changed Python files.
- Shell syntax checks on all eight new shell/PBS files and the updated legacy
  graph-smoke script.
- Eleven CLI help checks covering calculation, retrieval, campaign setup and
  finalization, consolidation, research preflight, and manifest/dependency/retry
  operations.
- Pytest collection selected 12 cache smoke cases, including the renamed sparse
  reconstruction case. The old smoke selector no longer omits that case.
- `git diff --check`, documentation-link checks, and a source comparison showing
  no modifications to `src/budget.py`, `src/terms.py`, `src/grid.py`, or
  `src/weights.py`.

The new regression coverage includes both storage modes and pressure policies,
surface gate off/on, actual local Zarr round trips, unchanged face-budget
outputs against matching full-input references, zero volume contribution from
halo-only levels, retained overflow behavior, endpoint clipping, missing
interior support, missing/mislabeled fields, hourly sampling, legacy read-only
loading, altered catalog identities, concurrent catalog initialization,
checksums, child cleanup, homogeneous shards, and namespace/provenance failures.
Scheduler tests use simulated Git/PBS responses and do not submit jobs.

Local evidence is retained under the ignored directory
`tmp/flux-gradients-comparison/staging-validation-20261205/`, including the
final Pytest transcript, smoke collection, and a commit-pinned validation
record with checksums. The tracked document records the durable acceptance
summary without committing generated artifacts.

## Limits and next gate

Finite-value checks distinguish raw atmospheric completeness from future
stencil validity. Underground values remain unmodified. These checks do not
establish whether a gradient near the surface has valid donors, or whether
T2m/u10/v10 should be treated as cell or face values.

An obsolete surface-rejection test briefly entered the real retrieval path
after that rejection was removed. It was interrupted before tile publication
and replaced with parser coverage. The cache test harness now rejects
unmocked remote opens and real retrieval workers. No real ERA5 dataset or
Venus run was accepted or used as validation evidence.

The next stage is a bounded queued validation on Venus, followed by matched
ERA5 canaries in fresh `flux-cube` and `full-cube` campaign namespaces. Confirm
the actual remote roots and source inventory; verify hourly coverage, raw
fields, units, bounds, checksums and numerical comparisons; measure memory,
storage and elapsed time before increasing the acquisition window.

The project branch and checkout remain active for that work. There is no
production integration, push, deployment or retirement in this implementation.
