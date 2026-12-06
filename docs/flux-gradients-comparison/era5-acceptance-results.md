# ERA5 dual-staging acceptance: 2021 PNW, 500-300 hPa

Validation date: 2026-12-06. Branch: `project/flux-gradients-comparison`.

Acceptance audit `2594081.venus` passed. The paired `flux-cube` and
`full-cube` campaigns reproduce the inherited face-flux calculation exactly.
All 29 numerical output variables match exactly across both modes and the
independently checked legacy 2021 reference. The
[fixed acceptance plan](era5-acceptance-plan.md) governs this result.

This establishes acquisition, staging, loading and inherited face-budget
equivalence. It does not establish flux-versus-gradient closure: both budgets
still use the same face-flux operator. Gradient operators, surface reconstruction
and the compression/vertical-advection cancellation experiment remain later work.

## Coverage and numerical checks

- Region: `pnw_bartusek`, 40-60 N and 130-110 W, margin one; fixed pressure
  boundaries at 50000 and 30000 Pa, no bottom overflow.
- Inputs: six monthly tiles, May 1 00:00 through October 31 23:00 UTC, 2021;
  exactly 4416 instantaneous hourly samples, without gaps or duplicate hours.
- Outputs: exactly 4414 centered hourly samples, May 1 01:00 through
  October 31 22:00 UTC, 2021.
- Acquisition: all 37 native pressure levels, original pressure-cell bounds,
  and T2m/u10/v10 in both modes. Calculation uses the unpadded 500-300 hPa
  core with the surface-variable gate off. This run tests `native-all`;
  clipped `integration` coverage remains covered by software regression tests.
- Minimum surface pressure across every acquired horizontal point, including
  wall donors: **68470.9921875 Pa (684.709921875 hPa)**. The entire calculation
  layer and its adjacent 550 hPa support level are above the terrain.
- Every shared T, omega, sp, T2m, u10, v10 and wall-wind sample agrees exactly
  between the new modes. The new flux core matches all legacy raw T, omega,
  sp and wall-wind samples across all six months. Coordinates and original
  pressure bounds also match.
- Atmospheric full-cube interior winds and all acquired surface fields are
  finite. An independent ARCO check matches u/v at all 37 levels and each
  surface field at 50 N, 120 W, at the first hour of each month. This is
  222 samples per interior wind component and six per surface field; it is
  a sampled source check, not an exhaustive independent source comparison.
  Sampled source and staged units agree: K for T2m, `m s**-1` for winds.
- All three budgets pass finite-value, positive-volume, top/bottom flux,
  face-sum, storage and residual-identity checks. Numerical comparisons retain
  the predeclared relative tolerance 1e-11, absolute floor 1e-10 and existing
  64-ULP volume-derivative allowance. Actual differences in all 29 arrays are
  zero, including storage, advection, compression and the diabatic residual.

The residual identity is a consistency check. A residual defined from storage,
advection and compression cannot independently demonstrate physical closure.

## Metadata finding and audit correction

The first audit, PBS `2594074.venus`, finished all six months of raw-data and
source-sample checks, then failed on the attributes of `T_domain_avg`. The new
`ehb_source_variable` source-lineage tag propagates through xarray operations;
it is absent from legacy output and propagates differently from sparse and
full inputs. Independent local inspection found exact numerical equality.

Commit `67a3bf4` explicitly permits this one known lineage tag in the research
comparison, validates its values against the source inventory, and reports
every difference. The general artifact validator remains strict by default.
Units, other attributes, coordinates, inventories, dtypes and numerical
criteria remain unchanged. Regression tests reject changed units, coordinates,
numerical values and unknown lineage values. The retrieved data and calculated
budgets were not regenerated or modified for this correction.

| Comparison | Numerical arrays identical | Variables with lineage-tag differences |
| --- | --- | ---: |
| Flux-cube versus legacy | Yes, all 29 | 15 |
| Full-cube versus legacy | Yes, all 29 | 14 |
| Full-cube versus flux-cube | Yes, all 29 | 9 |

The NetCDF files are therefore numerically identical but not metadata-identical
or byte-identical. Both attempts and their logs remain preserved.

A separate inherited limitation was observed: some derived variables retain
weight attributes, for example `T_domain_avg` has `units="1"` and a fractional
volume-weight long name in all three outputs. This comparison preserves those
legacy attributes; it does not certify their physical meaning. Correct derived
variable units and descriptions in a focused export-metadata change before
using these files as self-describing scientific products. Numerical values and
the present staging-equivalence result are unaffected. The follow-up entrypoints
are `src/terms.py::compute_T_domain_average()` and final output assembly in
`src/budget.py::calculate_budget()`; assign explicit derived-variable metadata
and add assertions for physical units and descriptions.

## Execution and software validation

Both the local and Venus warnings-as-errors suites pass **322 tests** at
`67a3bf4`. Local elapsed test time was 105.35 seconds; Venus test time was
199.49 seconds. The worker log confirms the clean named commit and `dev_env`.
Ruff, format, CLI-help and diff checks pass for the audit correction. No shell
scripts changed in that correction; the preceding deployment passed its shell
syntax checks. Command-center tests pass all 15 cases with warnings as errors.

Manifest-listed payload sizes are 7,591,940,124 bytes (7.07 GiB) for flux-cube
and 14,765,485,345 bytes (13.75 GiB) for full-cube, a factor of 1.945. This
includes the surface fields in both modes. Full retrieval adds interior winds.
The timings below are individual concurrent runs, with recovered DNS failures,
and should not be treated as a controlled performance benchmark.

| Job | PBS ID | Exit | Requested CPUs / memory / walltime | Observed wall / CPU time | Peak memory (GiB) |
| --- | --- | ---: | --- | --- | ---: |
| Flux retrieval | `2594065.venus` | 0 | 2 / 24gb / 24:00:00 | 05:28:43 / 03:41:41 | 5.30 |
| Flux consolidation | `2594066.venus` | 0 | 1 / 8gb / 02:00:00 | 00:06:19 / 00:02:34 | 1.94 |
| Full retrieval | `2594067.venus` | 0 | 2 / 24gb / 24:00:00 | 05:26:28 / 03:49:18 | 7.88 |
| Full consolidation | `2594068.venus` | 0 | 1 / 8gb / 02:00:00 | 00:09:05 / 00:04:17 | 3.14 |
| Flux face budget | `2594072.venus` | 0 | 2 / 24gb / 02:00:00 | 00:19:15 / 00:19:13 | 4.46 |
| Full face budget | `2594073.venus` | 0 | 2 / 24gb / 02:00:00 | 00:18:59 / 00:21:09 | 4.41 |
| First audit (failed) | `2594074.venus` | 1 | 2 / 8gb / 04:00:00 | 00:17:23 / 00:11:22 | 3.50 |
| Corrected audit | `2594081.venus` | 0 | 2 / 8gb / 04:00:00 | 00:25:35 / 00:12:04 | 2.16 |
| Corrected Venus suite | `2594082.venus` | 0 | 2 / 8gb / 00:30:00 | 00:03:32 / 00:02:28 | 0.75 |

Transient DNS failures during retrieval recovered through the existing bounded
retry mechanism. Flux retrieval logged six high-level retries; full retrieval
logged one. Both finalized six tiles and passed payload checksums. Consolidation
and budget logs contain no warning or error signatures. The original audit
failure was the lineage metadata comparison, not an unresolved retrieval error.
The corrected audit also recovered two ARCO metadata-open DNS failures before
completing all six source probes and comparisons.
No diagnostic figures were requested or generated for these budget runs.

## Provenance and retained evidence

| Role | Clean source commit |
| --- | --- |
| Legacy 2021 reference producer | `143b864d862987a0b19aa3e2279d1747fb9b57d0` |
| New acquisition and consolidation | `e5824dc4af5463d20c0460823179b8c1e902ac04` |
| New budget calculation | `f54958a47c34b8abdd78a54e3591dcb9cc7de0fd` |
| Corrected acceptance audit and suite | `67a3bf4810119ca11568cd3f9b7ac0b3310b82df` |

The numerical budget, terms, grid and weights modules are unchanged from the
research baseline `c7c5e9f860516101533cf4173ee0a2f6f1412c19`. Acceptance binds
input producer and calculation commits separately. The legacy cache and annual
budget were read-only; the broader legacy campaign records remain unchanged.

All remote paths below are relative to the dedicated
`ehb-flux-gradients-comparison/` workspace:

- Clean deployments: `production/ehb-<full-source-commit>/`.
- Caches: `campaign-data/staged-zarr/pnw_bartusek/<mode>/pnw-2021-mayoct-500-300-<mode>-native-20261205/`.
- Budgets: `campaign-data/run-budget/pnw_bartusek/<mode>/pnw-2021-<mode>-budget-20261205-r02/2021/<job-id>/`.
- Accepted audit: `campaign-data/validation/pnw_bartusek/flux-cube/pnw-2021-paired-acceptance-20261206-r02/acceptance.json`.
- Failed audit: `campaign-data/validation/pnw_bartusek/flux-cube/pnw-2021-paired-acceptance-20261205-r01/`.
- Suite: `campaign-data/validation/pnw_bartusek/flux-cube/venus-suite-67a3bf4-20261206-r01/`.
- PBS logs: `campaign-data/logs/pnw_bartusek/<mode>/<run-id>/`.

The acceptance JSON pins all three campaign, shard-manifest and success-marker
hashes, the legacy calculation manifest and all NetCDF hashes. It records
per-month comparisons, source samples, budget checks and every lineage-tag
difference. Research execution records bind settings hashes, exact paths,
resources, dependencies, Git state and job IDs.

| Artifact | SHA256 |
| --- | --- |
| legacy budget | `fa2ec224aa86bc4eed91d233af5b4637db699cbe581c5d93e1e32315b2fe0498` |
| flux-cube budget | `0a5872b752eecac835259621f94edaba154ca2aa8e18ed23a2260834d16e071c` |
| full-cube budget | `c8e63ee1ac7ad96859c22de28da413baece8659da79d2f00cfbd6490a1e4deb3` |
| Corrected acceptance report | `295f543857b206e5dde5be2bb82fddcbdfee2f7dd4caa3a79064d02ba951e29f` |

Local copies, scheduler accounting, comparisons, manifests, logs and checksums
are retained under ignored
`tmp/flux-gradients-comparison/venus-validation-20261206/`.
Command-center task A5 and its individual run records index the evidence;
failed and cancelled attempts are retained.

The project branch and local checkout remain needed for gradient-operator and
surface-sensitivity work. This acceptance does not integrate the branch into
production or authorize retirement of branches, checkouts or data.
