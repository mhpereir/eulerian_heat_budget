# 2021 surface-to-700 hPa comparison

## Fixed experiment

Requested on 2026-12-12 after the atmospheric 500-300 hPa control. Use the
same PNW Bartusek footprint, margin one, hourly 2021 May-October samples and
NumPy Q method. Change the integration volume to surface pressure through
70000 Pa, with bottom overflow enabled to represent the complete surface
column. Compare legacy flux without surface proxies, legacy flux with its
combined surface treatment, and gradient advection with surface proxies and
its moving-boundary term. Storage, compression and geometry remain shared.

The input remains the accepted full-cube native-all campaign
`pnw-2021-mayoct-500-300-full-cube-native-20261205`, produced at
`e5824dc4af5463d20c0460823179b8c1e902ac04`. It retains all 37 pressure levels,
interior winds and T2m/u10/v10. Reusing this support does not rename, rewrite,
or reinterpret the acquisition campaign. The calculation uses the correction
introduced by `e579b01` and records its own immutable settings and source SHA.

## Execution adapter changes

In `scripts/flux_gradients_project.py`, add a validated optional `budget_request`
to distinguish calculation pressure boundaries and season from acquisition.
Resolve defaults from the campaign; retain its footprint, margin and years.
Permit changed vertical boundaries only with full-cube native-all support.
Reject unknown settings, inconsistent pressure bounds, invalid dates and time
windows outside acquisition. Keep retrieval and consolidation on their original
campaign arguments. Store the resolved calculation request in the execution
record and verify it again in the worker. Existing input-producer, checksum,
consolidation, clean-checkout and settings-hash checks remain mandatory.

Add offline regressions for request validation, preserved acquisition identity,
worker argument routing and reuse of a native-all atmospheric cache for a
surface calculation. Add the surface-700 annual artifact profile and document
the adapter settings. These changes affect orchestration and validation only;
the numerical operators and their geometry guards remain unchanged.

## Run and evaluation sequence

1. Pass local quality gates and the queued software suite at a clean pinned
   commit in the dedicated research workspace.
2. Run May 1-2 as a bounded real-data pilot: 48 input hours and 46 centered
   output hours. Require finite fields, valid surface geometry and the three
   comparison estimates. Preserve the pilot even if it fails.
3. After the pilot passes, run May 1 through October 31: 4416 input hours and
   4414 centered output hours. Request four CPUs and 64 GB, with a 24-hour
   walltime allowance. The earlier atmospheric run peaked at 33.21 GiB; the
   surface column has more occupied levels and requires additional headroom.
4. Validate provenance, exact hours, positive represented volume, finite terms,
   shared storage/compression and the boundary-volume tendency identity.
   Inspect missing-gradient and underground-donor diagnostics. If terrain
   reaches the 700 hPa top, retain the explicit rejection and report it; do not
   relax the guard or change the domain after seeing results.
5. Retrieve checksum-verified NetCDF, metadata, logs and figures. Inspect the
   original-resolution comparison and terrain figures. Report hourly rates
   as integrated terms times 3600 divided by the common occupied volume.

Report all three pairwise differences, their mean, RMS and maximum absolute
value, and difference RMS divided by the corresponding flux RMS. Report
horizontal/vertical components, the moving-boundary contribution, terrain-
affected volume and contribution proxies, and mass-closure diagnostics.
Retain unsmoothed whole-season statistics, without choosing event windows or
thresholds after inspection. There is no predeclared physical closure tolerance:
this is an exploratory operator comparison. Relative differences and terrain
proxies are not measured error bounds, and diabatic heating remains a residual.

The research branch, pinned checkouts, input cache and historical outputs remain
needed. Production integration and retirement are separate decisions.

## Local implementation validation

On 2026-12-12, `dev_env` passed all 437 tests with warnings treated as errors
in 188.04 seconds. Ruff, Ruff format, all three CLI help checks, syntax checks
for 19 tracked shell/PBS scripts and `git diff --check` passed. The added tests
cover independent calculation requests, preserved campaign identity, immutable
worker records, rejected invalid or unsupported requests, unchanged cache
catalog bytes and a complete surface-700 budget from an atmospheric native-all
cache. This is local software evidence; queued real-data validation remains
separate and is indexed by command-center task A7.
