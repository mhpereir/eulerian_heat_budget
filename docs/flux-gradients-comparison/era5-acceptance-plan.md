# First ERA5 staging acceptance

## Fixed experiment

Use `pnw_bartusek` (40-60 N, 130-110 W), margin one, fixed 50000-30000 Pa,
no bottom overflow, and 2021-05-01 00:00 through 2021-10-31 23:00 UTC.
This is 4416 instantaneous hourly inputs and 4414 centered budget outputs.
Check that surface pressure exceeds 50000 Pa throughout the domain and wall
donors before describing this as an atmosphere-only experiment.

Acquire separate `flux-cube` and `full-cube` campaigns, using `native-all`
pressure coverage and monthly tiles. Both retrieve T2m/u10/v10; surface use
in the calculation is off. The inherited face budget uses its unpadded
500-300 hPa core in both modes. No gradient operator is introduced here.
Use the dedicated research workspace and immutable commit-specific checkouts.

## Reference and acceptance criteria

The existing legacy campaign `pnw-bartusek-500-300hpa-1940-2025-may-oct`
contains a 2021 shard produced by commit
`143b864d862987a0b19aa3e2279d1747fb9b57d0`, and a corresponding annual
budget in run `pnw-bartusek-500-300hpa-1940-2025-may-oct-143b864`.
Its numerical budget, terms, grid and weights modules are identical to the
research runtime baseline. Command-center records A1.3.13-R001/R002 still
have pending campaign-wide acceptance. Treat this as a comparison reference,
not an already accepted scientific result. Read it without modifying its
catalogs, data, manifests or earlier acceptance status.

Before accepting the new campaigns:

1. Require the complete warnings-as-errors suite on a Venus PBS worker,
   with the recorded clean commit and `dev_env` interpreter. Inspect logs
   and scheduler accounting separately from the test summary.
2. Independently verify the legacy 2021 manifest, success marker and payload
   checksums; verify six monthly tiles and exact 4416-hour coverage. Pin the
   reference campaign, shard and annual budget hashes in the new report.
3. Validate both new campaigns: contract/inventory, source and producer,
   hourly coverage, native pressure levels and original cell bounds,
   finite atmospheric values, finite surface fields, payload checksums,
   successful child completion, shard finalization and consolidation.
4. Require exact shared raw values and coordinate/bound equality between
   the new modes, and exact agreement of the new flux core with the legacy
   temperature, omega, surface pressure and wall-wind samples. Compare
   monthly blocks to bound memory and include every month boundary.
5. Require finite full-cube interior winds and independently check sampled
   raw interior u/v and surface fields against the ARCO source. Report the
   sampling extent; do not imply an exhaustive independent source audit.
6. Calculate the inherited face budget from both new caches and validate
   finite values, positive volumes, exact 4414-hour coverage, top/bottom
   flux presence, face sums, storage definitions and residual identities.
   Compare all common numerical outputs with the independently checked
   legacy annual output and with one another.
7. Use the existing artifact validator tolerances, fixed before retrieval:
   relative tolerance 1e-11 and absolute floor 1e-10, with its existing
   64-ULP volume-derivative allowance. Report exact equality separately
   from tolerance acceptance. Do not adjust tolerances after inspection.
8. Record requested and observed memory, CPU/wall time, tile sizes,
   scheduler IDs, configuration hashes, paths and checksums. Preserve
   failed attempts. Inspect generated figures if figures are produced.

A successful scheduler exit or algebraic residual identity alone does not
establish scientific closure. This gate establishes staging and inherited
face-budget equivalence; the flux-versus-gradient closure experiment and
surface reconstruction sensitivities remain later work.

## Provenance metadata comparison

The first audit completed the raw-data checks but stopped because derived
outputs inherited the newly recorded `ehb_source_variable` attribute. Legacy
outputs lack that attribute, and sparse/dense reconstruction propagates it
differently. All 29 numerical arrays were independently found exactly equal.

The research audit therefore explicitly separates this one source-lineage tag
from numerical and scientific metadata comparison. It validates tag values
against the ARCO variable inventory and reports each difference. Units,
coordinates, all other attributes, dtypes, variable inventories and the original
numerical tolerances remain strict. The general artifact validator remains
strict by default; this is an explicit research-only option. Reports distinguish
numeric-array identity from full metadata identity, and original artifacts and
the failed audit are retained. This correction changes no budget calculation
or acquisition data and does not increase numerical tolerances.
