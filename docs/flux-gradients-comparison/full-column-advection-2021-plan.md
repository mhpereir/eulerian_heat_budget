# 2021 full-atmosphere advection benchmark experiment

Decision date: 2026-12-14. Branch: `project/flux-gradients-comparison`.
Command-center task: A8. This fixes the experiment before its results exist.

## Scope and controls

Use PNW Bartusek, 2021 May 1 00 UTC through October 31 23 UTC, with the
material surface as the lower boundary and 1 hPa as the fixed upper boundary.
Keep all 37 ERA5 pressure levels, the existing horizontal footprint and halo,
and uncapped bottom overflow. The centered budget must contain 4414 hourly
outputs, May 1 01 UTC through October 31 22 UTC.

Compare legacy face flux without surface correction, $A_{F0}$, and the
surface-aware Q estimate, $A_G=G_h+G_v+B'$. Retain the existing Q derivative,
surface proxies, kinematic surface omega, and horizontal terrain indicators.
Storage, compression, mean temperature and pressure volume remain common.
Neither method is designated truth. The earlier surface-650 hPa discrepancy
is approximately 12.23% of the legacy flux RMS; that statistic does not itself
identify an error in either method. The surface-flux sensitivity is omitted
from this experiment by explicit user decision, while the old three-method
preset remains available for reproducing earlier runs.

## Benchmark and boundary alignment

Follow the [existing benchmark strategy](../full-column-benchmarking-strategy.md).
Let $H_E$ and $M_E$ be the inward ERA5 wall-integrated full-temperature and
mass transports, converted to pressure-volume units. Use the calculation's
same instantaneous mean in $A_E=H_E-\overline T M_E$.

This is a lateral benchmark. Our finite-pressure column also has an open
1 hPa face with legacy contribution $F_t$. Retain both equivalent comparisons:

$$
A_{F0}-F_t\quad\hbox{and}\quad A_G-F_t
\quad\hbox{versus}\quad A_E,
$$

$$
A_{F0}\quad\hbox{and}\quad A_G
\quad\hbox{versus}\quad A_E+F_t.
$$

Subtracting the common top contribution from $A_G$ is diagnostic boundary
alignment, not an independently measured horizontal gradient contribution.
It is not $G_h$. No continuity correction is imposed on either method.
The ERA5 vertically integrated transports include the unresolved model-top
cap above 1 hPa. Adding $F_t$ aligns open faces but does not remove that cap's
lateral transport. Plot $F_t$ explicitly and retain this limitation in output
metadata. Do not infer truth or physical closure solely from correlation.

Use common K/h normalization $3600/\mathcal V(t)$. Report bias, difference
RMS, maximum absolute difference, correlation and RMS-relative difference
for each method versus the aligned benchmark. Relative differences use the
aligned benchmark RMS, not the flux RMS used in the earlier method comparison.
Keep the direct flux-gradient difference and its normalization separately.

## Function changes and validation

| Location | Change and purpose |
| --- | --- |
| `src/specs.py`, `src/cli.py` | Add `flux-gradient` preset for F0 and surface-aware Q; preserve `flux-gradient-surface`. |
| `src/gradient_advection.py` | Compute the optional surface-flux method only for its preset, record selected methods and identity-defect reference. Evaluate gradient outputs in bounded time batches, retaining both time-stencil neighbors and the same common context. |
| `src/advection_benchmark.py` | Explicit top/lateral alignment, stored benchmark differences and transparent common-unit summary metrics. |
| `src/budget.py`, `src/plot_diagnostics.py` | Connect benchmark comparisons and add both methods to benchmark plots. Correct mass-residual normalization to use gross face transport at each hour. |
| `scripts/validate_budget_artifacts.py` | Validate both presets and new full-column artifact identities and provenance; retain old profiles. |
| `tests/test_full_column_advection.py` | Analytic top/sign alignment, constant-temperature full-column limit, finite-pressure top coverage, time-batch invariance, missing-output rejection, per-hour mass normalization and plot controls. |

The identity-defect diagnostic uses the selected flux reference: surface-flux
for the old three-method preset and F0 for the new two-method preset. Its
reference must be stored explicitly. No method is modified to close an identity.
Time batches are an execution detail: they cannot trim additional hours,
change the global anomaly reference or discard endpoint stencil information.

The corrected mass plot uses
$|M_{in}(t)-d\mathcal V/dt|/\sum_f |M_f(t)|$, with only signed face fluxes in
the denominator. It is NaN for zero gross transport. Existing stored mass
and heat-budget arrays are unchanged; the legacy net-transport fraction is
not silently redefined.

## Acquisition and execution gates

The accepted native-all cache has no benchmark fields. Create a fresh full-cube
campaign with `include_benchmark_variables=true`; do not modify or relabel the
old campaign. Acquire the four existing heat/mass component fluxes and the four
existing column diagnostics alongside the full state and surface variables.
Use only the dedicated research workspace and new immutable settings/run IDs.

1. Run deterministic controls, full warnings-as-errors suite, Ruff/format,
   CLI and shell checks in `dev_env`; commit and push a clean source revision.
2. Deploy that revision in a new named checkout, run the queued software gate,
   and retrieve/consolidate the new six-month campaign with payload validation.
3. Run May 1-2 as a bounded full-column pilot: 48 inputs and 46 centered outputs.
   Check provenance, complete fields/levels, units, finite terms, shared-volume
   identities, absent missing-gradient volume, and figures. Measure resources.
4. Run the unchanged May-October experiment after the pilot passes. Retain all
   attempts and inspect the annual outputs independently of PBS success.
5. Retrieve checksummed outputs and original-resolution plots; report whole-season
   and monthly comparisons without setting a post-hoc scientific acceptance limit.

Source changes and software acceptance do not imply that either scientific
method is closer to truth. Integration into production and branch retirement
remain separate decisions.

## Local implementation verification

The 2026-12-14 local `dev_env` suite passed 444 tests with warnings treated
as errors. Final plot/profile refinements also passed the focused full-column
and artifact-validator tests. Repository-wide Ruff and format checks passed
for 84 files, all 19 tracked shell scripts passed syntax checks, and five
CLI help entry points passed. The new benchmark figure was inspected at its
original resolution; its scatter panels share limits and readable tick spacing.

A sandboxed preliminary run was interrupted after 51 passing tests when the
Zarr event loop stalled. The complete suite succeeded outside that isolation.
Ancillary pre-existing lint issues were resolved in a separate commit; saved
notebook outputs remain unchanged. These are software checks, not ERA5
scientific acceptance. Queued and real-data evidence belongs to A8 run records
and the ignored experiment result directory.
