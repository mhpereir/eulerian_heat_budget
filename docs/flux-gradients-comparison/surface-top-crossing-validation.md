# Surface-top crossing implementation and regression contract

Date: 2026-12-17. Research branch: `project/flux-gradients-comparison`.
This implements [NUM-05-D3](numerical-design-questions.md#num-05-d3-allow-surface-top-crossings-with-a-clipped-boundary-tendency).
The pre-change reference is `3ca3f98d9a35c54cdfd2634c866fb3c2e9feb52d`.
No existing ERA5 result or input is overwritten.

## Implemented behavior

`gradient_advection.compute_surface_boundary_motion()` clips the effective
boundary before applying the existing centered derivative:
$q_{s,b}=D_t\max(p_s,p_t)$. `compute_gradient_advection()` uses it for $B'$
and the boundary-volume tendency. The temperature factor remains
$T_s(t_i)-\overline T(t_i)$ even when the central column is empty. The complete
three-sample stencil determines crossing exposure. Physical $q_s$, surface
pressure slopes and kinematic surface omega are unchanged. The clipped
boundary derivative is also evaluated on the halo before selecting core
columns, retaining the original Dask reduction order when clipping is inactive.

The surface-domain geometry checks admit zero-depth columns while requiring
positive total volume at every supplied time, complete represented depth and
the clipped-volume tendency identity. Fixed slabs intersecting terrain and
actually truncated surface columns remain rejected. Shared storage,
compression, mean temperature and legacy face geometry are unchanged.

Both vertical kernels skip empty columns before validating atmospheric donors
or building a profile. Their vertical integrals and collision counts are zero;
unused surface-donor gap and native-omega estimates are NaN internally. Reduced
surface-omega diagnostics include only occupied columns. An entirely occupied
batch retains the original area-reduction order to preserve previous outputs.

The boundary policy is versioned independently from the unchanged Q operator:
`atmospheric_fixed_slab_or_clipped_top_surface_v2`. Run metadata records the
central-time T2m approximation and its warning. When terrain is well above the
fixed top in altitude, meaning substantially lower surface pressure, this
temperature can poorly represent gained/lost atmosphere during crossings.
Exposure is not a measured error bound; persistently empty columns give zero
boundary heat.

New hourly diagnostics are:

- `surface_top_empty_area` and `surface_top_empty_area_percent`;
- `surface_top_crossing_area` and `surface_top_crossing_area_percent`;
- signed `surface_top_crossing_boundary_term` and
  `surface_top_crossing_absolute_boundary_term`;
- `surface_top_pressure_deficit_max`, in Pa;
- `surface_omega_diagnostic_area`, in square metres.

`q_s_b` is an internal time/latitude/longitude field. Existing saved elementary
advection components and totals retain their names. Artifact validation requires
the new fields for policy v2, checks their units, area partitions, percentages,
heat-contribution bounds and temperature policy, and still accepts historical
policy-v1 artifacts.

The zero-flow analytic case also exposed an inherited Dask 0/0 warning in the
legacy mass-flux fraction. Its denominator is now masked when exactly zero.
The undefined result remains NaN; defined values retain the same arithmetic.

## Deterministic evidence

[tests/test_surface_top_crossing.py](../../tests/test_surface_top_crossing.py)
checks independently specified depth changes and heat integrals: entering and
leaving signs, nonzero $B'$ at an empty central sample, the chosen 10 K surface
anomaly, and a linear partial-column integral that requires physical surface
omega rather than the clipped tendency. It also covers equality at the top,
persistently empty columns, missing unused donors, scalar/block agreement,
chunk/time seams, rejection of zero total volume and corrupted artifact policy.
The fixed-slab and cap guards remain in the existing gradient tests. A chunked,
spatially varying pressure regression requires exact preservation of the
original halo-first boundary heat and volume integrals. It failed before the
operation-order correction and passes with it.

Four complete synthetic budgets were also evaluated with the actual pre-change
source and the candidate source. All existing numerical fields were exactly
equal: 118 for the fixed slab, 114 for terrain, 114 for overflow and 153 for the
full-column three-method case. New diagnostics and boundary-policy metadata are
additions. This is regression evidence, not independent physical closure.

Local quality gate after the halo-order correction: **535 tests passed** with
warnings treated as errors in 282.09 seconds, using dev_env (Python 3.12.13, NumPy 2.3.5, xarray 2026.7.0,
pytest 9.1.1). Ruff, format checking, pip dependency validation, all three CLI
help checks and syntax checks for 19 shell/PBS files passed.

## Matched ERA5 regression

Use the original `pnw-2021-mayoct-500-300-full-cube-native-20261205` input cache,
produced at `e5824dc4af5463d20c0460823179b8c1e902ac04`, with a separate budget
request for surface to 65000 Pa and bottom overflow enabled. Preserve all three
methods, Q and diagnostic plotting. Do not retrieve or relabel the inputs.

First compare May 1-2 against pilot `2594115.venus` at `94158b5`. After it passes,
compare May-October against annual `2594116.venus` at the same historical commit.
Require 46 and 4414 output hours respectively, all existing fields compared,
zero surface-top crossing/empty diagnostics, provenance and transfer checks,
artifact validation and visual inspection. Check exact equality first and report
any float64 roundoff separately. New metadata and diagnostic fields are expected
additions. Plot differences from intervening documented plotting fixes must be
distinguished from changes to the underlying budget arrays.

Command-center task A11 indexes the immutable settings, source, jobs and local
validation evidence. Passing the 650 hPa regression establishes preservation
where no top crossing occurs. A real surface-700 hPa experiment remains a
separate subsequent scientific evaluation.

### First real-data pilot and operation-order correction

Pilot `2594163.venus` at `cd5b9f9` passed artifact and transfer checks, but is
retained as an unaccepted regression attempt: 106 of 114 existing fields were
exact and eight boundary-derived fields differed by roundoff (at most
$2.202\times10^{-17}$ K/hour). Pointwise tendencies were unchanged; computing
the derivative after cropping to the core regrouped Dask's area reduction.
The halo-first correction preserves the previous operation order, with a
regression test that reproduces the original discrepancy. The exact-equality
gate was not relaxed for the corrected pilot: it passed before the full-season
rerun described below.

### Completed surface-650 hPa regression

The corrected scientific source is `68cbb5634666d7fedc6f43aa774487db90b77173`.
Both runs used its clean, commit-pinned VENUS checkout and the unchanged
historical input cache. Results were retrieved into a new campaign namespace;
the original runs and the unaccepted first pilot remain preserved.

| Comparison against historical `94158b5` | Corrected pilot | May-October 2021 |
| --- | --- | --- |
| PBS job | `2594164.venus` | `2594165.venus` |
| Command-center run | `A11-R002` | `A11-R003` |
| Hourly outputs | 46 | 4414 |
| Existing fields exactly equal | 114/114 | 99/114 |
| Maximum heat-budget difference | 0 K/hour | 0 K/hour |
| Wall time | 00:04:26 | 00:59:46 |
| Peak memory | 2.893 GiB | 21.871 GiB |

All heat-budget terms, all 27 legacy reference fields and both boundary-volume
diagnostics are **exactly equal** throughout the full season. This includes
storage, compression, both legacy flux estimates, the elementary gradient
advection components, $B'$ and the diabatic residuals.

The full-season strict all-field equality target was not met. Seven volume
diagnostics, their seven percentages and one surface-omega diagnostic differ
by float64 roundoff. The maximum percentage difference is
$3.126388037344441\times10^{-13}$ percentage points; the maximum difference
relative to a field's maximum is $3.857874783895284\times10^{-15}$. These are
within the existing 64-machine-epsilon bound. The surface-omega diagnostic
differs by at most $2.0816681711721685\times10^{-17}$ Pa/s. Acceptance uses the
previously authorized documented roundoff allowance, and no heat-budget term
requires that allowance. The prepared strict target and original comparison
report are retained without rewriting these fields as exact.

Every new surface-top empty/crossing exposure, pressure-deficit and
crossing-heat diagnostic is zero at 650 hPa. The surface-omega diagnostic area
equals the occupied footprint. Exact time coverage, coordinates, dimensions,
dtypes, finite-value placement, units, component identities, provenance,
artifact checks and remote/local file hashes passed. Both jobs finished F/0
with no logged warning or error.

Eleven of twelve PNGs are byte-identical to the respective historical output.
The sole differing image is the mass-residual normalization plot, reflecting
the earlier `dd838e8` plotting fix. The main advection comparison, terrain
exposure and mass-residual plots passed inspection at their saved resolution.

The [seasonal validation report](../../results/flux-gradients-comparison/20261217T222634Z_surface650_crossing_regression_68cbb56/annual/REGRESSION-VALIDATION.md)
links the numerical comparison, per-field roundoff assessment, transfer hashes,
artifact checks, scheduler record and visual review. These generated evidence
files remain outside Git. The 535-test local quality gate above applies to the
scientific source; subsequent documentation commits do not change that source.

This establishes preservation for surface-650 hPa, where clipping is inactive.
A real surface-700 hPa crossing run remains unvalidated. The research branch
and its checkouts remain active for that work; no production integration or
retirement is included.
