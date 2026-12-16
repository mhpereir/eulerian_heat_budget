# Gradient-advection performance implementation and test plan

Date: 2026-12-16. Status: implementation contract, completed locally.
See the [validation record](gradient-advection-performance-validation.md) for
evidence and the remaining matched ERA5 acceptance step.
Branch: `project/flux-gradients-comparison`.
Pinned scalar baseline: `dd838e83cfdce457f1a36992c27b9bfb95cf2ad9`.

Read the [performance design](gradient-advection-performance-design.md) first.
It owns the goals, scope and architecture. The
[original numerical plan](gradient-advection-implementation-plan.md) and
[validation record](gradient-advection-validation.md) own the Q method and
surface assumptions. This document defines the proposed function changes,
comparison policy and implementation sequence for an engineer or agent.

Names marked **new** identify additions relative to the baseline commit. The
ledger and test targets remain the implementation contract; completed evidence
is kept in the separate validation record.

## 1. Implementation boundaries

Implement in the EHB research worktree, not in the independent ISCA-EHB repo.
Verify the branch and live source state before editing. The documentation
baseline is clean `dd838e8`; preserve any later user changes and do not reset
the branch to that commit.

Use the existing local `dev_env`. Keep input caches, accepted results and the
legacy default calculation unchanged. No new runtime dependency or public
kernel-selection CLI is required. Retain the scalar implementation for tests
and benchmark comparisons; normal gradient runs will use the validated block
implementation after the switch.

### 1.1 Current call chain

1. `budget.calculate_budget()` builds the common context and calculates the
   legacy budget and optional ERA5 benchmark.
2. `gradient_advection.assemble_advection_comparison()` calls
   `compute_gradient_advection_batched()`.
3. Each batch calls `compute_gradient_advection()`, which establishes geometry,
   surface state, kinematic omega and horizontal integrands.
4. `_vertical_integrands()` uses `apply_ufunc(vectorize=True)` to call
   `surface_reconstruction.vertical_column_integrands()` per column.
5. That scalar kernel builds a profile, calls `vertical_point_gradient()` for
   temperature and omega, then loops through the core cells.
6. The existing gradient assembly integrates the returned arrays and records
   diagnostic reductions, residuals and comparison terms.

Replace step 4 and the execution behind step 5. Keep the surrounding science
and reductions intact in the first pass.

## 2. Function change ledger

### 2.1 Pressure layout and block calculation

All functions in this table belong in
[`src/surface_reconstruction.py`](../../src/surface_reconstruction.py).

| Function or type | Action | Purpose and required behavior |
| --- | --- | --- |
| `build_surface_state()` | Retain | Preserve proxies, surface-pressure assignment and finite-input checks. |
| `build_atmospheric_profile()` | Retain as scalar reference | Preserve atmospheric selection, collision handling, appended surface anchor and independent native-omega diagnostic. |
| `partial_cell_quadrature()` | Retain as scalar reference | Preserve knot splitting and two Gauss nodes per segment. |
| `evaluate_atmospheric_state()` | Retain as scalar reference | Preserve piecewise-linear evaluation and no-extrapolation failure. |
| `vertical_column_integrands()` | Retain as scalar reference | Keep its twelve-return-value contract and numerical operations for differential tests. Do not rewrite it to call the optimized helpers. |
| `_VerticalPressureLayout` | **New**, immutable internal type | Store sorted support pressure, the source permutation, core/support indices, nominal bounds and per-prefix stencil metadata. Store no column state. |
| `_prepare_vertical_layout(p, core_p, nominal_top, nominal_bottom)` | **New** | Build the small layout once from the supplied coordinate vectors. Preserve core order and exact pressure matches; represent absent matches explicitly so the scalar reconstruction branch remains available. Precompute donor indices, stencil type/order, minimum separation and spacing ratio for each usable prefix of at least two donors. |
| `_classify_vertical_columns(layout, theta, omega, top, bottom, sp, *, surface, separation_pa)` | **New** | Validate the tile's atmospheric samples; return native/usable donor counts and occupied/full-native/reconstructed masks. Keep atmospheric and usable counts distinct. |
| `_fill_native_integrands(layout, theta, omega, usable_count, full_native, out)` | **New** | Group columns by usable count, evaluate the two Q derivatives along the pressure axis and fill native-cell results and metadata. Never include the appended surface anchor in these derivatives. |
| `_fill_reconstructed_integrands(layout, theta, omega, top, bottom, sp, theta_s, omega_s, usable_count, reconstructed, out, *, surface)` | **New** | Batch only reconstructed cell-column pairs. Reproduce profile segments, Gauss evaluation, normalized cell integrands and reconstruction metadata without per-cell Python callbacks. |
| `vertical_block_integrands(theta, omega, top, bottom, sp, theta_s, omega_s, *, layout, surface, separation_pa, tile_columns=4096)` | **New** | Broadcast outer dimensions, process bounded working tiles, calculate the scalar-per-column diagnostics and return the same twelve outputs in the same order. |

`out` in the filling helpers denotes the tile's preallocated buffers in the
existing return order. Internal boolean/index arrays may use appropriate dtypes;
the externally returned arrays remain float64, including diagnostic codes.

Pressure coordinates are sorted once, rather than assuming input storage order.
The baseline scalar kernel sorts its pressure inputs. Preserve that behavior
for valid permutations and keep support-to-core mapping independent of order.
Use the same numerical-coincidence checks as Q for each used donor prefix;
do not accidentally apply the spacing scale of the deepest support level to
a different, truncated atmospheric prefix.

### 2.2 Xarray adapter and metadata

Changes belong in
[`src/gradient_advection.py`](../../src/gradient_advection.py).

| Function | Action | Required change |
| --- | --- | --- |
| `_vertical_integrands()` | Modify | Build the static layout from support/core pressure and nominal bounds. Pass the seven varying arrays to the new block function through `apply_ufunc(vectorize=False)`. Preserve chunk unification, exact joins, float64 outputs and the existing output-name mapping. |
| `comparison_metadata()` | Modify | Add `vertical_execution_kernel="numpy_block_v1"` and `vertical_working_tile_columns=4096`. Retain `advection_comparison_version="Q-v1"`, `vertical_derivative_backend="numpy.gradient"` and all existing numerical-policy attributes. |
| `compute_gradient_advection()` | Retain science | Consume the same twelve arrays. Preserve every integral, diagnostic reduction and failure condition. Add no correction term. |
| `compute_gradient_advection_batched()` | Retain batching | Keep 168 output hours per batch, exact endpoint selection, `.compute()` boundaries and time concatenation. Exercise the new kernel through this function in regression tests. |
| `assemble_advection_comparison()` | Retain | Preserve both comparison presets, the unchanged legacy reference projection, residual identities and benchmark alignment. |
| `register_comparison_units()` | Retain | Keep the saved variable inventory and unit definitions. Execution metadata belongs in attributes. |

Use one shared internal constant for the production tile size so the kernel
default, adapter and metadata cannot drift. Tests may call the low-level block
function with smaller tile sizes. Production selection remains fixed at 4,096;
no new user setting or scheduler knob is introduced.

### 2.3 Interfaces that should not need source edits

- [`src/derivatives.py`](../../src/derivatives.py): retain
  `vertical_point_gradient()` as the scalar reference. The block native helper
  uses `numpy.gradient(..., axis=-1, edge_order=2)` for three or more donors and
  the existing edge-order-1 fallback for exactly two. Keep horizontal operators.
- [`src/budget.py`](../../src/budget.py): retain context construction, legacy
  calculations, integration order and benchmark assembly in this first pass.
- [`src/terms.py`](../../src/terms.py): retain both legacy face treatments,
  including `_adjust_surface_field()` and `calculate_face_advection()`.
- [`src/run_outputs.py`](../../src/run_outputs.py):
  `_record_comparison_settings()` already calls `comparison_metadata()`.
  Confirm the new execution keys flow through it; do not duplicate the values.
- [`scripts/validate_budget_artifacts.py`](../../scripts/validate_budget_artifacts.py):
  keep existing artifact and strict legacy-reference checks. `validate_run()`
  already compares recorded comparison settings with NetCDF attributes. Add
  tests for the new metadata rather than weakening these checks.
- Acquisition, cache layout, public specs, CLI presets, environment declarations,
  plotting formulas and production scheduler scripts remain outside this change.

## 3. Block input/output and execution contract

### 3.1 Array shape contract

Let `B` denote broadcast-compatible outer dimensions, `S` the support-pressure
length and `L` the core-pressure length.

| Input | Shape | Meaning |
| --- | --- | --- |
| `theta`, `omega` | `B + (S,)` | Native anomaly temperature and pressure velocity in original support order. |
| `top`, `bottom` | `B + (L,)` | Existing occupied pressure intervals, in original core order. |
| `sp`, `theta_s`, `omega_s` | `B` | Surface pressure, anomaly-temperature proxy and kinematic omega. |
| `layout` | Static | Original pressure ordering, sorted mapping, nominal bounds and stencil tables. |

The adapter declares input core dimensions as two `support_level` vectors,
two `level` vectors and three scalars. Coordinate vectors formerly passed as
per-call inputs become data in `layout`. The block function must explicitly
support broadcast outer shapes: removing `vectorize=True` removes the scalar
broadcast loop that previously did this work.

Returns, in the existing order:

| Position | Adapter name | Shape | Physical meaning / units |
| ---: | --- | --- | --- |
| 0 | `heat` | `B + (L,)` | Cell-mean $-\omega\,\partial_p T'$, K/s. |
| 1 | `weighted_divergence` | `B + (L,)` | Cell-mean $T'\,\partial_p\omega$, K/s. |
| 2 | `order` | `B + (L,)` | Existing derivative/reconstruction order code. |
| 3 | `boundary_override` | `B + (L,)` | Existing reconstruction indicator. |
| 4 | `donor_low` | `B + (L,)` | Lowest pressure used by the recorded stencil, Pa. |
| 5 | `donor_high` | `B + (L,)` | Highest pressure used by the recorded stencil, Pa. |
| 6 | `surface_donor_gap` | `B` | $p_s$ minus the deepest usable native pressure, Pa. |
| 7 | `collision_count` | `B` | Atmospheric native donors removed by surface priority. |
| 8 | `native_surface_omega` | `B` | Original native extrapolation to $p_s$, Pa/s. |
| 9 | `stencil_type` | `B + (L,)` | Existing centered/one-sided/two-donor/linear-profile code. |
| 10 | `donor_separation` | `B + (L,)` | Minimum recorded donor spacing, Pa. |
| 11 | `spacing_ratio` | `B + (L,)` | Maximum/minimum recorded donor-spacing ratio. |

The kernel has no spatial or temporal reductions across columns. Preserve
original level order when scattering results back to xarray. Leave later
volume reductions in their current functions and with their current dimensions.

### 3.2 Donor selection and ordinary cells

For each column, in ascending pressure order:

1. Compute the native atmospheric prefix using `p <= sp`. Check finite native
   temperature/omega on that entire prefix before removing collision donors.
2. Require at least two native atmospheric points and calculate the unchanged
   independent native surface-omega extrapolation from its deepest two points.
3. For a material surface, the usable prefix additionally requires
   `sp - p >= separation_pa`. Without a material surface, the usable prefix is
   the native atmospheric prefix. Require at least two usable points.
4. In the block wrapper, require finite surface anchors when `surface=True`;
   do not introduce anchor dependence into the fixed-slab vertical kernel.
5. Calculate the gap from the usable prefix and collisions from the difference
   between the two prefix counts. Do not substitute one count for the other.

A full-native cell has `bottom > top`, exact equality to both nominal bounds
and a center present in the usable prefix. Compute its Q derivative from only
that prefix, using `numpy.gradient` on a stacked array with pressure last.
Fill `heat`, `weighted_divergence` and donor/stencil metadata from the existing
expressions. No global derivative across buried samples followed by masking is
an acceptable replacement.

### 3.3 Reconstructed cells

For every occupied cell not selected by the full-native condition:

- Use the usable native prefix and append `(sp, theta_s, omega_s)` only for a
  material surface. Fixed slabs use their native atmospheric support alone.
- Split the occupied interval at every profile knot strictly inside it. Keep
  the same endpoint inclusion and segment lookup behavior as the scalar code.
- For each positive-length segment with midpoint $m$ and half-depth $h$, use
  points $m-h/\sqrt3$ and $m+h/\sqrt3$, each with weight $h$.
- Evaluate linear temperature, omega and their segment slopes at these points.
  Preserve the existing sums of `qweight * omega * dtheta_dp` and
  `qweight * theta * domega_dp`, signs and division by occupied depth.
- Preserve reconstruction flags, donor bounds, minimum segment spacing and
  the recorded spacing ratio of one. Reject unsupported extrapolation.

Process reconstructed cell-column pairs in batches of at most 4,096 pairs,
including when one working column tile contributes more pairs. Grouping by
usable donor count or segment count is permitted. Keep positive segments in
pressure order. Extra zero-weight storage must not introduce invalid arithmetic
or evaluate buried NaNs before masking; do not rely on `0 * NaN` cancelling.

Do not assume there are always exactly two partial cells. The common ERA5
cases are small, but collision, overflow and other accepted geometries still
must follow the generic scalar rule.

### 3.4 Workspace and graph behavior

Allocate final block outputs in the original shapes, then fill them by bounded
tiles. Scratch space should scale with the tile's columns times support/core
length, or reconstructed pairs times support length. Do not allocate a complete
column/core/support Cartesian product.

The 4,096 limit does not bound the memory needed for final Dask block outputs.
Preserve existing outer chunks and quantify peak RSS. Do not solve an allocation
problem by persisting the whole input season. Keep layout state immutable and
safe to share across Dask tasks.

## 4. Supporting test and benchmark functions

The following supporting code implements the reference and benchmark contract.

| Location / function | Purpose |
| --- | --- |
| `tests/vertical_kernel_reference_cases.py::make_vertical_kernel_case()` | Deterministic raw-column/interval cases for the test matrix. Include uneven pressure, mixed surface positions and both pressure orders. |
| `tests/vertical_kernel_reference_cases.py::run_scalar_reference()` | Stack the retained scalar kernel over broadcast columns, preserving the twelve-output ordering. This is intentionally slow and independent of block helpers. |
| `tests/vertical_kernel_reference_cases.py::assert_vertical_kernel_equivalent()` | Apply exact checks to categorical/geometric returns and the explicit float64 policy to continuous returns. Report the first differing column, level and field. |
| `tests/vertical_kernel_reference_cases.py::assert_budget_roundoff_equivalent()` | Compare whole datasets, legacy projection, geometry/metadata, NaN masks and every normalized heat diagnostic using section 5. |
| `tests/test_surface_reconstruction_blocks.py` | New function-level differential, analytic, broadcasting and error-parity tests. |
| `tests/test_gradient_performance_contract.py` | New end-to-end scalar-versus-block comparison, output contract, tile-size and graph-execution tests. |
| `scripts/benchmark_vertical_reconstruction.py::build_workloads()` | New small benchmark driver: fixed 500-300 hPa, surface-650 hPa and surface-1 hPa, with mixed surface positions and all diagnostics. |
| `scripts/benchmark_vertical_reconstruction.py::benchmark_kernel_pair()` | Verify reference equivalence before timing, warm both kernels and measure matched median wall/CPU time and peak memory. |
| `scripts/benchmark_vertical_reconstruction.py::main()` | CLI orchestration and a compact JSON report with commit, environment, workload shape and comparison results. |

The benchmark driver accepts a destination through `--output-dir`, refuses to
overwrite an existing report, and otherwise uses the fixed workloads described
in section 7. It does not retrieve data, submit jobs or become a production
calculation backend. Expected-value fixtures, if stored, must record the
baseline commit and be generated by the pinned scalar implementation before
the production switch. Never regenerate expected outputs from the candidate.

The existing test files remain part of the required gate:

- [`tests/test_gradient_advection.py`](../../tests/test_gradient_advection.py)
- [`tests/test_full_column_advection.py`](../../tests/test_full_column_advection.py)
- [`tests/test_advection_comparison_contract.py`](../../tests/test_advection_comparison_contract.py)

Tests may use a test-only scalar adapter for `_vertical_integrands()` to compare
whole calculations in the same environment. That adapter must be separate from
the block implementation and identify reference execution correctly in any
retained test report. It is not a new public CLI option or a silent fallback.

## 5. Numerical-equivalence policy

Apply this policy before optimizing. The reference and candidate must use the
same data, complete input window, domain, pressure support, surface settings,
comparison preset, NumPy version and Dask chunks. Store these identities with
the comparison. Comparing different windows or historical implementations is
not an optimization regression test.

### 5.1 Exact structural and discrete checks

Require identical dimensions/order, coordinates, dtypes, variable inventories,
units and existing scientific attributes. Explicit permitted provenance
differences are the source/run identity, execution-kernel identity and newly
recorded execution-tile size. Do not blanket-ignore metadata differences.

Require exact numerical equality for:

- The inherited legacy-reference projection and all untouched scientific
  calculations, including geometry, mean, storage and compression, on matched
  inputs. Keep existing frozen-reference tests strict.
- Kernel `order`, `boundary_override`, `donor_low`, `donor_high`,
  `surface_donor_gap`, `collision_count`, `stencil_type`, `donor_separation`
  and `spacing_ratio`. These depend on unchanged coordinates and selection.
- Downstream donor choices, counts, coverage and categorical diagnostics.
  Do not allow a donor or branch selection to move under a floating tolerance.

Retain existing geometry/identity tolerances. A candidate comparison must pass
those checks as well as the reference-difference checks below.

### 5.2 Continuous float64 fields

For a continuous field with reference values $r_i$, define

$$
S_r=\max\left(1,\max_{i\ \mathrm{finite}}|r_i|\right),
\qquad
\epsilon_{64}=\operatorname{finfo}(\mathrm{float64}).\mathrm{eps}.
$$

Require, at every finite element,

$$
|c_i-r_i|\leq 10^{-12}|r_i|+64\epsilon_{64}S_r.
$$

The scale uses the reference, never the candidate. Apply it separately to each
named output, in that output's units. This covers the two continuous kernel
integrands, native surface-omega extrapolation and continuous downstream
quantities affected by them. It is a regression envelope, not a scientific
uncertainty estimate or a claim of a universal 64-ULP bound.

Check finite/NaN masks before numeric comparison. Expected NaNs are allowed only
in already-declared undefined diagnostics, such as a zero absolute-advection
denominator, with the same mask in both results. No new NaN or infinity in a
required value is accepted.

### 5.3 Additional physical-unit gate

For every integrated heat quantity $X$ affected by the new execution, require

$$
\max_t\left|
\frac{3600\,[X_{\rm candidate}(t)-X_{\rm reference}(t)]}
     {\mathcal V_{\rm reference}(t)}
\right|\leq 10^{-10}\ \mathrm{K\,h^{-1}}.
$$

Apply this to the complete heat-output inventory, including horizontal and
vertical advection, $G+B'$, the gradient diabatic residual, method differences,
weighted divergence and discrete-identity diagnostics. Use the documented
quantity definitions where inherited legacy unit attributes are misleading;
do not select fields solely by an inherited `units` string.

Report maximum absolute differences and their locations, RMS differences and
the inventory of exact matches. A small seasonal RMS cannot hide a single bad
hour or an error that cancels between horizontal and vertical terms. Do not
relax either numerical gate after observing a failure.

## 6. Test targets

Tests must guard the method and its execution, not merely repeat the new helper
expressions. Pair scalar-reference comparisons with independent analytic cases.

| ID | Scenario | Required target |
| --- | --- | --- |
| VP-01 | Ascending, descending and permuted valid support; nonuniform spacing; core is a subset | Same scalar results and donor metadata; restore original core order. Preserve low-level reconstruction when an occupied center lacks an exact native match; retain the adapter's existing core/support validation. |
| VP-02 | Constant, linear and quadratic temperature/omega on uneven levels | Independent exact derivatives for full cells, including one-sided edges; same order and donor diagnostics. |
| VP-03 | Mixed usable-prefix lengths, including exactly two and three donors | Correct group isolation, explicit first-order two-donor fallback and failure with fewer than two native or usable donors. |
| VP-04 | Surface just above/below a native pressure; exact coincidence; separation just below, at and above 1 Pa | Match the exact inclusion rule, collision count, donor gap, stencil changes and native surface-omega diagnostic. Use representable neighboring values. |
| VP-05 | Surface between a cell center and lower edge; occupied cell with underground center | Preserve occupied depth, selected atmospheric donors and both accepted reconstruction branches. |
| VP-06 | Surface below the last nominal cell edge | Preserve overflow depth and surface-anchored profile; no cap or dropped volume. |
| VP-07 | Fixed 500-300 hPa slab, surface far below it | Reconstruct both pressure-face partial cells; no moving-boundary term. Changing unused vertical surface anchors must not affect this kernel. |
| VP-08 | Surface-650 hPa and surface-1 hPa profiles | Include the fixed top partial cell, near-ground cells and support outside the integration core; cover the 1 hPa endpoint without losing depth. |
| VP-09 | Linear profiles over partial intervals spanning profile knots | Quadrature weights sum to occupied depth and integrals match independent polynomial integrals; scalar and block metadata agree. |
| VP-10 | Zero-depth cells, missing atmospheric samples, altered buried samples | Retain zero outputs for unoccupied cells; reject required atmospheric NaNs, including a donor later discarded for collision; vertical kernel ignores raw buried donors. Shared storage/compression retain their separate existing rules. |
| VP-11 | Broadcast outer dimensions, one column and tile edges | Compare all twelve arrays for sizes 1, 4095, 4096 and 4097 and small internal tile sizes; include a reconstructed-pair group crossing its own tile boundary. |
| VP-12 | Eager versus Dask; multiple spatial/time chunks and pressure orders | Same coordinates and classifications; all continuous outputs pass section 5; no accidental whole-season pressure/time reshape. |
| VP-13 | Centered time differencing across output batches | Preserve every output hour and its neighbors; compare unbatched and deliberately small batches, including a final short batch and a small-grid 168-hour seam. |
| VP-14 | Moving/sloping surface with uniform or linear temperature | Preserve analytic $q_s$, kinematic omega, $G_v$ and $B'$; spatially uniform temperature has $T'=0$ and vanishing anomaly transport; donor-switch behavior is unchanged. |
| VP-15 | Nonzero divergence and dry-adiabatic profiles | Preserve the existing independent divergence identity and dry-adiabatic refinement behavior; do not force flux and gradient to agree. |
| VP-16 | Both comparison presets and a legacy-only invocation | Preserve aliases/default residual, exact legacy projection, optional surface-flux fields and benchmark top-face alignment. |
| VP-17 | NetCDF/run metadata round trip and deliberate corruption | Same numerical inventory and scientific metadata; new execution keys agree between artifacts; detect changed donors, heat values, units or metadata. |
| VP-18 | Execution structure | Production block calls do not invoke the scalar kernel, `np.vectorize` or per-column profile construction; layout work occurs per adapter invocation, not per column. |

Use the existing tests as independent anchors, especially
`test_q_nonuniform_analytic_derivatives`,
`test_gauss_split_conserves_depth_and_integrates_polynomials`,
`test_both_cut_cells_coincidences_and_overflow_have_known_linear_integral`,
`test_nonzero_continuity_defect_explains_manufactured_flux_difference`,
`test_dry_adiabatic_cancellation_converges_to_independent_exact_compression`,
`test_gradient_time_batches_preserve_stencils_and_every_output`, and
`test_frozen_preimplementation_legacy_reference`.

## 7. Benchmark and real-data targets

### 7.1 Small reproducible local benchmark

Use all 37 native ERA5 pressure levels as support and three core geometries:
fixed 500-300 hPa, surface-650 hPa and surface-1 hPa. Use 8,192 columns per
workload so the default working-tile boundary is exercised. Use a fixed RNG
seed of zero with finite float64 profiles; include mixed surface pressures
that exercise ordinary, cut, occupied-underground-center and overflow cases.
Surface pressures must remain above the declared top pressure and fixed-slab
bottom where required.

Define the scalar input arrays once and pass identical values to both kernels.
The timed path returns all twelve arrays. Perform equivalence checks first,
then one warm-up and three measured repetitions per implementation. Report the
median and all individual measurements. Include layout construction once per
invocation in the candidate timing and include scalar dispatch in the reference
timing. Run memory measurements in separate otherwise-identical processes so
the reference allocation does not contaminate the candidate peak.

Target at least 5x median speedup for each complete-kernel workload. Report peak
RSS and workspace dimensions alongside speed. Do not accept increased memory
from whole-cube temporaries as a speed improvement. No timing assertion belongs
in ordinary CI; a missed target remains an explicit performance finding.

Instrument actual computation when measuring surrounding stages. Timing lazy
graph construction is not a numerical execution timing. Keep phase profiling
separate from the end-to-end benchmark when materializing a phase changes
graph fusion or I/O. Report those measurement differences rather than summing
incompatible timing numbers.

### 7.2 Short matched ERA5 comparison after implementation

Use existing staged data and the predeclared May 1 00 UTC through May 2 23 UTC
2021 window, yielding 46 centered hourly outputs. Evaluate the three domains
above with the same settings for reference and candidate. Use the existing
full-column pilot where its exact input/configuration/environment matches;
otherwise produce a matched scalar reference from the pinned baseline.

Validate source/cache identities, hours, every saved numerical field, all
diagnostics and section 5 tolerances. Compare like-for-like plotting and
benchmark settings when reporting wall time. Capture wall/CPU time, peak RSS,
phase timings and execution metadata. Existing accepted outputs are immutable.

Do not compare a short-window `T_scale` or other window-dependent statistic
against its seasonal value. Annual artifacts from older commits are scientific
history, not substitutes for a matched runtime comparison. A seasonal replay
is a later acceptance step after the short comparison has passed and its cost
is understood; no seasonal submission is part of this documentation task.

Any later remote check uses a clean commit in the dedicated research workspace,
fresh no-overwrite outputs, PBS and command-center records. No scientific
work runs on the login node and no new ERA5 retrieval is needed for this plan.

## 8. Ordered implementation and handoff

1. Establish the pinned scalar baseline and deterministic input definitions.
   Add comparison helpers, metadata/shape tests and analytic targets before
   switching the production call.
2. Implement the immutable pressure layout and native-cell block path. Test
   prefix selection and all discrete metadata against the scalar calculation.
3. Implement reconstructed-pair batching with the original Gauss rule. Pass
   the complete kernel matrix, including failures and all twelve outputs.
4. Switch `_vertical_integrands()` to the block function and add execution
   metadata. Verify both presets, exact legacy preservation, Dask and time
   batching, and artifact round trips.
5. Run the focused tests, full warnings-as-errors suite, applicable formatting
   checks and CLI help checks in `dev_env`. Resolve failures without weakening
   the recorded contracts.
6. Run the small paired benchmark, document speed/memory and investigate any
   missed target. Record secondary costs without expanding this patch into
   lazy-context reuse, staging or scheduler redesign.
7. Once implementation and local gates pass, perform the short matched ERA5
   check under the existing execution workflow. Report correctness and
   performance acceptance separately, with remaining limitations.

Future implementation should update the validation record with actual evidence.
Do not label proposed tests or speed targets as completed results. Leave the
research branch/checkouts active and keep production integration and eventual
retirement as separate decisions.
