# Gradient-advection performance design

Date: 2026-12-16. Status: implemented and tested locally; ERA5 timing pending.
Repository branch: `project/flux-gradients-comparison`.
Numerical reference: `dd838e83cfdce457f1a36992c27b9bfb95cf2ad9`.

This document defines the goals, architectural boundaries and acceptance
criteria for accelerating the existing gradient comparison. The companion
[implementation and test plan](gradient-advection-performance-implementation-plan.md)
maps this design to functions and test targets. The
[local validation record](gradient-advection-performance-validation.md) documents
the implementation and measurements. The scientific method is unchanged.

## 1. Motivation and evidence

The first experiments suggest that choosing gradient or flux advection changes
the diagnosed diabatic residual less than the magnitude of the residual
itself. That observation motivates making the comparison practical to repeat;
it does not justify changing a numerical operator to improve agreement.

The historical timings distinguish storage layout from calculation method:

| Calculation | Pressure domain | Wall time | Interpretation |
| --- | --- | ---: | --- |
| Legacy flux, staged full cube | 500-300 hPa | 00:18:59 | Full-cube acquisition with the original face calculation. |
| Legacy flux plus gradient comparison | 500-300 hPa | 05:45:23 | Long runtime already occurs without ground interaction. |
| Legacy flux plus gradient comparison | Surface-650 hPa | 05:54:09 | Near-surface reconstruction does not explain the entire increase. |
| Legacy flux plus gradient and ERA5 benchmark | Surface-1 hPa | 09:12:23 | More integrated levels, additional diagnostics and bounded time batches. |

The 20-minute result is not an atmosphere-only gradient run. The runs above
also differ in commits, diagnostics, memory management and resources; they are
historical evidence, not matched performance benchmarks.

Evidence sources:

- [Dual-staging acceptance](era5-acceptance-results.md) establishes that the
  sparse and full cubes reproduce the same inherited face calculation.
- [Atmospheric gradient control](gradient-advection-2021-control-results.md)
  records the 05:45:23 run, including source and scheduler identity.
- The retained surface-650 report is
  `results/flux-gradients-comparison/20261212_pnw_2021_surface650_Q_94158b5/ANNUAL_INSPECTION.md`.
- The retained performance investigation is
  `results/flux-gradients-comparison/20261214_pnw_2021_full_column_dd838e8/performance-20261216T015534Z/PERFORMANCE_REVIEW.md`.
  It was written while the run was active. Final accounting is in that
  experiment's `provenance/A8-R005-20261216-pbs-terminal.json`: wall 09:12:23,
  CPU 09:51:23, peak memory 8,304,044 KiB, with four CPUs allocated.

Paths under `results/` identify ignored local evidence, not files distributed
with a fresh source checkout. Preserve these artifacts and their provenance.

### 1.1 Leading bottleneck

The current `_vertical_integrands()` uses `xarray.apply_ufunc(vectorize=True)`
to invoke `vertical_column_integrands()` once per column. That function then
loops over every core pressure level. Each call sorts/selects donors, evaluates
two derivatives, searches for core levels, and constructs small arrays for
quadrature and donor diagnostics.

For 79 by 79 horizontal cells and 4,414 output hours, the full-column case
implies approximately 27.5 million column calls and 1.02 billion level-loop
visits. A zero-depth cell skips arithmetic only after entering the loop.
Ordinary atmospheric cells also pay the bookkeeping cost.

In the retained synthetic profile, `numpy.gradient` itself accounts for about
7% of vertical-kernel cumulative time. Python work and repeated short-array
operations account for much more. Four local threads did not accelerate that
synthetic workload, while final CPU/wall accounting was about 1.07 cores.
These observations support the diagnosis but do not replace an end-to-end
profile of a matched workload.

The atmosphere-only domain still has partial cells at its fixed top and bottom
pressure faces. Boundary reconstruction is therefore broader than surface
variable use. The first optimization must address both the ordinary-cell path
and all reconstructed cells, not simply turn surface inputs off.

## 2. Goals and numerical contract

The user selected **documented float64 roundoff differences with unchanged
scientific results**, rather than requiring every optimized value to be bitwise
identical. This permits reorganizing independent array operations; it does not
permit changing derivatives, donors, quadrature, geometry or diagnostics.

The goals are:

1. Remove Python work proportional to the number of individual columns times
   core levels. Use compiled NumPy array operations on bounded blocks.
2. Keep the current scalar implementation as an independent execution reference
   during development, with pinned baseline provenance and analytic tests.
3. Preserve every saved numerical quantity and scientific interpretation to the
   stated comparison tolerances, including the diagnosed diabatic residual.
4. Retain bounded memory and exact hourly/time-stencil coverage.
5. Demonstrate a measured kernel speedup and then a short real-data improvement
   before considering another seasonal calculation.

### 2.1 Scientific invariants

The [original gradient plan](gradient-advection-implementation-plan.md),
[validation record](gradient-advection-validation.md) and
[project scope](project-scope.md) remain authoritative for the method:

$$
G_h=-\int_{\mathcal V}\mathbf v_h\cdot\nabla_p T'\,dA\,dp,
\qquad
G_v=-\int_{\mathcal V}\omega\,\partial_p T'\,dA\,dp,
\qquad
B'=\int_A T'_s\,q_s\,dA.
$$

The gradient residual remains
$D_G=S-(G_h+G_v+B')-C$. The mean temperature, geometry, storage $S$ and
compression $C$ remain shared with the legacy flux budget. The inherited
face-flux calculation remains the default.

Preserve these specific operator choices:

- Full occupied cells use native-point Q derivatives from NumPy. The surface
  anchor is not appended to the Q derivative stencil for full native cells.
- Reconstructed cells use the existing piecewise-linear temperature/omega
  profile, split at profile knots, with two Gauss points per segment.
- Native atmospheric donors satisfy $p\leq p_s$. With the surface constraint
  active, retain native donors satisfying $p_s-p\geq1$ Pa; discard closer
  donors, including an exact surface coincidence. Equality at 1 Pa is retained.
- The surface temperature and winds are the existing proxies without height
  corrections. Surface omega remains the kinematic value. The independent
  native-omega extrapolation remains a diagnostic.
- Retain overflow, occupied underground centers, fixed-pressure cut cells,
  reduced-order/two-donor fallback, terrain flags and unsupported-geometry
  failures. Missing required atmospheric samples remain errors.
- Keep the existing horizontal gradients, integration reductions, all twelve
  vertical-kernel outputs and all downstream diagnostics.

The optimization must preserve the recorded flux-gradient discrepancy. It is
not an opportunity to tune closure or improve agreement with ERA5.

## 3. Target architecture

### 3.1 Static pressure layout

Prepare one immutable layout for the supplied support and core pressure
coordinates. It holds the pressure permutation, exact core/support mapping,
nominal bounds, and stencil metadata indexed by usable native-donor count.
Pressure information does not need to be rediscovered for every column.

The layout contains no temperature, wind or surface-pressure data. Its lifetime
is the relevant vertical calculation; avoid a process-global mutable cache.
Each time batch may build this small object once. A seasonal cache is unnecessary.

### 3.2 Bounded array kernel

Replace scalar column dispatch with a block function accepting arbitrary outer
dimensions and a final pressure dimension. Flatten only the outer dimensions
inside each Dask task, work through at most 4,096 columns at a time, and restore
the original outer shape and core-level order on return.

Within a working tile:

1. Classify atmospheric and usable native donors using the unchanged masks.
   Keep native and usable counts separate because collision handling affects
   the derivative profile but not the native surface-omega diagnostic.
2. Group columns with the same usable native-donor count. Sorted valid donors
   form a pressure prefix. Apply NumPy Q along the pressure axis for the whole
   group, using the existing edge order and explicit two-donor fallback.
3. Fill ordinary full-cell integrands and their diagnostics through indexed
   array operations.
4. Collect occupied cells requiring reconstruction. Process those cell-column
   pairs in bounded groups with the same linear profiles and Gauss quadrature.
5. Scatter into the original core-cell positions. Zero-depth cells retain the
   scalar implementation's zero outputs and diagnostic flags.

Loops over bounded tiles, donor-count groups and pressure/profile segments are
acceptable. A Python callback per column, or a Python iteration per occupied
cell, is not the intended architecture.

### 3.3 Distinct ordinary and reconstructed paths

Use the scalar branch condition exactly: an ordinary cell has positive depth,
unchanged nominal bounds and a surviving native center. Every other occupied
cell follows reconstruction. This includes fixed-face clipping and any occupied
cell whose native center was excluded.

Do not replace the two-Gauss-point calculation with an analytic integral or a
different quadrature, even if algebraically equivalent for a linear profile.
Keeping the current rule makes the execution optimization easier to isolate.

### 3.4 Dask and memory boundaries

The xarray adapter calls the new kernel with `vectorize=False` and
`dask="parallelized"`. Preserve pressure-axis joining, existing outer chunk
boundaries and the 168-output-hour batch contract, including the neighboring
input samples needed by centered time differences.

The 4,096-column limit bounds temporary work, not the full output arrays of a
Dask task or the total process RSS. Existing task outputs still occupy memory.
Avoid materializing a whole season or allocating a
`columns x core_levels x support_levels` workspace. Bound reconstructed-pair
work separately so a tile with many partial cells also stays bounded.

Initially retain the existing scheduler and worker count. Removing Python
overhead is the first change; process pools, a compiled dependency, and
thread-count tuning are separate options only after measurement.

### 3.5 Compatibility and provenance

Keep the public calculation API, comparison presets, CLI settings and output
variable schema unchanged. Keep `Q-v1` and `numpy.gradient` as the scientific
method identifiers.

Add execution metadata through the existing common metadata producer:

- `vertical_execution_kernel = "numpy_block_v1"`
- `vertical_working_tile_columns = 4096`

Both NetCDF attributes and `run_info.json` must agree. The new keys describe
execution, not a new physical method. Older artifacts remain valid historical
references; do not rewrite them to add these keys. Source commit and execution
metadata distinguish reference and candidate outputs.

## 4. Acceptance and staged verification

Correctness and performance are separate gates. The detailed rules are in
[implementation-plan section 5](gradient-advection-performance-implementation-plan.md#5-numerical-equivalence-policy).

- Require exact coordinates, inventories, dtypes, classifications and donor
  choices. Keep existing exact legacy-reference tests and geometry checks.
- Compare continuous optimized quantities with `rtol=1e-12` and an absolute
  allowance of `64 * eps64 * max(1, max(abs(reference)))` in the field's units.
  Preserve NaN masks explicitly and reject newly nonfinite required values.
- Additionally require every integrated heat-rate difference, normalized with
  the unchanged volume, to be at most $10^{-10}$ K/h. Inspect all hours and all
  heat diagnostics, not just net advection or an RMS summary.
- Keep independent analytic/limiting-case tests, Dask chunk tests, time-batch
  tests, artifact validation and the complete local suite.
- Measure warmed median timings on matched fixed-slab, surface-650 and
  surface-1 hPa synthetic workloads. Initial target: at least 5x faster complete
  vertical-kernel execution, including reconstruction and all diagnostics.
  This is a benchmark target, not a timing assertion in ordinary unit tests.
- Record memory and phase timings. A derivative-only timing is not evidence of
  a whole-kernel or end-to-end speedup.
- After local gates pass, compare reference and candidate on the existing
  2021 May 1-2 input window before proposing a seasonal validation run. This
  requires no new ERA5 acquisition. Future remote execution follows the
  project's clean-commit, Venus and command-center workflows.

If a correctness gate fails, investigate the first differing primitive or
diagnostic. Do not loosen tolerances or alter a physical rule to qualify an
optimization. If the speed target is missed, report the measured result and
remaining bottleneck before expanding the implementation scope.

## 5. Scope boundaries and completion

The first implementation changes the vertical execution kernel and its adapter,
plus tests, a small benchmark harness and execution metadata. Repeated lazy
computation, validation scans and reuse of shared time series may be measured,
but changing them is a later, separately evidenced optimization.

No method I, altered horizontal terrain treatment, interpolation redesign,
surface-height correction, cap approximation, reduced diagnostic inventory,
staging change, dependency addition, production integration or historical
artifact replacement is included.

This documentation task is complete when the two plans are linked, consistent
with the current source and explicit about comparison targets. Implementation
is complete only after numerical and performance evidence has been recorded
under the stated gates. The research branch and local/remote checkouts remain
active; this work does not make them retirement candidates.
