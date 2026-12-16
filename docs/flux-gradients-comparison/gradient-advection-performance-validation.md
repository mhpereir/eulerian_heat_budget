# Gradient block execution: local validation

Date: 2026-12-16. Branch: `project/flux-gradients-comparison`.
Scalar reference: `dd838e83cfdce457f1a36992c27b9bfb95cf2ad9`.

The [performance design](gradient-advection-performance-design.md) and
[implementation contract](gradient-advection-performance-implementation-plan.md)
are implemented locally. The complete local suite passes and the small paired
benchmark exceeds the 5x target for all three domains. This is local execution
validation on a development checkout, not acceptance of a new ERA5 calculation
or a prediction of annual Venus wall time. The changes were uncommitted when
these checks were recorded; source hashes identify the measured implementation.

## Implementation and preserved calculations

[`src/surface_reconstruction.py`](../../src/surface_reconstruction.py) now adds
an immutable pressure layout, atmospheric-prefix classification, grouped native
Q derivatives and batched partial-cell reconstruction. The working limit is
4,096 columns, with a separate 4,096-pair limit for reconstructed cells. Array
operations reproduce the original profile knots, two-point Gauss rule and all
twelve returned integrands/diagnostics. Broadcast inputs are indexed before
casting/reordering to avoid copying an entire input block as temporary work.

[`src/gradient_advection.py`](../../src/gradient_advection.py) prepares the layout
once per adapter invocation and uses `apply_ufunc(vectorize=False)`. Pressure
chunk joining, outer chunk boundaries, 168-output-hour batches, integration
reductions, scientific metadata and the legacy default are preserved. Execution
metadata adds `vertical_execution_kernel="numpy_block_v1"` and
`vertical_working_tile_columns=4096` through the existing common producer.

The five original surface-state/profile/quadrature/scalar-integrand functions
are textually unchanged from the reference. They remain independent of the
optimized helpers. No acquisition, surface-height assumption, horizontal
gradient, shared storage/compression, face calculation or plotting formula
changed. No dependency, process-pool backend or public kernel selector was added.

## Numerical and software evidence

The full suite passed **501 tests in 216.66 seconds**, with warnings treated as
errors. There are 57 new cases across:

- [`tests/test_surface_reconstruction_blocks.py`](../../tests/test_surface_reconstruction_blocks.py):
  all twelve outputs, unequal/reordered support, two-node fallback, surface
  collisions, cut cells, overflow, buried missing values, invalid atmospheric
  inputs, broadcasting, tile boundaries, independent polynomial derivatives
  and exact linear-profile integrals.
- [`tests/test_gradient_performance_contract.py`](../../tests/test_gradient_performance_contract.py):
  whole-budget comparisons in both presets, eager/Dask inputs, fixed/terrain/
  overflow/full-column geometries, the 168-hour seam, exact legacy preservation,
  saved NetCDF comparisons, execution metadata, deliberate corruption and the
  development benchmark contract.

[`tests/vertical_kernel_reference_cases.py`](../../tests/vertical_kernel_reference_cases.py)
holds deterministic inputs, the scalar oracle and a copy of the old xarray
adapter. Comparisons inspect every variable, coordinate, dtype and scientific
attribute. All outputs outside the explicit continuous-change inventory must
match exactly, including legacy fields, geometry, donor choices and flags.
Continuous fields use the predeclared `rtol=1e-12` plus
`64 * eps64 * max(1, max(abs(reference)))` absolute tolerance. Every integrated
heat diagnostic additionally satisfies the $10^{-10}$ K/h difference gate.
NaN masks are compared explicitly. The previous independent mathematical,
physical and frozen legacy-reference tests remain active.

Ruff, Ruff format, the three existing CLI help checks and the new benchmark CLI
help check pass. The final benchmark smoke check also passes after the
development driver's memory accounting was corrected. The numerical modules
and tests did not change after the full-suite run. The environment was
`dev_env`: Python 3.12.13, NumPy 2.3.5, xarray 2026.7.0, Dask 2026.7.1 and
pytest 9.1.1; `pip check` reported no broken requirements.

## Matched kernel benchmark

[`scripts/benchmark_vertical_reconstruction.py`](../../scripts/benchmark_vertical_reconstruction.py)
uses 8,192 columns, all 37 native ERA5 support levels, a fixed RNG seed of zero,
mixed surface positions, one warm-up and three timed repetitions per kernel.
Both implementations calculate all twelve outputs. The candidate timing
includes layout construction; the scalar wrapper preallocates its output
buffers, as the old vectorized adapter did.

| Domain | Core levels | Scalar median | Block median | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 500-300 hPa | 5 | 1.5588 s | 0.02454 s | 63.5x |
| Surface-650 hPa | 13 | 1.7911 s | 0.02765 s | 64.8x |
| Surface-1 hPa | 37 | 3.1786 s | 0.04231 s | 75.1x |

All twelve arrays were **exact numerical matches** in each of these benchmark
workloads. The maximum normalized column-integral difference was zero for both
heat and temperature-weighted divergence. This observed equality does not
replace the documented roundoff contract for arbitrary inputs.

Memory measurements use separate fresh processes and Linux
`/proc/self/status` `VmHWM`, including imports, inputs, outputs and temporary
workspace:

| Domain | Scalar peak RSS | Block peak RSS |
| --- | ---: | ---: |
| 500-300 hPa | 210.8 MiB | 213.2 MiB |
| Surface-650 hPa | 211.9 MiB | 219.9 MiB |
| Surface-1 hPa | 228.5 MiB | 239.9 MiB |

The block implementation uses additional bounded workspace, up to about
11.4 MiB more process RSS in these workloads. It does not materialize a season
or a column/core/support Cartesian workspace. These measurements do not bound
the full pipeline's RSS: final Dask output arrays and other pipeline stages
remain outside the temporary-tile limit.

The first benchmark report is retained. Its timings and numerical checks were
valid, but `getrusage` could inherit the parent's peak across fork/exec and mask
worker memory differences. The accepted second report uses `VmHWM` for the
fresh address space. Instrumented block phase timings are recorded separately
from the uninstrumented median timings; they are not an end-to-end profile or
an attribution of the speedup to reconstruction alone.

## Reproduction and retained evidence

From this worktree in `dev_env`:

```bash
python -m pytest -q -W error
ruff check src src_arco scripts tests
ruff format --check src src_arco scripts tests
python scripts/benchmark_vertical_reconstruction.py \
  --output-dir results/flux-gradients-comparison/vertical-block-benchmark
```

The benchmark requires a fresh output directory and refuses replacement. It
records the worktree state, scientific-module and driver hashes, environment,
measurements, exact/differing output inventory and memory-counter identity.

The ignored local evidence namespace is
`results/flux-gradients-comparison/20261216T232658Z_vertical_block_local/`:

- `pytest.log`: full-suite result.
- `local_checks.json`: initial checks, retaining the resolved formatter failure.
- `quality-final.json` and its referenced logs: final quality gates and the
  unchanged full-suite result.
- `kernel-benchmark-v2/benchmark.json`: accepted kernel timing, equivalence and
  memory evidence. `kernel-benchmark/benchmark.json` preserves the first attempt.

These generated files are not distributed with a fresh source checkout.

## Remaining acceptance

The next step is the predeclared, matched May 1-2 2021 ERA5 comparison in the
dedicated Venus research workspace, using a clean named commit and fresh
outputs. Measure complete pipeline time and memory there before estimating
annual runtime. No remote deployment, retrieval or ERA5 recalculation was part
of this local implementation task. The research branch and checkouts remain
active for that acceptance work and the later scientific comparisons.
