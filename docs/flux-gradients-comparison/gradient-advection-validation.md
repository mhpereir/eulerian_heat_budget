# Initial Q implementation and local validation

Date: 2026-12-10. Branch: `project/flux-gradients-comparison`.
The frozen numerical reference is the unchanged runtime at
`ba37d4d2c6275d5c1dec03ae5a85a2c6c472ed74`.

This implements the first comparison specified in the
[design contract](gradient-advection-implementation-plan.md). Local deterministic
tests establish the software and analytic controls described below. Deployment,
ERA5 gradient acceptance, the later physics-test audit and method I remain
separate follow-up work. No newly generated ERA5 result is accepted here.

## Entry points and preserved reference

Add `--advection-comparison flux-gradient-surface` to `scripts/run_budget.py`.
`--vertical-gradient-method Q` is optional and explicit; I is rejected. Omit
legacy global surface flags with the preset. Without the preset, the inherited
face calculation retains its previous selection and numerical behavior.

The preset loads full winds, pressure support and all three surface variables,
then computes these estimates from one common context:

| Estimate | Advection | Residual |
| --- | --- | --- |
| Legacy, surface off | `advection_term`, alias `advection_flux_no_surface` | `diabatic_term` |
| Legacy, surface on | `advection_flux_surface` | `diabatic_flux_surface` |
| Gradient, surface on, Q | `gradient_advection_with_boundary_term` | `gradient_diabatic_term` |

The gradient estimate is $G_h+G_v+B'$ with
$B'=\int(T_s-\overline T)D_t p_s\,dA$. Storage, compression, mean, area,
occupied volume, time alignment and overflow policy are shared. Compression
still uses native full temperature and native omega. All three diabatic
quantities are residuals. The comparison changes neither legacy wall algorithm.

`tests/fixtures/legacy_advection_reference.json` contains small synthetic
reference outputs captured from the pinned code, including hashes of its five
scientific modules. The reproducible input definitions are in
`tests/gradient_reference_cases.py`. Fixed-slab, terrain and overflow cases
cover both legacy surface settings. Regression tests require exact numerical
and variable-attribute equality, including the inherited attributes that are
physically inappropriate. New derived fields receive explicit correct units;
the artifact validator does not globally waive unit comparisons.

## Implemented interfaces

| Module | Interfaces and responsibility |
| --- | --- |
| `src/specs.py` | Frozen `AdvectionComparisonSpec` and `GradientAdvectionSpec`; method validation and full-input union. |
| `src/grid.py` | `BudgetViews` and `build_budget_views()`; exact legacy core/halo, separate acquired support, explicit index mapping and original pressure bounds. |
| `src/weights.py` | `occupied_pressure_intervals()`; occupied depth, underground centers, surface cuts and overflow on existing cell IDs. |
| `src/budget.py` | `BudgetContext`, `build_budget_context()` and opt-in `calculate_budget()` arguments; common S/C/mean/geometry and default reference outputs. |
| `src/terms.py` | `calculate_face_advection()` wraps unchanged face preparation/integration. The misleading underground-cell comment is corrected. |
| `src/derivatives.py` | `vertical_point_gradient()`, `coordinate_derivative()`, `horizontal_scalar_gradient()` and `horizontal_stencil_exposure()`. |
| `src/surface_reconstruction.py` | `build_surface_state()`, `build_atmospheric_profile()`, `evaluate_atmospheric_state()`, `partial_cell_quadrature()` and `vertical_column_integrands()`. Profile assembly is a bounded column kernel, not a second full data cube. |
| `src/gradient_advection.py` | Input/geometry guards, kinematic omega, native horizontal advection, exposure reductions, Q integration, consistency diagnostics, units and three-method assembly. |
| `src/integrals.py` | `covered_integral()` validates bounded compute blocks. Positive-measure missing values fail; zero-measure missing values do not reduce coverage. |
| `src/io.py`, `scripts/run_budget.py` | Load surface fields from the method union for each adapter; select the reference and support views separately. |
| `src/run_outputs.py` | Record resolved methods and input requirements in run/production metadata; retain the no-overwrite NetCDF contract. |
| `scripts/validate_budget_artifacts.py` | Comparison profiles, new identities/units/exposure validation and explicit strict legacy-reference projection. |
| `src/plot_diagnostics.py` | `plot_advection_comparison()` writes the three estimates, Q decomposition, signed differences and terrain indicators in common units. |
| `scripts/flux_gradients_project.py` | `resolve_calculation_settings()` validates per-method settings and full-cube capability; legacy settings and isolation guards remain supported. |

The acquisition schema is unchanged. Full-cube `native-all` and `integration`
stores are both supported. Compact and native-all inputs can have different
unused ground donors for the native-omega diagnostic. Its distance and support
provenance must be retained; a distant extrapolation is not a measured boundary
value. Fixed slabs have no moving ground boundary in their budget.

## Numerical choices fixed before ERA5 evaluation

- Surface proxies are assigned directly to $p_s$: $T_{2m}$, $u_{10}$ and $v_{10}$,
  with their original source attributes and nominal heights recorded separately.
  There is no height correction.
- Horizontal gradients use native pressure-level samples, the one-cell halo,
  coordinate spacing and spherical metrics. Underground dependencies and
  underground occupied centers are flagged in both directions and by their union.
- Q uses float64 `numpy.gradient` with actual Pa coordinates and `edge_order=2`
  on three or more atmospheric nodes. Exactly two nodes use the declared
  first-order linear boundary fallback; fewer than two native donors fail.
- A surface constraint has priority over a native point less than 1 Pa away,
  including exact coincidence. Such points are excluded from reconstruction
  and counted. The fixed 1 Pa rule was chosen before real-data evaluation.
  Native point spacings below 64 machine epsilons times the pressure scale fail.
- Full native cells use point quadrature. Partial cells, including cells cut by
  fixed pressure faces, use piecewise-linear T'/omega profiles and split two-point
  Gauss quadrature. Each reconstruction knot is a split point. Overflow and
  occupied underground-center cells retain their complete represented depth.
  This is not a globally second-order quadrature claim on an uneven grid.
- The vertical profile uses only atmospheric donors and, for the material
  bottom, the surface temperature and kinematic omega constraint. The latter is
  $D_t p_s+u_s\partial_xp_s+v_s\partial_yp_s$. An independent native-omega
  extrapolation is diagnostic only and does not alter compression.
- Stencil type, reduced-order/one-sided/boundary-reconstruction volume, donor
  pressure span and separation, surface collision counts and spacing-ratio
  conditioning indicators are saved. A spacing ratio is not an error bound.
- Geometry checks use 64 float64 epsilons times pressure/volume scales. The
  volume-tendency check uses the corresponding volume/3600 scale. Fixed slabs
  must be wholly atmospheric; surface volumes must be fully represented. Guards
  include time-stencil endpoints. Caps and control-boundary crossings fail.
- Dask operates on bounded columns, with only the short pressure axis joined.
  Spatial derivative chunks too short for a stencil are joined along that
  spatial direction. The implementation never joins an entire year in time.

Horizontal exposure percentages use the saved occupied-volume and absolute
contribution numerators/denominators. A zero absolute-advection denominator
produces NaN explicitly. Signed affected/unaffected terms partition $G_h$.
These are affected-volume/contribution indicators, not measured errors or
bounds. The optional signed percentage and normalization by a budget-wide RMS
scale are not introduced in this implementation.

The temperature-weighted divergence diagnostic uses the spherical velocity
divergence metric. The native boundary mismatch, imposed kinematic boundary
defect and remaining discrete identity defect are separate outputs. The imposed
kinematic defect is zero by construction; none of these diagnostics is used to
force agreement with the wall estimates. Finite coverage is required for the
diagnostic stencils as well as the main integrals.

Artifact checks require the complete diagnostic inventory, including donor and
reconstruction indicators. Independently reduced partitions use the same
64-epsilon precision policy with occupied volume or gross absolute advection
as the scale, so cancellation does not create a false roundoff failure.
The strict legacy-reference and stored-output algebra tolerances are unchanged.

## Deterministic evidence and follow-up audit

The new test modules label mathematical/physical controls, convergence,
regression and software-contract checks in their docstrings. They cover:

- Unequal/reversed Pa coordinates, quadratic native derivatives, explicit edge
  order, two-node support and duplicate rejection.
- Coordinate-linear spherical gradients, pressure-only temperature over terrain,
  buried halo dependencies, directional cancellation, union weighting and
  undefined percentages at zero absolute contribution.
- Prescribed nonzero $G_v$, nonzero $B'$, moving-surface volume change, unchanged
  fixed-slab volume, uniform temperature and known nonzero velocity divergence.
- Both partial-cell cases, exact coincidences, overflow, collision handling,
  underground-donor invariance and the accepted legacy donor-switch jump.
- Gauss polynomial integration and dry-adiabatic derivative convergence against
  analytic compression, rather than a shared approximate derivative.
- Exact frozen legacy references and separate legacy off/on calls; shared S/C;
  core/support selection; sparse/missing inputs and unsupported boundaries.
- Chunk invariance, real temporary full-cube storage/loading, both acquisition
  coverage modes, CLI execution, NetCDF round trips, provenance, units, plots and
  artifact/reference validation, including deliberate output corruptions.

Arithmetic residual identities and legacy equivalence are useful contracts;
they do not independently establish physical budget closure. The requested
later audit must map each physical claim to independent expectations and
deliberate operator errors, inspect gaps, and preserve the first Q results.
Method I and a more complex horizontal terrain scheme remain deferred.

## Local quality gate and next acceptance stage

Use `dev_env`, print the interpreter, then run:

```bash
DASK_NUM_WORKERS=4 python -m pytest -q -W error
ruff check src src_arco scripts tests
ruff format --check src src_arco scripts tests
python scripts/run_budget.py --help
python scripts/validate_budget_artifacts.py --help
python scripts/flux_gradients_project.py --help
```

The unchanged baseline and the separate lint cleanup each passed 322 tests.
The final implementation passed **379 tests** with warnings treated as errors
on 2026-12-10, including 57 additional cases. The environment was `dev_env`,
Python 3.12.13, NumPy 2.3.5, xarray 2026.7.0 and pytest 9.1.1.
Ruff, its format check, `pip check`, all three CLI help checks and syntax checks
for 19 shell scripts passed. Both new comparison figures were inspected at
their original 2160-by-1800 resolution using deterministic synthetic output.

Local Zarr tests require an execution environment that permits their background
event loop; the restricted
sandbox stalled these unchanged tests, while the same suite outside it passed.
Both NetCDF readers also passed a direct warnings-as-errors import check; the
output tests explicitly use the declared h5netcdf writer/reader contract.

The inherited lint/format findings encountered during this work are resolved
alongside the feature. Unused imports/locals and module exports are corrected,
the executable consolidation CLI has its shebang, and newly generated run
timestamps explicitly use UTC. Frozen numerical-reference checks guard these
changes against altering the scientific results.

The new `gradient-fixed-500-300-2021` and `gradient-surface-500-2021` artifact
profiles specify the extended May-October window and the two comparison figures.
They validate artifact conformance and identities, not a numerical-closure
acceptance threshold. The surface profile is a proposed pilot, not an executed
or accepted result. Fix its inputs, tolerances, normalization and analysis
windows before evaluation. Use a fresh run identity in the dedicated research
workspace after deployment; preserve the previous staging/flux results.

The branch and checkout remain needed for scientific validation and the second
project stage. Neither is a retirement candidate.

## Inactive surface adjustment correction

The 2021 atmospheric control exposed a numerical side effect in the legacy
surface-enabled path: `xr.where` promoted single-precision inputs and reordered
their dimensions even when every surface-adjacency mask entry was false. This
changed later face averages and reductions without introducing surface physics.

`terms._adjust_surface_field()` now returns the original field when the existing,
unrounded adjacency percentage is zero. This preserves values, dtype, dimension
order, coordinates, attributes and lazy chunks. Active cut-cell and overflow
branches retain their existing calculations and masks.

The additional regressions in `tests/test_advection_comparison_contract.py`
exercise temperature and both horizontal winds in float32 and float64, with
both eager and Dask-backed inputs. A complete 500-300 hPa atmospheric comparison
requires exact equality of surface-on/off net and per-face heat and mass fluxes,
identical residuals and exactly zero `flux_surface_effect`. Nonuniform winds
ensure face averaging exercises rounding. The tests require bottom overflow to
be disabled, matching the accepted atmospheric control configuration.

All 16 added cases and the six unchanged frozen-reference cases pass. The new
field-preservation regression was first observed failing on the original
float32-to-float64 promotion. No frozen fixture was rewritten.

The full suite passed **416 tests in 188.26 seconds** in `dev_env` on 2026-12-11,
with warnings treated as errors. Ruff, its format check, all three CLI help
checks, syntax checks for all 19 tracked shell/PBS scripts and `git diff --check`
also passed. Existing ERA5 artifacts remain tied to their original calculation
commit; this local correction does not substitute a new calculation into those
results.

## Block execution optimization

The 2026-12-16 block execution implementation preserves the scalar Q and
surface reconstruction routines as independent references. It adds immutable
pressure-layout preparation, grouped native derivatives and bounded batches of
partial-cell Gauss quadrature. The xarray adapter now calls a block kernel;
the scientific operators, reductions, legacy outputs and 168-output-hour time
batches are unchanged.

See the [performance validation record](gradient-advection-performance-validation.md)
for complete-output comparisons, the expanded local suite, synthetic timings
and memory evidence. These local checks do not establish the annual ERA5/Venus
runtime. The matched short ERA5 check remains the next acceptance step.
