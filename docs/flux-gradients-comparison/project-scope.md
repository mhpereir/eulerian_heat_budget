# Flux-integral and volume-gradient advection comparison

Status: scope draft, updated 2026-12-10. This document records the project
direction before calculation changes. Proposed experiments and acceptance
thresholds must be finalized before the corresponding scientific runs.
The [gradient implementation plan](gradient-advection-implementation-plan.md)
is the primary agent resource for the next calculation changes. The
[staging implementation plan](staging-implementation-plan.md) records the
implemented retrieval and loading contract; see the completed
[ERA5 acceptance](era5-acceptance-results.md).

## 1. Motivation and project boundary

The first objective is to determine how the numerical representation of
advection affects agreement between integrated budget formulations. We will
compare temperature-anomaly transport through the control-volume faces with
the volume integral of advection of the same anomaly, including the boundary
motion required for a changing pressure-coordinate volume.

Near the ground, a pressure derivative can involve a pressure level below the
local surface. Lateral face interpolation also uses two adjacent columns:
one contributing grid point can be underground even when part of that face
is atmospheric. Both methods therefore need explicit stencil and geometry
diagnostics. Neither method is an assumed numerical truth.

The earlier ISCA-EHB report's advection-reconstruction failure motivates a
controlled comparison. It does not establish that underground temperature
values caused the discrepancy, or that the diagnosed diabatic residual is an
independent measure of physical closure. This project will separate those
questions and preserve unfavorable results.

The second objective is to quantify the cancellation of compression and
vertical advection and the relationship of their sum to horizontal advection.
That interpretation will use the numerical evidence from the first stage.

### Branch and baseline decision

| Item | Initial decision |
| --- | --- |
| Source repository | [Eulerian Heat Budget](https://github.com/mhpereir/eulerian_heat_budget) |
| Selected base | `production_development_staged` |
| Pinned base commit | `c7c5e9f860516101533cf4173ee0a2f6f1412c19` |
| Research branch | `project/flux-gradients-comparison` |
| Local checkout name | `EHB-flux-gradients-comparison` |
| Initial change | Project documentation only |
| Initial default | Existing face-flux budget |

The staged base was explicitly selected for this study. This is a linked Git
worktree of the original EHB repository, with shared repository history and
its own checkout and index. ISCA-EHB remains a separate project and a source
of candidate methods, tests, and validation ideas.

`project/` identifies an active, longer research effort in this repository.
It is a naming convention with no automatic Git integration behavior. The
branch is intended to remain active through both stages. Creation does not
authorize a later merge, publication, or retirement.

Keep the pinned base as the reference and record any later upstream changes
explicitly. Review candidate ISCA-EHB changes individually rather than
importing its complete scientific pipeline. The selected base already
contains the artifact/reference validation work beginning at `03a4e41`.

## 2. Common mathematical and numerical contract

Use pressure-coordinate volume measure $d\mathcal V=dA\,dp$, with

$$
\mathcal V(t)=\int_{\mathcal V(t)}dA\,dp,
\qquad
\overline T(t)=\frac{1}{\mathcal V(t)}\int_{\mathcal V(t)}T\,dA\,dp,
\qquad T'=T-\overline T.
$$

The common storage and compression terms are

$$
S=\mathcal V\frac{d\overline T}{dt},
\qquad
C=\int_{\mathcal V(t)}\frac{R T\omega}{c_p p}\,dA\,dp.
$$

$R$ is the specific gas constant and $c_p$ the specific heat capacity used by
the reference implementation. Compression uses full temperature $T$.
Positive $C$ represents warming. Here $\omega=Dp/Dt$ is the fluid pressure
velocity, stored as `w` in the inherited canonical dataset.

Define the gradient terms using the same temperature anomaly $T'$ as the
face-flux calculation:

$$
\begin{aligned}
G_h&=-\int_{\mathcal V(t)}\mathbf v_h\cdot\nabla_p T'\,dA\,dp,\\
G_v&=-\int_{\mathcal V(t)}\omega\frac{\partial T'}{\partial p}\,dA\,dp.
\end{aligned}
$$

$$
G=G_h+G_v
=-\int_{\mathcal V(t)}
\left(\mathbf v_h\cdot\nabla_p T'
+\omega\frac{\partial T'}{\partial p}\right)dA\,dp.
$$

Horizontal derivatives are taken at constant pressure, with the appropriate
spherical metric. Since $\overline T$ is spatially uniform at each time, the
spatial gradients of $T'$ and $T$ are equal in the continuum. The definitions
and numerical inputs here use $T'$ consistently, with the same domain mean
as the face-flux calculation.

For a fixed horizontal footprint and fixed pressure top with a material lower
surface $p_s(x,y,t)$, define

$$
q_s=\left.\frac{\partial p_s}{\partial t}\right|_{x,y},
\qquad
B'=\int_A T'_s q_s\,dA.
$$

Here $T'_s$ is $T'$ evaluated at the material surface $p=p_s(x,y,t)$.
Introducing $T=\overline T+T'$ into the storage and moving-boundary terms
produces matching $\overline T\,d\mathcal V/dt$ contributions, which cancel.
The retained boundary term $B'$ therefore contains only the surface anomaly;
there is no separate mean-temperature integral or volume-change term to add
or subtract.

$q_s$ is the Eulerian boundary-pressure tendency intended by the earlier
notation for surface motion. It is distinct from the fluid value at the
surface, which obeys

$$
\omega(p_s)=q_s+\mathbf v_h(p_s)\cdot\nabla_h p_s
$$

under the impermeability condition. The selected surface-temperature
estimate defines $T'_s$ using the same $\overline T$ as the face-flux
calculation and is part of the experiment definition.

Let $A_F$ denote the inherited signed anomaly flux through the open faces,
positive into the control volume. It includes lateral and top faces and a
fixed-pressure bottom face when present. A material ground surface does not
contribute a separate open-face flux.

Under pressure-coordinate continuity and consistent boundary conditions, the
continuum formulations are

$$
S=A_F+C+D,
\qquad
S=G_h+G_v+B'+C+D.
$$

In the numerical comparison, retain the inherited residual and add a parallel
residual:

$$
D_F=S-A_F-C,
\qquad D_G=S-(G_h+G_v+B')-C.
$$

The primary method discrepancy is

$$
\epsilon_A=A_F-(G_h+G_v+B'),
\qquad D_G-D_F=\epsilon_A.
$$

This last equality is an arithmetic consistency check when $S$ and $C$ are
shared. Neither residual is a directly observed or modeled diabatic tendency.
Smaller residual magnitude alone does not establish greater physical accuracy.
The methods can agree while sharing an error.

For a fully atmospheric fixed-pressure slab, $B'=0$ and $D_t\mathcal V=0$,
even when surface pressure varies below it; retain its existing open-bottom
flux. For a fully represented surface-following volume with fixed atmospheric
top, verify $D_t\mathcal V=\sum_i A_iD_t p_{s,i}$ using the same geometry and
time stencil.

User decision, 2026-12-10:
[NUM-05-D2](numerical-design-questions.md#num-05-d2-limit-initial-boundary-geometries)
limited the initial comparison to these two cases. Use simple guards over all
required samples, including time-difference endpoints, and preserve the
centered-hourly time convention. Terrain-intersecting fixed slabs, control-
boundary crossings and actually capped surface volumes require separate
formulations and are deferred; they do not justify adding general crossing
quadrature to the first implementation. Surface-following partial cells and
their native-center donor switches remain in scope.

User decision, 2026-12-17:
[NUM-05-D3](numerical-design-questions.md#num-05-d3-allow-surface-top-crossings-with-a-clipped-boundary-tendency)
extends the planned surface case to the historical surface-700 hPa domain.
Use a separate $q_{s,b}=D_t\max(p_s,p_t)$ in $B'$ and retain $T_s(t_i)$
as its temperature proxy even when the central-time surface is above the
top in altitude. Large separation can make this crossing approximation
inaccurate. Preserve physical q_s and surface omega. This decision supersedes
the surface-top rejection only. The
[implementation record](surface-top-crossing-validation.md) separates local
controls from the surface-650 regression and future real-data crossing tests.

Within each paired comparison, calculate storage and compression once and
reuse them. Retain the same input samples, constants, geometry, pressure
bounds, weights, mean temperature, derivative alignment, and normalization.
Keep `advection_term` and `diabatic_term` on the face-flux definition initially;
additional gradient outputs must have explicit names and metadata.

All integrated terms have units $\mathrm{K\,m^2\,Pa\,s^{-1}}$; dividing by
$\mathcal V$ gives $\mathrm{K\,s^{-1}}$. Any plotting conversion, such as to
$\mathrm{K\,h^{-1}}$, must be common to both methods and labeled.

Preserve the separate mass diagnostic
$\delta M=\mathtt{net\_mass\_advection}-d\mathcal V/dt$ and its existing
heat-scaled diagnostics. Do not silently add them to the default budget.
Also retain the discrete product-rule difference between
$\mathcal V D_t\overline T$ and
$D_t(\mathcal V\overline T)-\overline T D_t\mathcal V$ as a separate storage
diagnostic. Neither is to be absorbed into the advection comparison.

## 3. Stage 1: advection equivalence and surface sensitivity

### 3.1 Freeze and reproduce the reference

Before introducing a gradient operator, preserve an unmodified face-flux run
from the pinned base, with its exact inputs, configuration, environment, and
artifact checksums. Reproduce that result on the project branch. Begin with
small analytic cases and a bounded real-data sample before extending coverage.

Reuse the inherited artifact/reference validator. When additional variables
are introduced, define an explicit comparison of retained reference fields
and validate new fields separately. Do not weaken provenance or finite-data
checks to obtain a pass. Artifact conformance and scientific acceptance are
separate outcomes.

### 3.2 Establish adequate input coverage

The [staging implementation plan](staging-implementation-plan.md) specifies
the accepted acquisition direction: selectable `flux-cube` and `full-cube`
wind storage, both always retrieving `T2m`, `u10`, and `v10`. The calculation
selects whether to use those surface fields. The supporting
[retrieval investigation](data-retrieval-and-staging.md) records the inspected
cache limitations and source-field availability. Retaining all 37 native
pressure levels in both modes is the proposed first-pilot policy; the
integration domain and face-flux reference selection remain unchanged.
For compact `integration` acquisition, the user has specified one additional
native level on each side of the overlap selection, clipped at the 1000 and
1 hPa source endpoints. Preserve those samples in the support view, with an
unpadded core view for integration. The guard applies to sample centers and
does not change surface pressure, cell bounds, or bottom-overflow behavior.
These acquisition and loading changes are implemented locally; see the
[validation record](staging-validation.md) and
[paired ERA5 acceptance](era5-acceptance-results.md). Those accepted staging
results do not validate the new gradient calculation; see its separate
[implementation and validation record](gradient-advection-validation.md).

The base staged cache stores full selected `T`, `w`, and `sp`, but compact
`u_wall` and `v_wall` fields. Its canonical reconstruction can contain missing
interior horizontal velocities. That baseline adapter rejected `T2m`, `u10`, and `v10`; new v3 staging
includes all three.

Consequently, those existing wall-only caches cannot generally supply $G_h$
or the proposed surface-variable experiments. The implemented extension preserves
legacy cache reads while introducing versioned mode, inventory, coverage,
and provenance contracts. A `full-cube` can serve both advection methods; a
`flux-cube` cannot satisfy a full horizontal gradient request. Complete local
fields remain a candidate for bounded reference comparisons. Never fill
missing interior winds with zero or infer them from wall values.

Retain vertical neighbors needed by the derivative before trimming the
integration domain. Preserve original pressure-cell bounds; cropping must not
silently redefine them. Require exact aligned hourly samples for the initial
ERA5 comparison, including derivative padding. Reject gaps and duplicates;
do not manufacture hourly data by time interpolation or timestamp relabeling.

### 3.3 Separate geometry, stencils, and surface information

The [numerical-design register](numerical-design-questions.md) records the
surface sample locations, three-point versus two-point derivatives, collocation
and quadrature, and surface-anomaly questions. The
[gradient implementation plan](gradient-advection-implementation-plan.md) now
proposes their numerical treatment and identifies remaining decisions. Both
distinguish a cut cell containing a valid pressure-level center from an occupied
part of the next lower cell whose center is underground. Staging preserves raw
samples; reconstruction belongs in the calculation layer.

The initial test progression is:

1. Constant and analytic temperature/velocity fields in a fixed, fully
   atmospheric pressure slab, including sign and zero-advection controls.
2. Analytic moving-surface cases with known $B'$ and continuity-consistent
   velocities, including sloping terrain and explicit boundary conditions.
3. Controlled resolution and stencil changes, with horizontal, vertical, and
   time resolution varied separately where suitable inputs exist.
4. Matched real-data cases spanning fully atmospheric layers and surface-cut
   cells, followed by an explicitly specified longer validation sample.

For analytic controls, prescribe compatible thermodynamics or a known forcing
so independent heat-budget error can be evaluated. Include nonzero $B'$ cases;
constant temperature alone cannot exercise that correction.

Keep the inherited pressure-level-only calculation as one reference variant,
including its current behavior for finite underground values. User decision,
2026-12-10: initially use ISCA-EHB-style native horizontal gradients, including
finite underground dependencies, and quantify their affected occupied volume,
signed budget contribution and absolute-contribution percentage as proximate
error estimates. Retain the planned surface-aware vertical gradients. See
[NUM-02-D2](numerical-design-questions.md#num-02-d2-test-simple-horizontal-gradients-before-terrain-reconstruction)
and [implementation plan section 3.5](gradient-advection-implementation-plan.md#35-horizontal-terrain-boundaries-need-their-own-treatment).
Assess these indicators alongside flux-gradient and other numerical
sensitivities before implementing more complex horizontal reconstruction.
They are not measured errors or bounds. Atmospheric-only horizontal stencils
remain later named sensitivities whose weights and partial-cell representation
must be tested together.
Masking values and silently integrating the remaining fraction is insufficient.

Both wall interpolation and volume derivatives require a record of all donor
points relative to local surface pressure. Report weighted atmospheric
coverage, finite coverage, underground-stencil use, and surface-intersecting
wall occupancy separately. A finite pressure-level value is not proof that it
is atmospheric. Review the ISCA-EHB deepest-above-ground donor treatment as a
named candidate, not as an inherited baseline assumption.

The user selected three primary estimates on 2026-12-08:

| Primary estimate | Surface treatment |
| --- | --- |
| Legacy flux, $A_{F0}$ | Surface variables disabled, preserving production behavior |
| Legacy flux with surface information, $A_{Fs}$ | Existing combined temperature/wind adjustment |
| Gradient with surface information, $G_h+G_v+B'$ | Surface information enabled by default with an explicit reconstruction |

All three share $S$, $C$, $\overline T$ and geometry. Preserve $A_{F0}$ and
its residual as the default public budget outputs, and add the other two
estimates and residuals with explicit names. A full-cube load alone does not
switch the numerical method. The earlier small effect of the legacy surface
option is a motivation for testing, not acceptance of its reconstruction.

On 2026-12-10 the user selected NumPy-based method Q first and deferred I until
the rest of the pipeline works; see
[NUM-02-D3](numerical-design-questions.md#num-02-d3-implement-numpy-method-q-first).
The initial comparison therefore has three estimates. The second gradient
method requested in NUM-02-D1 remains a later sensitivity, with compatible
interval gradients and integration proposed for I.

When I is added, keep B', S, C, the mean and physical domain common, and
initially share the native horizontal calculation to isolate vertical-method
sensitivity. Record reconstruction, velocity-placement and quadrature changes.
Conservative identities remain distinct from independent accuracy evidence;
the fully compatible horizontal extension is deferred.

The earlier temperature/wind separation remains a later sensitivity matrix:

| Variant | Surface temperature information | Surface horizontal winds |
| --- | --- | --- |
| Pressure-level reference | No added `T2m` | No added `u10`/`v10` |
| Temperature sensitivity | Add `T2m` | Retain reference treatment |
| Wind sensitivity | Retain reference treatment | Add `u10`/`v10` |
| Combined sensitivity | Add `T2m` | Add `u10`/`v10` |

This sensitivity matrix is additional to the three primary estimates; it is
not a claim that separate temperature/wind switches already exist. The
inherited surface-variable flag adjusts temperature and winds together. Specify independently how each candidate affects wall values,
volume-gradient reconstruction, and $T'_s$ in $B'$. Hold the surface-anomaly
reconstruction used in $B'$ fixed while isolating another effect, then test
its sensitivity separately.

`T2m` and 10 m winds are near-surface diagnostics at different heights. They
are not automatically the temperature and fluid velocity exactly at $p_s$.
The accepted NUM-01-D1 baseline assigns the surface proxies to p_s without
height corrections, explicitly treating the 10 m winds as surface values.
Keep their original height metadata and record that numerical assumption.
Adding them does not guarantee improved closure. During the advection-only
sensitivities, keep $S$, $C$, and $\overline T$ fixed. A later change to the
volume temperature representation is a distinct experiment with its own
reference calculation.

### 3.4 Report distinct notions of closure

Report the following for each named case and method:

- Advection reconstruction: $\epsilon_A$, bias, absolute and normalized RMS,
  maximum error, correlation, and regression slope, with units and coverage.
- Mass consistency: $\delta M$, volume tendency, and per-face mass transport.
- Budget residuals: $D_F$, $D_G$, and their difference, without labeling either
  residual as measured diabatic heating.
- Independent accuracy: analytic truth, known forcing, or a compatible
  independent benchmark where available; include refinement behavior.
- Sensitivity: component, wall, terrain, stencil, surface-field, and
  boundary-motion contributions to the observed changes.

Choose absolute and scale-aware relative tolerances before evaluating the
corresponding real-data result, including treatment of near-zero denominators.
The earlier report's thresholds are historical evidence, not automatic
acceptance criteria for every new case. A very high correlation can coexist
with important amplitude or offset errors.

Keep instantaneous hourly diagnostics primary for numerical equivalence.
For continuity with ISCA-EHB, the proposed accumulated comparison uses the
inclusive lag span from -48 through 0 hours, containing 49 samples. Declare
any alternative windows and their exact sample counts in the experiment
definition. Do not accumulate across missing hours or seasonal/year gaps.

## 4. Stage 2: vertical cancellation and horizontal advection

Using the gradient decomposition, define

$$
Z=C+G_v
=\int_{\mathcal V(t)}\omega
\left(\frac{RT}{c_p p}-\frac{\partial T'}{\partial p}\right)dA\,dp,
\qquad H=G_h.
$$

Quantify cancellation between $C$ and $G_v$, then test the correlation and
regression relationship between $Z$ and $H$. Retain the individual terms and
report amplitude and covariance as well as correlation. In particular,

$$
\operatorname{Var}(Z)=\operatorname{Var}(C)+\operatorname{Var}(G_v)
+2\operatorname{Cov}(C,G_v).
$$

Opposite signs or a negative correlation alone do not demonstrate strong
cancellation. State regression orientation, centering, normalization, sample
population, and the handling of serial correlation and overlapping windows.
Quantify uncertainty with a method appropriate to that dependence.

Keep $B'$ separately visible: it describes boundary motion and is not part of
the proposed $C+G_v$ diagnostic. Likewise, top/bottom fluxes are not generally
identical to $G_v$, nor are lateral fluxes generally identical to $G_h$;
component integration by parts includes continuity and boundary contributions.
Any component-to-face comparison needs its own derived identity.

Carry Stage 1 uncertainty and sensitivity into Stage 2. A relationship that
changes substantially with unresolved surface treatment is provisional. The
combined-integrand expression for $Z$ is an algebraic identity, not independent
validation when it uses the same numerical derivative. Correlation is not a
causal attribution of heating mechanisms.

## 5. Directory structure and module responsibilities

Keep the inherited EHB architecture and add study-specific material in named
subdirectories. This avoids a second copy of the scientific calculation.

| Location | Responsibility | Initial status |
| --- | --- | --- |
| `README.md` | Project entry point and scope link | Added with this draft |
| `docs/flux-gradients-comparison/` | Scope, primary staging implementation plan, numerical-design questions, and supporting investigation | Documentation only |
| `experiments/flux-gradients-comparison/` | Versioned case definitions and comparison matrices, with relative paths or configurable roots | Planned |
| `src/` | Shared operators, gradient/boundary terms, and reusable comparison diagnostics | Inherited; unchanged |
| `src_arco/` | Any required input-cache extensions and coverage validation | Inherited; unchanged |
| `scripts/` | Thin experiment and analysis entry points | Inherited; unchanged |
| `schedulers/flux_gradients_comparison/` | Dedicated Venus research settings, preflight, and submission/worker scripts | Planned; see staging plan |
| `tests/` | Analytic, geometry, regression, and input-contract tests | Inherited; unchanged |
| `results/flux-gradients-comparison/<run-id>/` | Immutable generated budget files, figures, manifests, and validation reports | Planned; ignored |
| `tmp/flux-gradients-comparison/` | Disposable local scratch | Planned; ignored |

Create planned paths only when they contain an actual deliverable. Study case
definitions should separate physical domain and numerical choices from
machine paths and execution resources. Keep input data read-only and outside
Git. Small intentional test fixtures may be tracked with provenance; large
input and generated artifacts may not.

On Venus, all project deployment and data paths use the separate
`ehb-flux-gradients-comparison/` workspace with `development/`, `production/`,
and `campaign-data/` subdirectories. The staging plan defines the new
`EHB_FG_*` configuration and checks that isolate it from the existing project.
Its `production/` directory is for pinned research execution checkouts; it
does not make this branch a production integration branch. Verify the actual
remote location before deployment.

Use one results namespace per run or sensitivity variant and record pairings
in the comparison manifest. Preserve the existing EHB run metadata and
artifact validation contracts. Do not overwrite prior outputs, including
failed or rejected scientific attempts. Track durable runs through command
center before launching them.

## 6. Verification and integration sequence

1. **Project setup:** create the worktree and this scope draft; review the
   initial experiment definitions before calculation edits.
2. **Baseline:** reproduce the pinned face-flux result and freeze its inputs,
   settings, artifacts, and reference checks.
3. **Input staging:** implement the two-mode/raw-surface contract through the
   function-level handoffs in the staging plan, with legacy compatibility and
   separate Venus execution paths. Calculation policies belong to the
   gradient implementation plan, not acquisition preprocessing.
4. **Parallel method:** implement the NumPy Q gradient and boundary operators,
   developing deterministic tests for each section while preserving reference
   storage, compression and default face-flux behavior. Defer I until this
   pipeline works. Plan a separate follow-up audit of whether the tests guard
   independent mathematical and physical expectations under NUM-04-D1.
5. **Stage 1 evidence:** execute the agreed surface and resolution comparisons;
   document both passes and failures against predefined criteria.
6. **Stage 2 evidence:** evaluate vertical cancellation and horizontal
   relationships with the supported operators and declared uncertainty.
7. **Integration review:** assess numerical correctness, reference
   compatibility, reproducibility, runtime and memory behavior, and scientific
   evidence before deciding whether any focused changes should return to
   `production_development_staged`.

Implementation validation uses `dev_env` first, the applicable local quality
gates and full test suite, and representative execution-path checks when
backend behavior changes. Scientific runs require named clean commits, input
identities/checksums, environment and configuration records, and isolated
artifacts. Review figures at their original resolution as well as numerical
summaries. Passing artifact validation does not imply scientific acceptance;
scientific acceptance does not itself authorize integration or retirement.

## 7. Decisions to finalize before implementation or relevant runs

- Initial real-data region, dates, pressure top/bottom, and a longer independent
  validation sample; distinguish a fixed slab from a surface-following volume.
- Exact pilot inputs, including whether to reuse existing complete local core
  fields or acquire both modes through the planned staged extension.
- Exact gradient stencils, any support beyond the agreed one-level vertical
  halo, cut-cell and wall reconstruction, surface-temperature estimator, and
  boundary-motion discretization.
- Minimal output schema and how the validator compares legacy fields alongside
  added diagnostics without concealing metadata differences.
- Analytic cases, refinement levels, acceptance tolerances, and normalization
  scales for Stage 1.
- Stage 2 statistical population, windows, cancellation measures, regression
  orientation, and uncertainty method.

Domain, period, operator, and window choices must be recorded before examining
the primary comparison. Later changes retain the initial result and are
labeled as sensitivity tests or exploratory analyses as appropriate.

Broader Isca experiment management, heatwave attribution, changes to unrelated
retrieval/deployment machinery, and automatic production integration are
outside the present scope. Isca output can be considered later as another
controlled input source through an explicitly scoped adapter.

## 8. Starting implementation references

- [Primary staging implementation plan](staging-implementation-plan.md)
- [Deferred numerical-design questions](numerical-design-questions.md)
- [Supporting data-retrieval investigation](data-retrieval-and-staging.md)
- [Inherited budget derivation](../Eulerian%20Heat%20Budget%20-%20Reformulation.md)
- [Inherited architecture and input/output contracts](../code_outline.md)
- [Existing full-column benchmark strategy](../full-column-benchmarking-strategy.md)
- [Face construction and surface adjustments](../../src/terms.py)
- [Geometry and occupancy weights](../../src/weights.py)
- [Budget assembly](../../src/budget.py)
- [Staged wall-field storage and reconstruction](../../src_arco/selection.py)
- [Staged surface-field restriction](../../src_arco/variables.py)
- [Artifact and reference-run validator](../../scripts/validate_budget_artifacts.py)

These links describe the starting implementation. Future method decisions
must record the exact commits and experiment definitions they apply to.
