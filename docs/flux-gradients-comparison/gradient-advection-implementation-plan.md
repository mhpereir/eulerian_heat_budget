# Gradient advection and surface comparison: implementation plan

Status: initial Q implementation completed locally, 2026-12-10. The
[implementation and validation record](gradient-advection-validation.md)
maps the implemented interfaces, numerical decisions and deterministic evidence.
Method I and new ERA5 gradient acceptance remain separate follow-up work.

Update, 2026-12-17: NUM-05-D3 accepts a surface-top crossing extension with
a clipped boundary tendency and central-time T_s approximation. Section 3.6
records the new contract and warning. See the
[implementation record](surface-top-crossing-validation.md) for code, tests and
regression requirements. Earlier validation remains tied to the initial geometry
restrictions.

Inspected research commit: ba37d4d2c6275d5c1dec03ae5a85a2c6c472ed74, on
project/flux-gradients-comparison. The [staging acceptance](era5-acceptance-results.md)
establishes exact inherited face-budget equality for the two input layouts.
It does not validate a gradient operator or the legacy surface treatment.

This is the primary design contract for the calculation changes. Read it
with the [project scope](project-scope.md), [numerical questions](numerical-design-questions.md),
and [implemented staging contract](staging-implementation-plan.md). Items called
"user decision" are settled requirements; numerical recommendations below are
proposed implementation choices, not evidence of scientific accuracy.

Start with the [existing-function change ledger](#4-existing-functions-to-change-or-preserve)
and [new interfaces](#5-new-functions-and-module-boundaries) for implementation
planning; sections 1-3 define their scientific contract.

User decision, 2026-12-10: start with ISCA-EHB-style horizontal differencing
across terrain and quantify its affected volume and budget contribution as
approximate error indicators. Retain the planned surface-aware vertical
gradients. Section 3.5 and
[NUM-02-D2](numerical-design-questions.md#num-02-d2-test-simple-horizontal-gradients-before-terrain-reconstruction)
supersede the earlier requirement to implement a horizontal terrain fit first.

The subsequent 2026-12-10 boundary-scope decision is recorded in
[NUM-05-D2](numerical-design-questions.md#num-05-d2-limit-initial-boundary-geometries).
Use fixed-pressure bottoms as fully atmospheric closure controls. Keep simple
geometry/tendency checks. NUM-05-D3 below now accepts surface-top crossings;
fixed-slab crossings and actually truncated surface columns remain deferred.

User decisions, 2026-12-10:
[NUM-01-D1](numerical-design-questions.md#num-01-d1-use-surface-proxies-without-height-corrections)
assigns the surface proxies to p_s without height corrections;
[NUM-02-D3](numerical-design-questions.md#num-02-d3-implement-numpy-method-q-first)
selects NumPy-based Q first and defers I until the rest of the pipeline works;
[NUM-04-D1](numerical-design-questions.md#num-04-d1-develop-deterministic-tests-and-audit-their-scientific-coverage)
requires deterministic tests during development and records a later audit of
their mathematical and physical coverage.

## 1. Advection estimates and common budget context

Implement the original three estimates first. The fourth row preserves the
requested later sensitivity and is not part of the initial implementation:

| Stage | Method ID | Advection estimate | Surface information |
| --- | --- | --- | --- |
| Initial | flux_no_surface | $A_{F0}$, inherited anomaly face flux | Existing pressure-level-only production treatment |
| Initial | flux_surface_legacy | $A_{Fs}$, inherited surface-enabled anomaly face flux | Existing combined T2m/u10/v10 adjustment |
| Initial | gradient_surface | $A_{Gs}=G_h+G_v^{(Q)}+B'$ | Surface proxies at p_s; no height correction |
| Deferred | gradient_surface_sensitivity | $A_G^{(I)}=G_h^{(I)}+G_v^{(I)}+B'$; compatible intervals proposed | Same surface inputs and B' when implemented |

Run the three initial estimates from one full-cube load and resolved domain.
Use the simple native horizontal estimate from section 3.5 and the selected
NumPy Q vertical operator. NUM-02-D3 defers I's implementation, configuration,
outputs and acceptance checks until this pipeline works. Retain its design in
section 3.3 for the later sensitivity requested in NUM-02-D1.

When I is added, first hold the horizontal estimate, surface inputs,
kinematic omega anchor, B', mean, S, C, domain and times fixed so Q/I measures
vertical-method sensitivity. A fully compatible three-dimensional interval
operator remains a later extension. Keep the two legacy flux calculations
and default aliases.
Preserve legacy-only execution, including flux-cube input. Loading a full cube
by itself still does not activate a different calculation.

Compute the common context once:

$$
\overline T=\frac{\int T\,dA\,dp}{\mathcal V},\quad
T'=T-\overline T,\quad
S=\mathcal V D_t\overline T,\quad
C=\int\frac{RT\omega}{c_p p}\,dA\,dp.
$$

Reuse exactly the same core inputs, areas, occupied volumes, constants,
$\overline T$, $S$, $C$, time indices and normalization in the three initial estimates.
Apply the same shared-context requirement to any later method I comparison.
Compression retains full $T$; $R$ and $c_p$ are the reference specific gas
constant and specific heat capacity, and $a$ is Earth radius. Changing the
gradient surface policy must not recalculate storage or compression using a
different temperature profile. Here $D_t$ denotes the existing centered
time-difference operator; it is not a parcel derivative.

$$
G_h=-\int\left(\frac{u}{a\cos\phi}\partial_\lambda T'
                    +\frac{v}{a}\partial_\phi T'\right)dA\,dp,\qquad
G_v=-\int\omega\,\partial_pT'\,dA\,dp,
$$

$$
B'=\int_A (T_s-\overline T)q_s\,dA,\qquad q_s=\partial_t p_s.
$$

There is no extra mean-temperature volume-change correction in $B'$.
For a fully atmospheric fixed-pressure slab, $B'=0$. For the accepted
surface-top crossing extension, use $q_{s,b}=D_t\max(p_s,p_t)$ in $B'$
with the central-time T_s approximation in section 3.6. This extension is
implemented under NUM-05-D3; physical q_s retains its definition.

Retain the existing public advection_term and diabatic_term as $A_{F0}$ and
$D_0=S-A_{F0}-C$ in the new comparison mode. Add $D_s=S-A_{Fs}-C$ and
$D_g=S-A_{Gs}-C$ explicitly. The residual values will generally differ even
though their definition, storage and compression are shared.

Keep three signed differences:

$$
\Delta_{\rm surface}=A_{Fs}-A_{F0},\qquad
\epsilon_0=A_{F0}-A_{Gs},\qquad
\epsilon_s=A_{Fs}-A_{Gs}.
$$

Check $D_g-D_0=\epsilon_0$, $D_g-D_s=\epsilon_s$, and
$\epsilon_s-\epsilon_0=\Delta_{\rm surface}$. These are arithmetic checks,
not independent physical-closure tests.

## 2. What the current code actually does

| Current function or behavior | Finding and consequence |
| --- | --- |
| [terms.prepare_advective_faces()](../../src/terms.py) | Calls _adjust_surface_field() separately for T, u and v only when the surface flag is on. Then centers each field between two columns and multiplies the centered temperature and wind. Top and fixed-bottom T/w remain pressure-level samples. |
| terms._adjust_surface_field() | Produces an effective occupied-layer value, not a point sample at the retained pressure coordinate. When the center is atmospheric, it combines a constant upper portion with a linear center-to-surface portion. When the center is underground, it uses the branch described next. |
| Underground-center branch inside _adjust_surface_field() | Averages the next atmospheric level and surface values. This is an occupied-layer mean if the upper cell value is extended to its lower edge, followed by a linear edge-to-surface profile. The comment that the entire cell is underground is inaccurate. Missing upper donors fall back to the surface value without a separate coverage diagnostic. See accepted decision NUM-03-D1 below. |
| Surface flag off | Uses the raw pressure-level T/u/v values. This branch does not contain the separate ISCA-EHB nearest-above-ground donor replacement. Preserve that distinction when reproducing production. |
| [weights.area_weights_vertical()](../../src/weights.py) | Uses the mean of the adjacent columns' effective bottom pressures for wall occupancy. Positive wall weight does not prove that both donors are atmospheric. |
| [budget.calculate_budget()](../../src/budget.py) | Already computes S, C and the mean from unadjusted volume fields. The surface adjustment is confined to advection. This separation should be retained. |
| [io.load_dataset()](../../src/io.py) and run_budget.build_input_requirements_from_cli() | Currently couple loading surface fields to the single legacy calculation flag and always request face winds and the core pressure view. That coupling must change for simultaneous flux and gradient estimates. |
| [grid.determine_domain()](../../src/grid.py) | Adds the horizontal halo and retains the supplied pressure coordinate. It does not separate a gradient support view from the reference core. |
| [integrals.volume_integral_pcoords()](../../src/integrals.py) | Uses a floating-point sum that can skip NaNs. The new method needs an explicit occupied-volume coverage check before summation. |

User decision, 2026-12-09: accept the effective-value discontinuity when a
pressure-level center becomes atmospheric, because the reconstruction gains
another usable sample. Removing this jump is not a prerequisite for the
current comparison. The issue, profile interpretation, one-sided limits and
required characterization are recorded in
[NUM-03-D1](numerical-design-questions.md#num-03-d1-accept-the-donor-switch-discontinuity-for-the-current-stage).
This is a switch between reconstruction rules, not a discontinuity where the
constant and linear portions join within one branch.

Freeze both existing flux algorithms as named references before changing any
surface formula. Add characterization tests and physical diagnostic tests for
the legacy surface branch. Do not silently repair its reconstruction and keep
calling the result the historical surface method. A corrected common
face/volume reconstruction would be a separately versioned sensitivity.

In particular, these estimates do not isolate the derivative formula
alone: the legacy surface face method and the proposed gradient method use
different reconstructions and quadrature. A smaller discrepancy is evidence
to investigate, not proof that one method is the truth.

ISCA-EHB at c4bf0a734586a58f1d58a107d5119d376a651599 has a
src/gradient_advection.py implementation with useful coverage and boundary
diagnostics. Its derivative explicitly permits finite underground samples and
its surface estimator uses pressure levels. The 2026-12-10 decision adopts its
simple horizontal operator as the first experimental policy, with new stencil
exposure diagnostics. It does not adopt its raw-level vertical derivative or
pressure-level-only surface estimator. Treat ISCA-EHB as a read-only reference;
the two inherited EHB face algorithms retain their own existing behavior.

## 3. Proposed numerical contract

### 3.1 Surface samples constrain a reconstruction

Treat T2m/u10/v10 as samples associated with their horizontal columns.
They are neither lateral-wall values nor pressure-cell averages. Their nominal
heights are different: 2 m for temperature and 10 m for wind.
[ECMWF's ERA5 parameter definitions](https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5+data+documentation)
identify those quantities and units.

User decision, 2026-12-10,
[NUM-01-D1](numerical-design-questions.md#num-01-d1-use-surface-proxies-without-height-corrections):
use the near_surface_proxy policy for the initial gradient experiment:

$$
T_s\approx T_{2m},\quad u_s\approx u_{10},\quad v_s\approx v_{10}
\quad\hbox{assigned to the reconstruction boundary }p=p_s.
$$

This is an approximation to the boundary state, not a claim that the
diagnostics are located exactly at ground pressure. Preserve the actual height
metadata and report this assumption. In particular, treat the 10 m winds as
surface values with no height adjustment. Do not apply lapse-rate, log-wind
or pressure-height corrections to these proxies in this implementation.
No height-aware reconstruction is required to begin.

Subtract the common mean from both native T and the surface-temperature proxy.
Keep the raw loaded arrays immutable. Boundary values, reconstructed point
values, cell-mean integrands and wall-effective values must have distinct names.

### 3.2 Fluid omega at the surface is another required reconstruction

User decision, 2026-12-09: use the kinematic fluid-pressure velocity at the
surface for the advection boundary reconstruction. See
[NUM-05-D1](numerical-design-questions.md#num-05-d1-use-kinematic-fluid-omega-for-surface-advection).
No surface omega field is supplied by the three new surface variables.

Use $q_s=\partial_t p_s$ for boundary motion; this is the quantity called
$\omega_s$ in the earlier boundary-motion notation. Label the distinct fluid
value explicitly. Using the selected effective surface winds, the accepted
kinematic relation is

$$
\omega_{\mathrm{fluid},s}^{\mathrm{kin}}=q_s+
\frac{u_s}{a\cos\phi}\partial_\lambda p_s+
\frac{v_s}{a}\partial_\phi p_s.
$$

This follows from equality of fluid and boundary normal velocities, the same
impermeability condition used in the Reynolds cancellation. It does not equate
their pressure-coordinate components when horizontal flow crosses surface-
pressure contours. The initial fully occupied case uses $q_s$ in $B'$.
NUM-05-D3 uses the separate $q_{s,b}$ in $B'$ for the crossing extension;
physical q_s and the fluid-omega formula above stay unchanged.

Use native atmospheric omega inside the column and this anchor only when
reconstructing the surface interval. Do not replace all column omega values
or modify compression to enforce continuity. A column with $p_s\le p_t$
has no occupied vertical interval and no G_v contribution. Computing a
surface-omega diagnostic there must not create a velocity anchor at p_t.

Retain the difference between the kinematic anchor and an independently
extrapolated native-omega estimate as a diagnostic. The kinematic condition
holds by construction for the anchor; that is not independent validation.
Its use with 10 m wind proxies is part of the boundary-state approximation.

### 3.3 Interior derivatives and available support

#### Method Q: point derivatives on unequal spacing

User decision NUM-02-D3: implement Q using numpy.gradient for the initial
vertical method. Use nonuniform-coordinate derivatives in the atmospheric
interior, evaluated at native pressure-level points.
Use longitude/latitude in radians and the spherical metric above.
[NumPy's gradient API and nonuniform-grid derivation](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html)
is a useful formula reference. Physical donor validity remains required for
vertical reconstruction. The initial horizontal exception is explicit in
section 3.5 and requires tracking every underground dependency.

The selected interior formula is the derivative of the quadratic
interpolating three point samples. For increasing pressures define

$$
h_-=p_i-p_{i-1},\qquad h_+=p_{i+1}-p_i,\qquad h_-,h_+>0.
$$

Then

$$
\left.\frac{\partial T'}{\partial p}\right|_{p_i}
\approx
-\frac{h_+}{h_-(h_-+h_+)}T'_{i-1}
+\frac{h_+-h_-}{h_-h_+}T'_i
+\frac{h_-}{h_+(h_-+h_+)}T'_{i+1}.
$$

Equivalently, use the weighted neighboring slopes:

$$
\left.\frac{\partial T'}{\partial p}\right|_{p_i}
\approx
\frac{h_+}{h_-+h_+}\frac{T'_i-T'_{i-1}}{h_-}
+\frac{h_-}{h_-+h_+}\frac{T'_{i+1}-T'_i}{h_+}.
$$

The formula is exact for quadratic profiles and has truncation error
$O(h_-h_+)$ for a sufficiently smooth field as both spacings shrink. When
$h_-=h_+=h$, it reduces to $(T'_{i+1}-T'_{i-1})/(2h)$. It estimates a point
derivative at $p_i$, so interior omega remains collocated without midpoint
regridding. The simple outer-point secant divided by $p_{i+1}-p_{i-1}$ is not
generally a quadratic-exact derivative at $p_i$ when the spacings differ.

Use pressure in Pa to obtain K Pa-1. Increasing order here is explanatory;
implementation must preserve derivative signs under reversed coordinate order,
using consistently signed spacings or a checked reorder. Apply the same
coordinate-aware differentiation to longitude/latitude at constant pressure,
then apply the spherical metric factors. This interior formula does not choose
the reconstruction for a cut cell or turn a legacy layer mean into a point
sample. For one-sided stencils, derive weights at the intended evaluation point
from the same local interpolating polynomial. NumPy supplies the native-point
formula and its one-sided boundary variants; do not implement a competing
custom finite-difference weight solver for Q.

For a supported vertical profile, call
numpy.gradient(theta, p_pa, axis=pressure_axis, edge_order=2), supplying
float64 temperatures and the actual pressure coordinates in Pa. Do not use
unit index spacing or the default first-order edge option. Require at least
three distinct supported nodes for this call. With only two supported nodes,
use the explicitly declared linear boundary slope (or edge_order=1 on that
two-node profile), recording the reduced order. Never silently downgrade an
unsupported three-point request.

Select and validate atmospheric donors before this vertical call; NumPy
does not apply the terrain policy. Preserve pressure ordering, missing-data
and near-coincident-node checks in the wrapper. At partial-cell quadrature
points, use the derivative of the declared boundary reconstruction: NumPy's
native-node derivative does not itself supply values at arbitrary new nodes.

Near-coincident samples can amplify input errors despite the formal order of
accuracy; retain the conditioning policy below. Exact-rational algebra checks
on 2026-12-09 verified both displayed forms for constant, linear and quadratic
profiles on uneven, reversed and uniform pressure triples. These checks do not
constitute implementation tests or ERA5 acceptance.

A vertical reconstruction donor must be finite and satisfy its own column's
$p\leq p_s$ condition. For the initial horizontal policy, finite underground
samples remain usable only as flagged approximations under section 3.5.
Integration occupancy, atmospheric donor status and finite coverage are
different masks.

Use the existing full-cube support view and its core mapping. One acquired
native level on each vertical side remains the minimum acquisition contract,
clipped at 1000/1 hPa. Native-all inputs can provide more atmospheric donors;
compact inputs must fail clearly if the chosen boundary stencil cannot be
formed. Never invent a source level, silently expand the domain, or repeatedly
add padding.

For method Q's vertical operator, use three-point one-sided derivatives where
a centered stencil lacks a valid neighbor but three suitable atmospheric
samples exist. A declared two-point linear vertical boundary reconstruction
is allowed where only two independent samples exist. Its derivative is
constant on its interval and can be evaluated at the chosen quadrature
locations. This does not require a global midpoint grid.

Record stencil type, order, donor pressures/distances and conditioning.
Specify and test a deterministic near-coincident-donor rule while developing
this operator: raw pressure-level and surface proxy values can approach the same pressure without
having equal temperatures. Exact duplicates cannot both enter an interpolating
stencil. The proposed rule gives the boundary constraint priority and uses a
well-separated atmospheric donor. Set and record the separation/conditioning
rule during implementation using deterministic analytic and perturbation
tests, before applying it to real data. These engineering choices do not block
independent configuration, geometry or horizontal work.

#### Method I: compatible interval gradients

Deferred under NUM-02-D3 until the rest of the Q-based pipeline is working.
The formulas and interfaces in this subsection are retained design material,
not initial implementation or acceptance requirements.

User decision NUM-02-D1 requested a second gradient method. The recommendation
is a finite-volume interval gradient paired with compatible velocity averaging
and integration. The method is a proposal, not an accepted implementation.
Conservation here concerns a discrete integration-by-parts identity; it is not
a property obtained by changing derivative coefficients alone.

When revisited, first implement this compatible operator vertically and
combine it with the same native horizontal estimate used by Q. Its
one-dimensional identity remains testable, but that combined budget
must not be labeled a fully conservative three-dimensional scheme. The
horizontal extension and terrain reconstruction described below are deferred
until the simpler horizontal experiment has been assessed.

For an occupied pressure interval $I=[p_a,p_b]$ of positive thickness, let
$\theta=T'$ and reconstruct endpoint values from valid atmospheric/surface
samples. The interval-average gradient is

$$
g_I=\frac{\theta_b-\theta_a}{p_b-p_a}.
$$

For piecewise-linear temperature and omega on that interval,

$$
\omega_I=\frac{\omega_a+\omega_b}{2},\qquad
G_{v,I}=-A_I\,\omega_I\,g_I\,(p_b-p_a)
       =-A_I\,\omega_I(\theta_b-\theta_a),
$$

where $A_I$ is the horizontal area associated with the column. This is exact
for the chosen linear reconstructed fields on the interval; it is not a claim
of exactness for an arbitrary underlying atmospheric profile. The gradient is
an interval average, not a derivative at an unchanged native center.

The unweighted integral telescopes when endpoint values are shared. More
importantly for variable omega, define $\theta_I=(\theta_a+\theta_b)/2$; then

$$
\omega_I(\theta_b-\theta_a)+\theta_I(\omega_b-\omega_a)
=\omega_b\theta_b-\omega_a\theta_a.
$$

Summing connected intervals gives, per unit column area,

$$
-\sum_I\omega_I\,\Delta\theta_I
=-[\omega\theta]_{\rm top}^{\rm bottom}
 +\sum_I\theta_I\,\Delta\omega_I.
$$

This is the discrete counterpart of integration by parts. In three dimensions,
the corresponding velocity-divergence contribution must be retained and
measured. It vanishes for a compatible discretely divergence-free velocity field;
ERA5 continuity must not be assumed exact or forced by altering the winds.
A face-difference gradient multiplied by unrelated center velocities does not
have this guarantee.

This recommendation follows the finite-volume and compatible-operator approach:
[Gauss gradients](https://doc.openfoam.com/2306/tools/processing/numerics/schemes/gradient/rtm/Gauss/)
use boundary values, while
[summation-by-parts operators and quadrature](https://arxiv.org/abs/1103.5182)
pair differentiation and integration to reproduce integration-by-parts
identities. The identity above is the explicit one-dimensional proposal; it
does not assert that an arbitrary three-dimensional cut-cell operator already
has a summation-by-parts property.

Implementation constraints:

- Partition the existing occupied cells at native reconstruction nodes and
  physical boundaries. Split further wherever a reconstruction changes segment.
  All pieces must sum to the original occupied pressure-volume measure. This
  creates auxiliary interval locations, without regridding the stored input
  cube or changing the mean, S or C quadrature.
- Evaluate both temperature and velocity from their declared profiles at the
  same endpoints. Neighboring pieces share one endpoint value. A surface
  endpoint uses the same temperature proxy and accepted kinematic omega as Q;
  no raw underground donor or legacy layer mean becomes a point observation.
- Compute the interval integral directly from $-A_I\omega_I\Delta\theta_I$.
  Avoid dividing by a tiny thickness only to multiply it back immediately.
  Zero-depth pieces contribute nothing. This algebra does not resolve noisy
  or contradictory near-coincident inputs; their conditioning policy remains.
- In the later three-dimensional extension, extend the paired operator to both
  horizontal directions using metric-weighted transports and constant-pressure
  comparisons. With radians and
  $J=a^2\cos\phi$, the coordinate flux components are $a u$,
  $a\cos\phi\,v$ and $J\omega$ for longitude, latitude and pressure. Metric
  factors must participate in the same discrete identity as the quadrature.
- For that later extension, first establish the full operator on the fixed
  atmospheric slab, then derive its surface-cut extension. Closed/shared
  interfaces, ground-normal geometry,
  discrete continuity and the moving-boundary term must agree. Preserve the
  common volumes and legacy wall references. If their existing conventions
  cannot support the required identity, record the geometry conflict rather
  than silently modifying the shared budget or claiming full conservation.
- Keep the common $B'$ explicit in $A_G^{(m)}=G_h^{(m)}+G_v^{(m)}+B'$. Record
  any ground-boundary compatibility defect separately, using the same surface
  inputs for Q and I.

The comparison measures sensitivity to the complete derivative, reconstruction
and integration choice. It is not a change of stencil coefficients at otherwise
identical evaluation points. Do not claim that method I is more accurate from
conservation alone; measure local analytic error, refinement and surface
sensitivity as well as global closure.

Keep a matched vertical endpoint-flux diagnostic for the future vertical I operator.
The later full boundary-flux diagnostic must use I's own endpoint states
and geometry. Agreement with a matched flux, after the diagnosed continuity
and boundary terms, is an algebraic verification. It is not independent
scientific validation and is not guaranteed against the two unchanged legacy
flux reconstructions. Never define method I as a legacy flux minus B'.

Exact-rational checks on 2026-12-09 confirmed the one-dimensional product
identity, variable-omega telescoping, constant-field preservation,
constant-omega boundary balance and subdivision invariance for linear profiles.
The three-dimensional geometry, cut cells and real-data behavior remain to be
implemented and validated.

### 3.4 Preserve the occupied part of both surface-cell cases

For each core cell define the occupied interval $[p_a,p_b]$ using original
bounds, the control-volume top/bottom, surface pressure and the shared overflow
policy. Its pressure thickness must equal the thickness represented by
V_cell times W_volume divided by horizontal area.

The profile and quadrature rules below apply to vertical advection in the
first experiment. Horizontal advection uses native-center T'/u/v and these
same occupied-volume weights under section 3.5, including flagged underground
centers. Do not silently apply the vertical reconstruction to horizontal
inputs or require a horizontal terrain fit to implement this stage.

| Case | Required behavior |
| --- | --- |
| Surface cuts a cell with an atmospheric pressure-level center | Retain the valid center as a donor and use the surface constraint. Integrate only the occupied interval. |
| Surface lies in the next cell but that cell's center is underground | Retain this cell's positive occupied volume. Reconstruct its state from atmospheric donors above it and the surface constraint; never use its raw underground center. |
| Surface below the lowest native sample/cell edge | Treat as the separate overflow case. Use the recorded geometry policy and surface anchor, without inventing a pressure-level observation below 1000 hPa. |
| Zero occupied depth | No contribution and no donor requirement for that cell. |

Propose a cell-mean vertical-advection integrand for partial/overflow cells,
obtained from two-point Gauss quadrature over their occupied pressure interval:

$$
p_{\pm}=\frac{p_a+p_b}{2}\pm\frac{p_b-p_a}{2\sqrt3}.
$$

Evaluate omega and the vertical temperature-anomaly gradient at the same
locations, then average their products. Do not multiply a layer-mean velocity by a
derivative evaluated at an unrelated pressure. Split the quadrature interval
where the chosen reconstruction changes polynomial segment.

Use a linear atmospheric-to-surface profile as the first boundary reconstruction;
retain the three-point interior derivative. Compare a quadratic surface-profile
sensitivity after the linear version passes its analytic tests. If the
boundary policy overrides an otherwise available interior stencil, record it.

The accepted donor-switch jump in
[NUM-03-D1](numerical-design-questions.md#num-03-d1-accept-the-donor-switch-discontinuity-for-the-current-stage)
need not be smoothed away when incorporating a newly atmospheric sample. Keep
the selected point/profile reconstruction explicit and characterize its switch
behavior; acceptance of a layer-mean jump does not assign that mean to a native
pressure-level point or settle the remaining gradient choices.

Keep the nominal level coordinate and cell IDs unchanged; evaluation pressures
are auxiliary reconstruction coordinates. In Q, full interior cells retain
the native-point vertical quadrature initially. The deferred method I would
use its paired vertical interval integration throughout. Those quadrature
differences retain the same physical volume and shared S/C. It is not a
globally second-order quadrature claim on every nonuniform cell; measure
convergence separately.

### 3.5 Horizontal terrain boundaries need their own treatment

#### First experiment: native horizontal gradients with exposure diagnostics

User decision, 2026-12-10, recorded in
[NUM-02-D2](numerical-design-questions.md#num-02-d2-test-simple-horizontal-gradients-before-terrain-reconstruction):
test the simple ISCA-EHB horizontal treatment before implementing more complex
terrain interpolation. Resolve and record the horizontal policy as
native_horizontal_with_terrain_exposure.

Differentiate the supplied native pressure-level T' along longitude/latitude
at constant pressure, with the spherical metric and existing horizontal halo.
Match ISCA-EHB's centered coordinate derivative at core points, using the
actual coordinate spacing. Retain finite underground neighbors; do not replace
them with above-ground donors, switch stencils at terrain, fit a surface patch,
or difference neighboring T2m samples as isobaric temperatures.

Form the horizontal integrand from native T'/u/v at the nominal cell pressure,
then multiply by the shared occupied-volume weights. A fully buried cell has
zero integration weight but can still supply a derivative donor to an occupied
neighbor. A partially occupied cell with an underground nominal center retains
its occupied volume and is flagged. This is an explicit approximation to the
horizontal term; it does not change the surface-aware vertical profile,
kinematic omega anchor, B', common mean/S/C, geometry or legacy flux methods.

No raw NaN/Inf becomes usable because the policy permits underground values.
Required missing derivatives or winds over positive occupied volume still
invalidate the integral. Missing surface pressure or geometry must not be
classified as atmospheric. Preserve finite coverage separately from terrain
exposure, and never zero or discard an affected cell to improve closure.

#### Affected cells and approximate error indicators

Build directional masks from the actual derivative dependencies, including
halo donors and their own column/time surface pressures. Mark an occupied
cell when a used temperature donor satisfies $p>p_s$, or when its native
temperature/wind center is underground. Retain zonal and meridional flags and
the reason for each flag. The union mask $m_i$ counts a cell once even when
both directions are affected. These masks must be generated with the operator,
not inferred solely from whether the evaluation cell's center is atmospheric.

For occupied pressure-volume $\Delta\mathcal V_i$ in m2 Pa, define

$$
g_{h,i}=-u_i(\partial_xT')_i-v_i(\partial_yT')_i,\qquad
G_h=\sum_i g_{h,i}\Delta\mathcal V_i.
$$

Save the following at each budget time:

$$
f_V=100\frac{\sum_i m_i\Delta\mathcal V_i}
                 {\sum_i\Delta\mathcal V_i},
$$

$$
G_{h,\mathrm{affected}}=\sum_i m_i g_{h,i}\Delta\mathcal V_i,\qquad
G_{h,\mathrm{unaffected}}=\sum_i(1-m_i)g_{h,i}\Delta\mathcal V_i,
$$

$$
f_{\mathrm{abs}}=
100\frac{\sum_i m_i\lvert g_{h,i}\rvert\Delta\mathcal V_i}
         {\sum_i\lvert g_{h,i}\rvert\Delta\mathcal V_i}.
$$

Require the exact partition, within floating-point tolerance,
$G_h=G_{h,\mathrm{affected}}+G_{h,\mathrm{unaffected}}$.
Save the affected and total absolute sums as well as their ratio so later
aggregation can reproduce it. Take absolute values before spatial summation
and before temporal averaging. Retain the zonal/meridional contributions and
their absolute sums so cancellation within $g_h$ is visible as well.

Interpret $f_V$ and $f_{\mathrm{abs}}$ as proximate error estimates accepted
for this first experiment, with the more precise metadata description
"affected-volume/contribution indicator; not a measured error or bound".
$f_{\mathrm{abs}}$ is a percentage of absolute horizontal advection, not of
storage or of the signed total budget. The affected contribution can be
correct, wrong, or underestimated; no known reference gradient is supplied by
these flags. A small affected volume alone does not bound the error.

Do not use $100G_{h,\mathrm{affected}}/G_h$ as the primary percentage: net
advection can cross zero or cancel, making that ratio arbitrarily large.
If saved, label it as a signed contribution ratio, permit values outside
0-100%, and suppress it below a predeclared denominator scale. Report
$f_{\mathrm{abs}}$ as undefined when its denominator is zero, with the zero
absolute sum recorded; a zero admitted volume invalidates the budget.
Missing required contributions invalidate contribution ratios rather than
producing percentages from a silently reduced volume.

Compare affected contributions, flux-gradient differences and independently
estimated time-differencing/discrete-integration sensitivities in common units,
for example K h-1 after the same volume normalization. Any percentage of a
budget-wide scale must name a fixed, predeclared reference, such as RMS storage
over the selected period. Preserve hourly evidence alongside any declared
49-sample average; compute temporal fractions from their saved numerators and
denominators, not an unweighted average of percentages.
The inherited mass-closure advection_error is a separate diagnostic, not a
measurement of all time/discretization error. With other terms fixed, a change
in horizontal advection changes the diagnosed residual by its negative.

Use these results to assess whether the terrain approximation warrants a
more elaborate scheme relative to the other numerical sensitivities. No
numerical threshold or ERA5 acceptance result is established by this decision;
retain the first result and predeclare any subsequent comparison policy.

#### Deferred atmospheric reconstruction

The former first-stage proposal remains a later option. At an evaluation
pressure, prefer atmospheric same-pressure donors with centered/one-sided
stencils. Neighboring surface temperatures at different pressures must never
be differenced as though they were isobaric. For insufficient neighbors, the
candidate local fit is

$$
T'(x,y,p)\approx b_0+b_x(x-x_q)+b_y(y-y_q)+b_p(p-p_q).
$$

Use atmospheric samples and surface constraints at their actual pressures,
scaled coordinates, deterministic donor selection and QR/SVD rank/condition
checks. The proposed exact local surface anchor, other observations, weights
and neighborhood still require review. A future Q patch would supply all
three temperature-gradient components at its quadrature point, including
$b_p$; a future I extension must instead preserve compatible shared endpoints
and integration. Neither is part of the initial horizontal policy.

These fits and their conditioning thresholds are not prerequisites for the
first experiment. If pursued, version the policy separately, preserve the
initial results, test atmospheric-only donor invariance and report fitted
volume and contributions. Unsupported future fits must report invalid
coverage rather than silently omit occupied volume.

### 3.6 Boundary motion must match the represented domain

User decision, 2026-12-10:
[NUM-05-D2](numerical-design-questions.md#num-05-d2-limit-initial-boundary-geometries).
The principal use of a fixed pressure-level bottom is a fully atmospheric
closure control. The initial implementation supports the two cases below,
using simple geometry guards and the existing centered-hourly derivative.
The 2026-12-17 NUM-05-D3 extension below additionally accepts surface-top
crossings with an explicit temperature approximation, now implemented. General crossing-time interpolation and quadrature remain deferred.

#### Fixed-pressure atmospheric control

Require $p_s>p_b>p_t$ for every required core/wall-halo column and every
supplied time contributing to an output, including the time-difference
endpoints. Check the actual gradient donors are atmospheric as well; unused
levels in a native-all input cube are not part of this control's stencil.
Surface pressure may vary while remaining safely below the fixed bottom in
physical height.

For the fixed horizontal footprint, pressure-coordinate volume is

$$
\mathcal V=(p_b-p_t)\sum_i A_i,\qquad D_t\mathcal V=0,\qquad B'=0.
$$

Check represented volume against this constant geometric volume and its
time derivative against zero. Do not require it to follow surface pressure:
$\int_A D_t p_s\,dA$ may be nonzero below a fixed slab. This is pressure-volume
in m2 Pa, not geometric volume in m3.

Retain the existing open bottom-face advection in pressure_level mode,
including its sign and atmospheric mask. No new bottom-flux implementation
is needed. In the gradient formulation the corresponding transport is already
represented by G; do not add the face contribution to G a second time.

#### Fully represented surface-following volume without top crossings

Require $p_s>p_t$ over the represented footprint at all supplied times used by
the diagnostic and retain the complete depth to the surface. Enable bottom
overflow when needed to represent that depth; a disabled overflow flag is
acceptable when no column is actually truncated. Use the same geometry and
overflow setting for all compared estimates.

Check each represented column depth against $p_s-p_t$, and check

$$
\mathcal V=\sum_i A_i(p_{s,i}-p_t),\qquad
D_t\mathcal V=\sum_i A_i D_t p_{s,i}.
$$

This is the volume-change versus surface-pressure-change check. Use the same
areas, time stencil and alignment on both sides. Compute $q_s=D_t p_s$ and
$B'=\sum_i A_i(T_{s,i}-\overline T)q_{s,i}$ with the planned surface proxy.
Keep represented-depth tendency as a geometry diagnostic; do not redefine
physical q_s to hide missing depth.

Reuse compute_domain_volume(), compute_true_domain_volume(), the existing
domain_volume/domain_volume_true and dV_dt/dV_dt_true diagnostics, and the
shared budget context. Keep a direct area-weighted surface-pressure tendency
check for the surface case. Set geometry-comparison tolerances from numerical
precision, not from agreement between advection methods. No new time scheme
or general moving-boundary framework is required.

#### Accepted extension: surface-top crossings with a T_s approximation

User decision, 2026-12-17:
[NUM-05-D3](numerical-design-questions.md#num-05-d3-allow-surface-top-crossings-with-a-clipped-boundary-tendency).
Resume comparison on the historical PNW Bartusek surface-to-700 hPa domain,
using the same 2021 extended-summer inputs and shared flux-budget context.
Preserve the rejected 700 hPa pilot and accepted 650 hPa outputs separately.
The following is the implemented contract. Deterministic validation and the
matched surface-650 regression do not establish crossing accuracy in real data.

For a surface-pressure bottom, define

$$
p_{s,b}=\max(p_s,p_t),\qquad q_{s,b}=D_t p_{s,b},\qquad
\Delta p=\max(p_s-p_t,0).
$$

Name the separate tendency `q_s_b`; clip all input times before applying the
existing centered-hourly derivative. Require the represented depth to equal
$\Delta p$, and verify $D_t\mathcal V=\sum_j A_jq_{s,b,j}$ with the same areas,
stencil and roundoff tolerances. Preserve the actual input surface pressure.
The total occupied volume must remain positive at all required times.

Use the central-time surface proxy even when that surface lies outside the
domain:

$$
B'(t_i)\approx\sum_j A_j
  [T_{s,j}(t_i)-\overline T(t_i)]q_{s,b,j}(t_i).
$$

Do not add a central-time occupancy mask to this expression. A column empty
at $t_i$ can still have a nonzero `q_s_b` because its stencil includes the loss
or gain of atmosphere. If the whole stencil is empty, `q_s_b` and its $B'$
contribution are zero. No crossing-temperature interpolation or additional
mean-temperature term is introduced for this experiment.

**Approximation warning:** when terrain is substantially above the top in
altitude ($p_s$ substantially below $p_t$), $T_s$ during a crossing stencil may
poorly represent the temperature of the atmosphere gained or lost inside the
volume. Significant errors can result with large temperature contrasts or
extensive crossings. A persistently empty column still contributes zero $B'$.
Record the approximation and crossing exposure; pressure separation and
affected area are indicators, not measured heat-budget error bounds.

Keep $q_s=D_t p_s$ and pressure slopes unchanged in
$\omega_s^{\mathrm{kin}}=q_s+\mathbf v_{h,s}\cdot\nabla_h p_s$.
Use `q_s_b` only in $B'$ and the associated volume-tendency check. No occupied
interval exists where $p_s\le p_t$, so $G_v$ is zero there and no vertical
reconstruction is needed. Surface omega may be computed on the input grid
for diagnostics, but must not be used as an artificial top-face anchor.
Occupied columns within a crossing stencil still use physical surface omega.
Preserve native horizontal terrain-donor behavior and the legacy face masks.

Implementation targets for this extension:

- `gradient_advection.validate_comparison_inputs()` and
  `validate_comparison_geometry()`: allow empty columns only for a
  surface-pressure bottom; compare depths with max(sp - top, 0). Preserve
  fixed-slab, complete-depth, finite-input and positive-total-volume checks.
- A separate boundary-motion helper and `compute_gradient_advection()`:
  calculate q_s_b, assemble B' with T_s(t_i), and check the clipped-volume
  tendency. Keep `compute_surface_omega()` on physical sp and q_s.
- `surface_reconstruction._classify_vertical_columns()` and
  `vertical_block_integrands()`: bypass profile/donor requirements for empty
  columns before reconstruction. Preserve the occupied-column operator and
  return zero vertical-integral contributions for empty columns.
- Boundary/reconstruction diagnostics: distinguish empty columns and crossing
  stencils from occupied reconstruction. Record the temperature approximation
  and its affected contribution without treating exposure as a measured error.

Terrain-intersecting fixed slabs, surface/fixed-bottom crossings and actually
truncated surface columns remain deferred. Ordinary native-center crossings
remain supported. Keep the centered-time product-rule diagnostic separate;
the new volume identity does not establish exact heat closure. Reuse native-all
inputs only after the usual request/capability checks, without rewriting the
acquisition identity. Implementation details and the separate regression requirements are recorded
in [surface-top crossing validation](surface-top-crossing-validation.md).

## 4. Existing functions to change or preserve

| File and current functions | Planned change and acceptance boundary |
| --- | --- |
| [src/specs.py](../../src/specs.py): InputRequirements, SurfaceBehaviour | Preserve legacy meanings. Add immutable AdvectionComparisonSpec and GradientAdvectionSpec recording native_horizontal_with_terrain_exposure, vertical method Q with the NumPy backend, and near_surface_proxy with no height correction. I is unsupported initially. Resolve the input union and keep overflow a shared geometry setting. |
| [src/cli.py](../../src/cli.py): build_arg_parser(); [scripts/run_budget.py](../../scripts/run_budget.py): build_surface_behaviour_from_cli(), build_input_requirements_from_cli(), main() | Add an explicit comparison preset for the two legacy flux estimates and Q with surface proxies. Preserve legacy behavior outside that preset. Reject requests for unimplemented I and conflicting legacy-global/comparison flags; do not silently substitute Q. |
| [src/io.py](../../src/io.py): load_dataset(), _load_local_era5(), _load_arco_era5() | Load surface fields from the union of method requirements, independent of which result remains the legacy default. Retain alignment, units, hourly time and cleanup contracts. Validate the new requirements for all supported adapters. |
| [src/validate.py](../../src/validate.py): validate_input_requirements() | Keep raw field/coverage validation and add calculation-view checks. Interior winds must be real full-cube coverage. Require atmospheric donors for vertical reconstruction. The initial horizontal policy admits finite underground dependencies with explicit flags; positive-weight missing data still fail. |
| [src/grid.py](../../src/grid.py): determine_domain() | Retain its reference behavior. Add a wrapper producing a core domain, a core wall halo and a pressure/horizontal support view with exact index mappings. Build bounds once and never integrate the support-only cells. |
| [src_arco/selection.py](../../src_arco/selection.py): vertical_coverage_indices(), select_staging_vertical_extent(); [src_arco/cache.py](../../src_arco/cache.py): _select_cached_coverage() | Reuse the existing validated core/support mapping. If a source-neutral core selector is extracted, keep one authoritative overlap rule and prove legacy selection unchanged. No staging schema or raw cache rewrite is required. The reconstruction functions are in selection.py, not section.py. |
| [src/weights.py](../../src/weights.py): volume_weights(), area_weights_vertical(), _interval_overlap_fraction() | Preserve reference formulas and mean-adjacent-pressure wall geometry. Add an occupied-interval helper and verify its depths reproduce the existing weights, including overflow. Changes to wall geometry are separately named experiments. |
| [src/terms.py](../../src/terms.py): _trim_advective_state(), _adjust_surface_field(), prepare_advective_faces(), compute_advective_term() | Reuse for the two legacy flux calls with separate SurfaceBehaviour values. Add a small wrapper and reconstruction/donor diagnostics without changing their values. Correct misleading descriptions and characterize limitations. Do not pass legacy layer-effective values to the new gradient routine. |
| [src/integrals.py](../../src/integrals.py): area_integral(), volume_integral_pcoords() | Leave the reference route numerically unchanged. Add strict covered-integral helpers for new operators: zero-weight NaNs are harmless; positive-weight missing values invalidate the result. |
| [src/budget.py](../../src/budget.py): calculate_budget() | Build shared geometry, mean, S and C once; evaluate both reference flux variants and Q; assemble the three explicit residuals, flux-gradient differences and diagnostics. Compute native horizontal advection, its exposure diagnostics and B' once. I is deferred. |
| [src/run_outputs.py](../../src/run_outputs.py): write_run_info(), write_production_manifest(), write_budget_result() | Record Q, numpy.gradient and the NumPy version, pressure units/edge order, surface proxies at p_s with no height correction, reconstruction/quadrature/boundary policy, coverage and exposure denominators. Preserve source height metadata. Keep immutable outputs and support/core provenance; do not emit placeholder I results. |
| [scripts/validate_budget_artifacts.py](../../scripts/validate_budget_artifacts.py): _validate_dataset(), _compare_reference(), validate_run() | Add an explicit comparison profile and declared legacy-variable projection. Preserve strict numerical/coordinate checks; additions must not force identical variable inventories with an old reference. Check new identities, exposure partitions/percentages, units, method configuration and finite coverage separately. Nonzero horizontal exposure is permitted by the initial policy; vertical underground use is not. |
| [src/plot_diagnostics.py](../../src/plot_diagnostics.py) | Add the two legacy flux estimates and Q, its Gh/Gv/B' decomposition, differences and coverage with common normalization. Show affected-volume percentage, signed affected/unaffected contributions and absolute-contribution percentage as approximate error indicators. I panels are deferred. Retain existing default budget figures. |
| [scripts/flux_gradients_project.py](../../scripts/flux_gradients_project.py): _configuration(), _worker() | Replace the comparison preset's single surface boolean with resolved per-method settings and full-cube capability checks. Keep backward compatibility for accepted staging runs, the isolated research paths and commit/hash guards. Do not alter production authority. |

The functions compute_storage(), compute_T_domain_average(),
compute_adiabatic_term(), compute_domain_volume(), compute_true_domain_volume()
and the centered time derivative remain the numerical reference. Extracting
shared orchestration must not change their formulas or reduction order.

The inherited incorrect derived-variable attributes found during acceptance
need a separate, explicit metadata correction. New fields must have correct
units from their first implementation. If old attributes are corrected in this
phase, version and test the precise old/new metadata mapping separately from
the exact numerical reference check. Never globally ignore units to make a
comparison pass.

## 5. New functions and module boundaries

Names below are the design interfaces. The validation record maps them to the
implemented functions, including the bounded single-column profile kernel.
Rows marked Deferred are retained design notes and are not required for the
initial Q pipeline, its output schema or its acceptance tests.

| Module | New function | Purpose |
| --- | --- | --- |
| src/grid.py | build_budget_views(ds, request, requirements) | Return reference core/halo plus gradient support and a checked core mapping; preserve original bounds and zero contribution from support-only cells. |
| src/weights.py | occupied_pressure_intervals(ds, domain, geometry_policy) | Return top/bottom/depth, atmospheric-center masks, surface-cell class and overflow flags on core cell IDs. |
| src/budget.py | build_budget_context(core, halo, domain, geometry_policy) | Construct the common mean, S, C, volume/area weights and output times once. Reuse inherited geometry/tendency diagnostics and the initial guards; the NUM-05-D3 extension admits clipped-top surface columns with separate q_s_b checks. |
| src/terms.py | calculate_face_advection(anomaly_core, anomaly_halo, context, surface_policy) | Thin wrapper around existing preparation/integration, called twice without mutating common inputs. |
| src/derivatives.py | vertical_point_gradient(temperature, pressure_pa, donor_status, policy) | Validate each supported profile and wrap numpy.gradient for Q with explicit coordinates/axis/edge order. Preserve units, pressure order and stencil metadata; keep two-node linear boundary handling explicit. No custom replacement coefficient solver. |
| src/derivatives.py | horizontal_scalar_gradient(field, geometry, policy) | Initial native coordinate derivatives with the spherical metric and actual stencil indices/weights; retain finite underground temperature inputs. Also supports the 2D sp derivative used by kinematic omega, without assigning it a pressure-level terrain mask. |
| src/derivatives.py | horizontal_stencil_exposure(stencil, levels, sp, center_state) | Trace each used horizontal donor to its own surface pressure, flag underground evaluation/wind centers, and return directional masks, union mask, reason flags and unknown geometry. |
| src/derivatives.py | fit_atmospheric_linear_patch(samples, evaluation_point, policy) | Deferred option after the first horizontal experiment: terrain-boundary affine fit at actual sample coordinates, with validity, rank, condition and donor provenance. |
| src/derivatives.py | interval_gradient(value_a, value_b, coordinate_a, coordinate_b) | Deferred I: interval slope/validity at actual coordinates, distinct from native-point derivatives. |
| src/grid.py | build_compatible_gradient_geometry(views, context, policy) | Deferred I: shared vertical endpoints and occupied partitions preserving core IDs and measures; the horizontal extension is a further step. |
| src/surface_reconstruction.py | build_surface_state(surface_fields, sp, common_mean, policy) | Construct Ts', us, vs and the declared boundary-proxy metadata without overwriting raw samples. |
| src/surface_reconstruction.py | build_atmospheric_profiles(support, surface_state, omega_surface, policy) | Assemble atmospheric-only native donors and boundary anchors for vertical advection; handle coincident pressures and source-limit cases. Keep this view separate from the initial raw horizontal inputs. |
| src/surface_reconstruction.py | evaluate_atmospheric_state(profiles, evaluation_pressures) | Return collocated T', u, v and omega plus interpolation validity; never sample raw underground centers. |
| src/surface_reconstruction.py | partial_cell_quadrature(intervals, profiles, policy) | Partition occupied intervals, return evaluation nodes and pressure weights, and conserve their total depth. |
| src/gradient_advection.py | compute_surface_omega(surface_state, sp, geometry, time_policy) | Calculate qs and the kinematic omega anchor from surface winds, pressure slopes and centered time differences. |
| src/gradient_advection.py | compute_native_horizontal_advection(views, context, policy) | Compute zonal/meridional native-center advection and the shared Gh using occupied-volume weights, with actual stencil provenance and finite-coverage checks. |
| src/gradient_advection.py | compute_horizontal_exposure_diagnostics(horizontal, stencil_exposure, context) | Reduce the union/directional masks to affected volume, signed affected/unaffected contributions, absolute sums and defined percentages; preserve time alignment and denominator metadata. |
| src/gradient_advection.py | compute_gradient_advection(views, context, reconstruction, policy) | Combine the shared native Gh with Q's surface-aware vertical point/profile integral, over the same occupied cells with finite-coverage checks. |
| src/gradient_advection.py | compute_compatible_gradient_advection(views, context, reconstruction, policy) | Deferred I: combine the shared native Gh with a paired vertical integral independently of legacy totals. |
| src/integrals.py | integrate_linear_gradient_product(theta_a, theta_b, velocity_a, velocity_b, interval, measure) | Deferred I: integrate the declared linear reconstructed pair without divide-then-multiply cancellation. |
| src/gradient_advection.py | compute_compatible_identity_diagnostics(geometry, reconstruction, result) | Deferred I: vertical endpoint sum, omega-derivative contribution and integration-by-parts defect. Full three-dimensional compatibility is a later extension. |
| src/gradient_advection.py | compute_surface_anomaly_motion(surface_state, context, boundary_policy) | Return B'=0 for a guarded fixed slab. For surface domains, NUM-05-D3 uses T2m minus the common mean and q_s_b=D_t max(sp, top), including empty central samples with crossing stencils. Check the matching clipped-volume tendency; physical q_s stays unchanged. |
| src/gradient_advection.py | compute_gradient_budget(views, context, policy) | Evaluate Q and assemble G, B', G+B', residual and diagnostics. Reject unsupported methods until their implementation and validation exist. |
| src/gradient_advection.py | compute_advection_consistency_diagnostics(views, context, reconstruction, policy) | Independently extrapolate native atmospheric omega to the surface; diagnose continuity and boundary defects separately from the remaining flux-gradient discrepancy. |
| src/integrals.py | integrate_volume_with_coverage(), integrate_area_with_coverage() | Return integral, admitted measure, missing measure and validity; no silent missing-data cancellation. |
| src/budget.py | assemble_advection_comparison(context, flux0, fluxs, gradients) | Merge named estimates/residuals/differences while preserving default aliases and existing per-face names. |

Keep derivatives pure, surface reconstruction separate from raw I/O, and
integration free of scheduler assumptions. Avoid circular imports: derivative
and reconstruction helpers do not call the budget orchestrator. The gradient
module may consume both; budget.py assembles results.

A new experiments/flux-gradients-comparison/ configuration should resolve the
two flux references, Q and all numerical policies explicitly. Keep generated
full reconstruction fields optional and chunked; retain compact time-dependent
coverage/provenance diagnostics by default. Use overlap-aware Dask operations
or bounded column kernels, with horizontal/vertical/time chunk-invariance
tests. Do not eagerly duplicate the full pressure cube for each method.

## 6. Output and interpretation contract

The [component output contract](gradient-output-contract.md) formalizes the
elementary gradient fields and downstream grouping. Save the components and
totals, keeping boundary motion separate; retain the existing horizontal
integral for compatibility. Its cellwise summation order is unchanged.

| Output | Meaning |
| --- | --- |
| advection_term; advection_flux_no_surface | Existing $A_{F0}$; explicit comparison alias |
| advection_flux_surface | Legacy $A_{Fs}$ |
| zonal_gradient_advection_term | $G_x$; elementary zonal volume integral |
| meridional_gradient_advection_term | $G_y$; elementary meridional volume integral |
| horizontal_gradient_advection_term | $G_h$; retained compatibility group |
| vertical_gradient_advection_term | $G_v$ |
| gradient_advection_term | $G_h+G_v$ |
| surface_anomaly_motion_term | $B'$ |
| gradient_advection_with_boundary_term | $A_{Gs}=G_h+G_v+B'$ |
| diabatic_term; diabatic_flux_surface; gradient_diabatic_term | The three residuals using common S and C |
| flux_surface_effect | $\Delta_{\rm surface}$ |
| advection_method_difference; surface_advection_method_difference | $\epsilon_0$ and $\epsilon_s$ |
| flux_surface_contribution_*; mass_surface_contribution_* | Surface-enabled face contributions; preserve the existing reference prefixes unchanged |
| horizontal_terrain_affected_volume; horizontal_terrain_affected_volume_percent | Union-mask occupied volume in m2 Pa and $f_V$ in percent |
| horizontal_terrain_affected_advection_term; horizontal_terrain_unaffected_advection_term | Signed partition of $G_h$ using the union mask |
| horizontal_terrain_affected_absolute_advection_term; horizontal_absolute_advection_term | Numerator and denominator sums for $f_{\mathrm{abs}}$, before the factor 100 |
| horizontal_terrain_affected_absolute_percent | $f_{\mathrm{abs}}$ in percent; undefined for a zero denominator or incomplete required contributions |
| horizontal_terrain_affected_signed_percent (optional) | Signed contribution ratio against net $G_h$ with the declared denominator threshold; never the primary error percentage |

Retain analogous zonal/meridional contributions, absolute sums and directional
exposure volumes. The main affected volume uses the union and must not be
computed by adding overlapping directional volumes. Full masks/donor arrays
may be optional chunked diagnostics; compact time series and the exact mask
policy are required. Record percentage units explicitly and distinguish
finite coverage from atmospheric donor status.

Keep the original gradient names as declared aliases for Q. Save its method
ID, NumPy backend/version, coordinates/edge order, surface proxy policy,
reconstruction and quadrature versions. The initial artifact contains only
the three implemented estimates; validators must not require I variables,
Q/I differences or compatible-interval identity diagnostics.

When I is implemented later, add explicit method-indexed components,
residuals and compatible-identity diagnostics. That later sensitivity is

$$
\Delta_{\rm gradient}=A_G^{(I)}-A_G^{(Q)}=G^{(I)}-G^{(Q)},
$$

with horizontal and vertical differences reported separately. The equality
uses the common B'; it must not hide a changed boundary estimator. Also report
each gradient method against each unchanged legacy flux reference.

For that later shared-horizontal comparison, $G_h^{(I)}=G_h^{(Q)}$ and
$\Delta_{\rm gradient}=G_v^{(I)}-G_v^{(Q)}$. Label this as vertical-method
sensitivity and retain the zero horizontal difference as an identity check.
For the initial run, record
horizontal_gradient_policy=native_horizontal_with_terrain_exposure,
vertical_gradient_method=Q, vertical_derivative_backend=numpy.gradient,
surface_proxy_policy=near_surface_proxy and surface_height_correction=none.

All integrated heat terms use K m2 Pa s-1. Save any volume-normalized rates with
different names and explicit units. Register metadata deliberately instead of
inheriting a raw-variable or occupancy-weight attribute.

Save separate diagnostics for occupied cells with underground nominal centers,
actual horizontal underground dependencies, missing volume, vertical
reconstruction conditioning, surface/overflow fractions, qs/omega mismatch
and boundary-motion coverage. Complete required finite coverage remains
mandatory. The initial horizontal estimate permits nonzero underground
exposure and reports section 3.5's indicators; vertical reconstruction must
have zero raw underground-donor usage. Atmospheric horizontal stencils and
boundary-fit volume fractions apply to later named policies. Do not interpret
either center-only or finite-value coverage as atmospheric stencil coverage.

The continuum comparison also assumes continuity and impermeability. Defining

$$
M_{T'}=\int T'\nabla_p\cdot\mathbf U\,dA\,dp,\qquad
E_b=\int T'_s(\omega_{\mathrm{fluid},s}-\mathbf v_s\cdot\nabla p_s-q_s)\,dA,
$$

gives, for the material-bottom geometry,

$$
A_F-(G+B')=-M_{T'}+E_b
$$

before additional discretization/reconstruction differences. Here divergence
uses the spherical velocity-divergence metric, not the scalar-temperature
gradient formula. Diagnose these terms independently where supported; do not
subtract them from the primary estimate to force agreement. The imposed
kinematic anchor makes its own boundary defect zero by construction; compare
native omega separately.

Keeping the inherited mean/S/C also retains their original partial-cell state
approximation. This experiment isolates advection choices against that shared
reference; it does not establish that the common storage or compression is
free of underground-center influence. A later harmonized reconstruction must
change those shared terms for every method together in a new experiment.

## 7. Implementation order and tests

| Step | Work | Required evidence before the next step |
| --- | --- | --- |
| 0 | Record the selected surface proxies, native horizontal policy and NumPy Q; assign deterministic tests to each implementation section. | Accepted scope is sufficient to begin. Record reconstruction/conditioning choices as their operators are developed and tested; I and terrain fits are deferred. No ERA5 tuning. |
| 1 | Add configuration, input-union and core/support views; extract shared orchestration. | Existing flux-only fixtures and accepted 500-300 hPa reference remain numerically identical; extra support changes neither S/C/mean/volume nor flux0. |
| 2 | Run both legacy flux variants in one context and characterize surface treatment. | Exact agreement with separate legacy off/on calls; both surface-cell cases, two unequal wall columns and overflow exercised; S/C identical. |
| 3 | Implement native horizontal derivatives with exposure masks and NumPy Q with surface-aware vertical reconstruction. | Deterministic tests for horizontal reference equality, actual stencil exposure, analytic vertical derivatives/integrals, Pa/sign/order conventions, donor collisions and conditioning. |
| 4 | Integrate Gh/Gv/B' and add exposure and independent consistency diagnostics. | Signed affected/unaffected partition, absolute-sum/volume percentages, analytic stationary/moving surface budgets, correct signs/units, exact time alignment and no hidden missing-volume loss. |
| 5 | Add output/provenance, validator profile and figures for the three initial estimates. | Three-estimate residual identities, reference projection, Q/backend metadata, exposure diagnostics and chunk invariance pass. No I outputs or identity checks are required. |
| 6 | Run the complete local quality suite, then separately authorized queued scientific validation. | Named clean commits, fixed cases/tolerances, retained failures, numerical and original-resolution visual review. |
| 7 | Assess horizontal exposure against flux-gradient and other numerical sensitivities before selecting a more complex horizontal policy. | Retain the first result; no automatic error bound or threshold is inferred from the indicators. Any terrain-fit or full compatible-horizontal extension gets a separate policy and tests. |
| Follow-up | After the Q pipeline works, audit the mathematical/physical coverage of its tests and revisit the deferred I sensitivity. | Record independent reference calculations, gaps and deliberate-error controls; preserve the first Q results. This audit is a separate follow-up, not a reason to postpone analytic tests during development. |

Focused test files should cover derivatives, surface reconstruction, gradient
advection and method comparison. Extend the existing grid, weights, I/O,
staging, CLI, artifact and research-adapter tests where their contracts change.

#### Deterministic tests during development

Under NUM-04-D1, develop tests alongside each section rather than at the end.
Use fixed analytic fields, exact expected geometry, known forcing or
independently derived reference integrals. If a perturbation test needs random
inputs, fix and record its seed. Expected answers must not call the production
helper being tested or duplicate its computational recipe.

Label each test's role: mathematical/physical control, numerical convergence,
input/output contract, regression, or implementation equivalence. For example,
matching numpy.gradient verifies a wrapper; comparing with an analytic
derivative checks the numerical mathematics. A residual identity assembled
from the same terms checks bookkeeping, not independently known heat-budget
closure. Retain these useful contract tests alongside independent controls.

#### Later audit of mathematical and physical test coverage

Plan a dedicated review once the first Q pipeline is working. Map each tested
claim to an independent expectation, its assumptions and the failure it should
detect. Inspect whether tests exercise nonzero gradients, nonzero B', both
partial-cell cases, signs, Pa units, spherical metrics and occupied geometry.
Use small deliberate-error controls, such as a reversed advection sign, hPa
used as Pa, omitted B', an underground vertical donor or a dropped occupied
cell, and verify the relevant independent tests fail. No new testing framework
is required.

Distinguish exact discrete identities from continuum relationships that hold
only within a stated truncation error or under refinement. For example, a dry
adiabatic profile can test vertical-advection/compression cancellation, but
two diagnostics built from the same approximate derivative are not independent
evidence. Record coverage gaps and needed tests before making broader
scientific claims; a passing suite or successful NumPy call alone is insufficient.
This later audit does not replace the deterministic controls required now.

#### Analytic test matrix

The analytic matrix must include:

- A fully atmospheric fixed slab with varying surface pressure below all
  required levels: represented volume remains constant, D_t volume and B'
  are zero, and the existing open-bottom flux remains included.
- A fully represented surface-following volume: column depth equals sp minus
  the fixed top, represented and geometric volumes agree, and the same
  centered derivative gives D_t volume=sum(area*D_t sp).
- NUM-05-D3 extension: prescribe entering/leaving
  surface-top crossings and independently known clipped pressure-depth
  changes. Check q_s_b signs, Pa/s units, nonzero B' at an empty central
  sample, and the selected T_s(t_i) factor against analytic expectations.
- Persistently empty columns, including equality at the top: no G_v or B'
  contribution and no required vertical profile. Reject a whole domain
  with zero volume. Verify physical q_s and surface omega remain unchanged
  in occupied columns whose time stencil crosses the top.
- Fully supported earlier surface cases: q_s_b equals q_s; preserve all
  prior budget outputs within float64 roundoff. Cover chunk/time seams.
- Terrain-intersecting fixed slabs, surface/fixed-bottom crossings and
  actually truncated surface columns: retain explicit rejection. Ordinary
  native-center donor switches remain allowed. The former top-crossing rejection
  is replaced by crossing-integral and positive-total-volume tests.
- Uniform T with consistent surface T: all anomaly transports and B' vanish.
  This is necessary but does not validate a nonzero boundary-motion term.
- Nonuniform vertical grids with analytic constant/linear/quadratic derivatives;
  pressure-order reversal and boundary stencils must preserve signs and Pa
  units. Test NumPy Q at its native points, its explicit edge_order and
  supported-node requirements, plus the declared two-node linear boundary.
  Verify integrated vertical advection against independently known cases.
- Deferred until I is implemented: verify the product identity,
  variable-velocity integration by parts,
  constant-field preservation, endpoint sharing and subdivision invariance.
  Extend the identity to spherical metrics and cut geometry before claiming
  three-dimensional conservation. A matched boundary identity is a structural
  check; analytic accuracy and the independent Q comparison remain required.
- $T=T_0+\alpha p$ over sloping terrain: $G_h=0$ although $T_s$ varies
  horizontally. This catches confusing a terrain-following gradient with
  $\nabla_pT$. For the initial horizontal operator, supply the same analytic
  T(p) extension at all native levels, including below-ground samples; curved
  T(p) must also produce zero horizontal advection. Deliberately change
  underground donors in a separate sensitivity and attribute the resulting
  horizontal difference to the flagged cells.
- Coordinate-linear horizontal fields: the native operator returns the known
  metric-scaled gradient and matches the pinned ISCA reference. Affine-fit
  exactness is a later test for the deferred reconstruction.
- Both surface-cell cases, exact center/face coincidences, vanishing occupied
  depth, overflow, two-column terrain contrasts and insufficient donors.
- Donor-switch characterization under NUM-03-D1: verify the specified values
  and one-sided limits below, at and above the center crossing. Retain the
  accepted legacy jump; do not impose continuity as an acceptance requirement
  for that treatment. Keep its contribution to advection differences visible.
- Nonzero $B'$ with prescribed boundary motion and a manufactured temperature/
  velocity/forcing solution. Check full-temperature and anomaly formulations
  and separately report the centered-time product-rule defect.
- Known nonzero velocity divergence or boundary mismatch: recover the
  $-M_{T'}+E_b$ relation instead of incorrectly demanding zero discrepancy.
- With the shared context held fixed, alter finite underground T/u/v/w samples:
  the initial horizontal result may change, and all changed occupied cells
  must be covered by its dependency masks. Surface-aware vertical advection
  must remain invariant. A complete rerun can still change inherited mean/S/C
  through partial-cell centers; do not assert false invariance of the whole
  legacy budget.
- A fully buried halo donor can flag an atmospheric core cell despite having
  zero own volume. Include occupied underground centers, donors across chunk
  boundaries, changing surface pressure and exposure in both directions.
  Check union weighting without double counting and exact signed partition.
- Constant fields, opposite-signed contributions, zero/near-zero net advection,
  zero absolute advection, no exposure and complete exposure: absolute and
  volume percentages stay in 0-100% when defined; optional signed ratios may
  exceed that interval. Undefined denominators remain explicit. Exposure need
  not imply a nonzero analytic error, and a finite gradient need not have an
  atmospheric stencil.
- Positive-weight missing values invalidate the integral; zero-weight missing
  values do not. Reject sparse full-gradient requests and missing surface fields.
- Split the same data into different spatial/time chunks and monthly seams:
  results and support masks agree within predetermined floating-point criteria.
- Refinement and controlled near-surface perturbations: report errors by
  unaffected, exposed and partial/overflow regions. Report boundary-fit
  regions only if that later policy is implemented; do not require its tests
  for the initial horizontal experiment.

Real-data stages begin with the accepted atmosphere-only case, followed by a
declared fully represented surface-following case. NUM-05-D3 now selects a
later surface-700 hPa comparison after the crossing implementation and its
tests pass. Terrain-intersecting fixed slabs and actual caps remain deferred.
Report both
flux comparisons and the surface effect. Predeclare RMS/normalization scales
and any smoothing windows;
do not inherit the earlier ISCA 10-percent marker as a universal threshold.
The existing 49-sample inclusive lag convention can be a declared diagnostic,
but hourly evidence must remain visible.
The fully atmospheric case checks equivalence and should have zero terrain
exposure; it cannot establish the surface-case indicators. Assess the declared
surface-following case before introducing a more complex horizontal scheme.

## 8. Implementation choices and decisions before real-data evaluation

The initial method and surface-placement decisions are settled:

- The two legacy flux references and one initial gradient estimate using Q.
- Surface proxies at p_s with no height correction:
  [NUM-01-D1](numerical-design-questions.md#num-01-d1-use-surface-proxies-without-height-corrections).
- NumPy-based Q first and I deferred until the rest works:
  [NUM-02-D3](numerical-design-questions.md#num-02-d3-implement-numpy-method-q-first).
- Simple horizontal gradients and their proximate error indicators:
  [NUM-02-D2](numerical-design-questions.md#num-02-d2-test-simple-horizontal-gradients-before-terrain-reconstruction).
- Accepted native-center donor switches, kinematic surface omega and the two
  initial boundary geometries: NUM-03-D1, NUM-05-D1 and NUM-05-D2.
- Implemented surface-top crossing extension:
  NUM-05-D3, with q_s_b and central-time T_s even outside the domain.
- Deterministic tests during development and a later scientific-coverage audit:
  [NUM-04-D1](numerical-design-questions.md#num-04-d1-develop-deterministic-tests-and-audit-their-scientific-coverage).

These choices are sufficient to begin implementation. Resolve the remaining
operator details as the affected sections are developed: the linear
surface-profile/partial-cell quadrature rules in section 3.4, exact donor
collision and conditioning thresholds, and precision-based geometry
tolerances. Record them and test their mathematical behavior deterministically.
They do not require a new general method-selection approval before unrelated
configuration, geometry, horizontal or regression work can proceed.

The initial Q implementation has now resolved these operator details in the
[validation record](gradient-advection-validation.md#numerical-choices-fixed-before-era5-evaluation),
including the 1 Pa surface-donor rule and precision-scaled geometry checks.
Preserve those versioned choices when evaluating the first real-data results.

Before real-data evaluation, fix the exact surface pilot inputs, normalization
scale, optional signed-ratio threshold, analysis windows and independent
time/discretization sensitivity estimators. Do not choose these after inspecting
the comparison's results.

Deferred work includes method I and its interval-specific interfaces/tests,
height-aware proxy corrections, horizontal terrain fits, fully compatible
horizontal operators, actually truncated surface columns and intersecting
fixed slabs. Surface-top crossings follow the accepted NUM-05-D3 extension;
more elaborate crossing-temperature quadrature remains deferred.
Revisit I after the Q pipeline works, preserving Q as the first reference.
The completed staging test does not establish Q's scientific accuracy;
deterministic analytic tests, the later test audit and real-data evidence
serve distinct purposes.

The project branch and checkout remain active for implementation and scientific
validation; neither is a retirement candidate at this stage.
