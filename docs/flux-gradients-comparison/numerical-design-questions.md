# Numerical-design questions and proposed resolutions

Recorded 2026-12-04 from the user's requested surface and derivative concerns.
These issues must be resolved in later numerical work, with analytic tests
and explicit decisions. The current [staging implementation plan](staging-implementation-plan.md)
preserves the raw information needed to investigate them and does not select
an answer through preprocessing.

Update, 2026-12-08: the user selected three primary estimates: legacy flux
without surface variables, legacy flux with its existing surface treatment,
and gradient advection with surface information enabled by default. The
[gradient implementation plan](gradient-advection-implementation-plan.md) is the
current function-level proposal for NUM-01 through NUM-05. It recommends
three-point interior derivatives, explicit boundary reconstruction and occupied
cell quadrature, while identifying policies that still need to be fixed and
validated. The questions below remain the record of the original concerns;
the staging acceptance did not resolve them scientifically.

Update, 2026-12-09: [NUM-03-D1](#num-03-d1-accept-the-donor-switch-discontinuity-for-the-current-stage)
records the user's acceptance, for the current stage, of the effective-value
jump when an additional pressure-level center becomes an atmospheric donor.
[NUM-05-D1](#num-05-d1-use-kinematic-fluid-omega-for-surface-advection) records
the subsequent acceptance of the kinematic fluid-omega surface anchor.

Update, 2026-12-10:
[NUM-02-D2](#num-02-d2-test-simple-horizontal-gradients-before-terrain-reconstruction)
selects native horizontal differencing with affected-volume/contribution
indicators for the first experiment. Surface-aware vertical gradients remain
planned; the more complex horizontal terrain reconstruction is deferred.
[NUM-05-D2](#num-05-d2-limit-initial-boundary-geometries) subsequently limits
the first boundary cases to fully atmospheric fixed slabs and fully
represented surface-following domains, with simple volume/tendency checks.

Further decisions, 2026-12-10: NUM-01-D1 adopts surface proxies without height
corrections; NUM-02-D3 selects NumPy Q first and defers I; NUM-04-D1 records
deterministic development tests and a later audit of their scientific coverage.

Update, 2026-12-17:
[NUM-05-D3](#num-05-d3-allow-surface-top-crossings-with-a-clipped-boundary-tendency)
accepts a clipped boundary tendency `q_s_b` and the central-time surface
temperature approximation for surface-top crossings. This is a documented
extension implemented on 2026-12-17, motivated by comparison on surface-700 hPa.

The common definitions remain $T'=T-\overline T$,
$G=G_h+G_v$, and $B'=\int_A T'_s q_s\,dA$. Compression uses full $T$.
Storage and compression remain shared between the compared budgets.
For the newly accepted crossing extension, replace q_s in B' only with
q_s_b as defined in NUM-05-D3; preserve physical q_s for surface omega.

## NUM-01: what location and averaging meaning do surface variables have?

Separate three questions:

1. **Horizontal association:** `T2m`, `u10`, and `v10` are supplied on the
   source latitude/longitude grid and stored against the corresponding
   columns. That alone does not make them lateral-wall values.
2. **Vertical reference:** their source identities refer to 2 m or 10 m above
   the surface. Treating them as values exactly at the material boundary
   $p_s$ is a reconstruction assumption, not a consequence of array shape.
3. **Finite-volume meaning:** a point or near-surface diagnostic is not
   automatically a cell-average value. Replacing a center or volume-average
   value with it requires a declared reconstruction/quadrature rule.

The wall method needs a value on each lateral face, generally involving two
adjacent columns and their different surface pressures. The volume-gradient
method needs compatible temperature gradients, winds, and integration weights
inside the represented atmosphere. A surface sample could constrain both
reconstructions without being assigned the same numerical role in each.

NUM-01-D1 settles the initial vertical placement. Remaining reconstruction
choices must state whether a value is used at a center or face, how it enters
an average,
and which two-column donors remain atmospheric. Preserve distinctions between
temperature and wind reference heights. Do not describe a surface diagnostic
as literally measured at a pressure-cell face merely because it is being used
to estimate a boundary value.

Affected later code: `terms._adjust_surface_field()`,
`terms.prepare_advective_faces()`, and future gradient/surface reconstruction
operators. Retrieval stores original samples and source metadata only.

### NUM-01-D1: use surface proxies without height corrections

Status: user decision, 2026-12-10. Treat the 10 m winds as surface values and
do not correct them for measurement height. Adopt the existing near_surface_proxy
baseline for T2m/u10/v10 at $p=p_s$:

$$
T_s\approx T_{2m},\qquad u_s\approx u_{10},\qquad v_s\approx v_{10}.
$$

Assign the supplied values directly to the boundary reconstruction. The
approximation signs describe their physical interpretation, not an extra
numerical adjustment. Apply no log-wind, lapse-rate or pressure-height
correction in this stage. Preserve the source height metadata and record
the assumed reconstruction pressure separately.

This does not turn the values into cell means or lateral-wall samples.
Use them in the declared vertical profile, kinematic omega and B' while
preserving both legacy face algorithms and the shared mean/S/C.

## NUM-02: three-point derivatives or two-point differences?

Selected under NUM-02-D3 on 2026-12-10: use NumPy's derivative of a local
quadratic through three valid point samples for the atmospheric interior.
The explicit unequal-
spacing coefficients, weighted-slope equivalent, units and accuracy limits are
in [implementation plan section 3.3](gradient-advection-implementation-plan.md#33-interior-derivatives-and-available-support).
Method Q is now the selected initial vertical policy. Its surface-profile
and donor-conditioning details remain explicit implementation choices to test.
[NUM-02-D1](#num-02-d1-add-a-second-gradient-method) records the subsequent
request for a second gradient method and the compatible-interval proposal.

The user's 2026-12-05 acquisition decision adds one native level on each side
of the compact integration selection, clipped at ERA5's 1000/1 hPa endpoints.
This provides raw support without choosing a derivative, midpoint grid, or
surface reconstruction. An endpoint-clipped halo or an underground neighbor
still requires an explicit numerical policy. NUM-02-D2 permits finite
underground horizontal dependencies with exposure diagnostics initially;
vertical reconstruction still requires atmospheric donors or coverage failure.
No derivative scheme is selected by staging. The following table records
alternatives considered; NUM-02-D3 now selects Q for the initial implementation:

| Candidate | Location and consequences |
| --- | --- |
| Three-point derivative on the existing nonuniform pressure grid | Can evaluate the derivative at the retained center using nonuniform-grid weights; requires a defined boundary/one-sided stencil. |
| Difference between adjacent pressure levels | Naturally represents an interval slope; assigning it to the midpoint requires winds and quadrature at compatible locations. Assigning it to an endpoint is a different, generally first-order interpretation. |
| Difference across two levels straddling a center | On a uniformly spaced grid this can be a centered derivative at that center without a new grid. On the nonuniform pressure grid, the two-point quotient is not generally the same as a centered nonuniform three-point formula. |

Thus, "two-point" alone does not specify the evaluation location, accuracy,
or whether a midpoint grid is required. For example,

$$
\frac{T'_{k+1}-T'_k}{p_{k+1}-p_k}
$$

can approximate a midpoint derivative for a smooth field, but its use in
$-\omega\,\partial_pT'$ requires a matching choice for $\omega$ and the
represented pressure interval. Do not multiply midpoint derivatives by
unchanged center velocities without explaining and testing that choice.

A midpoint formulation would need a mapping back to the original integration
volume or an explicitly defined alternate quadrature. It must not silently
move the physical faces, change $\overline T$, or alter the shared $S$ and
$C$. A collocated three-point option also needs tests for its discrete
relationship to the flux operator; retaining the old grid is not proof of
better closure.

Required later evidence: constant/linear/quadratic profiles on nonuniform
levels, known advection and compression cases, boundary accuracy, refinement,
chunk-boundary invariance, and the effect on the flux/gradient discrepancy.
Specify horizontal and vertical stencil choices independently.

### NUM-02-D1: add a second gradient method

Status: user decision on scope, 2026-12-09. Include a second gradient method to
test sensitivity to the numerical method. The user asked whether a conservative
scheme could provide this alternative; the specific scheme is a recommendation
for review, not yet a selected numerical implementation.

Timing superseded by NUM-02-D3 on 2026-12-10: retain this sensitivity as a
later objective, after the Q-based pipeline works. The proposal below is
not an initial implementation or acceptance requirement.

The recommended pair is:

| Method | Evaluation and integration |
| --- | --- |
| Q: three-point quadratic | Point derivatives at native coordinates, with the declared point/cut-cell quadrature |
| I: compatible intervals | Interval-average derivatives paired with velocity averaging and integration that satisfy a discrete integration-by-parts identity |

The formulas, meaning of conservation, three-dimensional geometry requirements
and function additions are in
[implementation plan section 3.3](gradient-advection-implementation-plan.md#method-i-compatible-interval-gradients).
A Gauss/finite-volume gradient alone does not make a variable-velocity
advection product conservative. The derivative, velocity placement, metric
factors, quadrature and boundary treatment must form a compatible operator.

In that later phase, retain the two existing flux references and add the
second gradient estimate alongside Q. Both variants use the same surface inputs,
kinematic omega anchor, B', mean, S, C and physical domain. Record any
method-specific reconstruction or quadrature changes explicitly. Additional
input acquisition is not part of this decision.

Measure local accuracy, refinement and surface sensitivity as well as closure.
If the compatible method reproduces a boundary-flux identity by construction,
label that a structural check. Do not derive its answer from a legacy flux
minus B' or call built-in agreement independent scientific validation. Retain
and report the discrete velocity-divergence contribution.

### NUM-02-D2: test simple horizontal gradients before terrain reconstruction

Status: user decision, accepted on 2026-12-10. The user explicitly limited
this simplification to horizontal gradients and retained the planned
surface-aware vertical gradients.

Start with the ISCA-EHB native horizontal coordinate derivative at fixed
pressure, with spherical metrics and the existing halo. Retain finite
underground samples in the horizontal temperature/wind calculation and
integrate using the shared occupied-volume weights. Record the policy as
native_horizontal_with_terrain_exposure. Atmospheric-only one-sided
horizontal stencils and local terrain fits are deferred until the first
experiment has been assessed.

Flag actual underground temperature donors, including halo donors, and
underground nominal temperature/wind centers for occupied cells. Track
directional masks and their union; an atmospheric center is not proof of an
atmospheric stencil. Report at each budget time:

- The union-mask affected occupied volume and its percentage of total volume.
- Signed horizontal-advection contributions from affected and unaffected
  cells, whose sum reproduces the full horizontal term.
- Affected and total sums of absolute local horizontal contributions, with
  their percentage ratio. Retain zonal/meridional contributions as well.

The user accepts these as proximate error estimates for the first stage.
Label them as affected-volume/contribution indicators, not measured errors or
bounds. Preserve absolute sums before averaging, explicit denominators and
undefined ratios. A signed ratio to net advection can exceed 100% or become
singular and is optional, not the primary percentage.

Compare the indicators with the flux-gradient discrepancy and independently
estimated time-differencing/discrete-integration sensitivities using common
units and a predeclared normalization. Their relative magnitude is an
experimental question; no ERA5 result or tolerance is accepted here.

Preserve surface-aware vertical reconstruction, the kinematic omega anchor,
B', mean/S/C, geometry and both legacy face calculations. If I is added after
Q under NUM-02-D3, first share the same horizontal result and interpret their
difference as vertical-method sensitivity. A full three-dimensional compatible
operator remains a later extension. Required positive-weight missing data
still invalidate a result; permitting finite underground horizontal inputs
does not authorize zero-filling or dropping occupied cells.

The equations, proposed functions, output fields and synthetic-test matrix
are specified in
[implementation plan section 3.5](gradient-advection-implementation-plan.md#35-horizontal-terrain-boundaries-need-their-own-treatment).
This decision supersedes the earlier blanket zero-underground-donor
requirement only for the initial horizontal calculation.

### NUM-02-D3: implement NumPy method Q first

Status: user decision, 2026-12-10. Start with method Q using numpy.gradient.
Defer method I until the rest of the calculation pipeline is working.
The first comparison therefore contains the two legacy face estimates and Q,
with no I result placeholders or required I-specific tests.

Use actual pressure coordinates in Pa with an explicit pressure axis and
edge_order=2 for supported profiles with at least three distinct nodes.
The declared two-node linear boundary case is a separate reduced-order path.
Atmospheric donor selection, surface reconstruction and missing-data checks
remain necessary around NumPy; do not differentiate raw underground vertical
samples merely because they are finite. The accepted horizontal exception
in NUM-02-D2 remains independent.

Keep method/backend/version and boundary-order metadata. Verify against
analytic derivatives and known integrals, not only another NumPy invocation.
The full formulas and boundary rules are in
[implementation plan section 3.3](gradient-advection-implementation-plan.md#33-interior-derivatives-and-available-support).
NUM-02-D1 remains the later sensitivity objective; no general fully
conservative three-dimensional claim applies to Q.

## NUM-03: the two surface-cell cases

Use pressure increasing downward. Let $p_k$ be the lowest atmospheric
pressure-level center, with upper/lower cell bounds $p^t_k<p_k<p^b_k$.
If the next deeper pressure-level cell exists, its center is $p_{k+1}$ and
its upper face is $p^t_{k+1}=p^b_k$. This notation follows physical order,
not the array's descending-pressure index order.

### Case A: the surface cuts the cell with a valid center

$$
p_k\le p_s<p^b_k.
$$

The center value is atmospheric, and the cell has a nonzero occupied part
from $p^t_k$ to $p_s$. The near-surface diagnostic provides additional
information below or near that center. Decide how to reconstruct the occupied
temperature/wind field, its derivative, and its integral without counting
the surface sample as another cell center.

### Case B: an occupied lower cell has an underground center

$$
p^b_k<p_s<p_{k+1}.
$$

The cell containing the last valid center is fully above ground, but the
surface lies in the next cell before reaching that cell's nominal center.
The interval from $p^t_{k+1}$ to $p_s$ is atmospheric even though
$p_{k+1}>p_s$. There is no valid pressure-level center inside this occupied
part. The surface diagnostic may be the only supplied sample associated with
that part; the valid center at $p_k$ remains available as an external donor.
Its 2 m/10 m location still needs the interpretation in NUM-01.

Do not discard the occupied volume merely because its center is underground,
or treat the underground center value as atmospheric because it is finite.
Choosing a donor, interpolation, extrapolation, finite-volume reconstruction,
or an explicit coverage failure must be a recorded numerical decision.
NUM-02-D2 explicitly retains flagged raw horizontal states for the first
experiment, without labeling them atmospheric. Vertical advection continues
to reconstruct the occupied interval from atmospheric/surface information.

An illustrative regular-grid example is:

| Case | Last valid center | Its lower face | Surface | Next center | Issue |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 900 hPa | 912.5 hPa | 907 hPa | 925 hPa | Cut cell contains its valid 900 hPa center |
| B | 900 hPa | 912.5 hPa | 920 hPa | 925 hPa | The 912.5-920 hPa occupied interval has no valid center |

Handle equality at a cell face or center explicitly. Also distinguish Case B
from overflow below the entire available pressure grid, where there is no
next stored cell. Retain the existing overflow setting for reference runs and
test any alternate interpretation separately.

The inherited `_adjust_surface_field()` already contains branches based on
`sp > p_mid` and `sp <= p_mid`, using the next above-ground level in the latter
branch. Its comment that an entire layer is below the surface is not a general
description of Case B: a cell with an underground center can still have an
atmospheric portion. Inspect formulas, occupancy weights, and donor validity
together before revising this routine. The staging phase does not revise it.

Required later tests include both cases on each side of a lateral wall,
surface crossings of centers/faces, steep terrain, insufficient donors,
near-zero occupied depth, and source-grid overflow. The volume and wall methods
must use the same represented atmosphere when their discrepancy is evaluated.

### NUM-03-D1: accept the donor-switch discontinuity for the current stage

Status: user decision, accepted for now on 2026-12-09.

The user accepts the jump in the effective near-surface cell value when a
pressure-level center becomes eligible as an atmospheric donor. The rationale
is that this introduces a new "step" of information into the reconstruction.
Preserve this behavior in the legacy surface-enabled flux reference. Removing
or smoothing this discontinuity is not a prerequisite for the current
three-method comparison, and future implementation work must not treat the
known jump alone as a defect that blocks progress.

The two entries in section 2 of the
[gradient implementation plan](gradient-advection-implementation-plan.md#2-what-the-current-code-actually-does)
refer to one function, [terms._adjust_surface_field()](../../src/terms.py), and
one conditional branch inside it, not two independent processing steps.

For a surface-intersecting cell, let $p_t<p_c<p_b$ denote its upper face,
pressure-level center and lower face. Let $X_c$ be its center value, $X_a$ the
next atmospheric level's value above it, and $X_s$ the surface value. Here $X$
can be temperature, its anomaly, or either horizontal wind component. The two
legacy branches are

$$
X_{\rm eff}=
\begin{cases}
\dfrac{X_a+X_s}{2}, & p_t<p_s\leq p_c,\\[6pt]
\dfrac{(p_c-p_t)X_c+(p_s-p_c)(X_c+X_s)/2}{p_s-p_t},
& p_c<p_s<p_b.
\end{cases}
$$

The underground-center branch can be interpreted as extending $X_a$ unchanged
through the last fully atmospheric cell to its lower face $p_t$, then varying
linearly from $X_a$ at that face to $X_s$ at the surface. Under this declared
profile, $(X_a+X_s)/2$ is the mean over the occupied interval $[p_t,p_s]$.
A linear interpolation starting at the upper pressure-level center instead
would give a different mean; that alternative does not establish that the
edge-based assumption is inherently inconsistent. The possibility of sharp
near-surface gradients motivates retaining this interpretation for evaluation.
Using one center value for a full-cell integral does not uniquely determine
the edge value, so the constant extension remains an explicit approximation.

When $p_s$ passes $p_c$, the other branch instead uses $X_c$ throughout the
upper part of the occupied cell. Its linear center-to-surface segment initially
has vanishing thickness. For a smooth illustrative profile with $X_s\to X_c$,

$$
\lim_{p_s\to p_c^-}X_{\rm eff}=\frac{X_a+X_c}{2},\qquad
\lim_{p_s\to p_c^+}X_{\rm eff}=X_c,\qquad
\Delta X_{\rm eff}=\frac{X_c-X_a}{2}.
$$

Thus $X_a=280$ K and $X_c=290$ K give limits of 285 K and 290 K. This is an
algebraic illustration, not an ERA5 validation result. If the surface proxy
has a limiting value $X_s^*$ different from $X_c$, the jump is instead
$X_c-(X_a+X_s^*)/2$. At equality, the existing code takes the underground-center
branch (`sp <= p_mid`).

The jump is in the effective value as the donor-selection rule changes.
Within the atmospheric-center branch, the constant and linear parts join
continuously at the center; a sharp slope alone does not cause a value jump.
The accepted discontinuity is a numerical response to newly admitted
information, not evidence of a physical temperature discontinuity.

Implementation and validation consequences:

- Retain the original flux reference and record the chosen donor/branch policy.
  Any later smoothing is a separately named sensitivity with retained results.
- Characterize values just below, at and just above the center crossing against
  the declared branch formulas. Do not require a zero jump for this accepted
  treatment. Constant profiles with matching surface values should still give
  no jump.
- Report crossing frequency and the associated changes in reconstructed values
  and integrated advection, so the size of this effect remains assessable.
- For gradient reconstruction, distinguish a layer mean from point samples and
  derive gradients from the selected profile. This acceptance does not select
  all gradient stencils or require copying the legacy mean into a point stencil.
  Thin-interval conditioning and coverage remain separate requirements.

No numerical formula changes accompany this decision. Exact donor collision
rules, the remaining gradient reconstruction choices and their scientific
validation remain open under NUM-01/NUM-02 and the implementation plan.

## NUM-04: how do reconstruction and quadrature interact with closure?

Record which reconstructed quantity is a point value, layer average, face
value, or interval derivative. Check that velocities, temperature anomalies,
and geometric weights refer to compatible locations. Compare changes to wall
interpolation, volume quadrature, and derivative operators separately before
combining them. Both methods can use underground donors or inconsistent
partial-cell geometry; neither is the assumed numerical truth.

Preserve identical storage, compression, mean temperature, and integration
geometry for the primary advection comparison. If a later experiment changes
that common representation, give it a distinct configuration and retain the
original result. Mass continuity, advection reconstruction, and independently
known heat-budget closure remain separate diagnostics.

### NUM-04-D1: develop deterministic tests and audit their scientific coverage

Status: user direction, 2026-12-10. Include deterministic tests as each
analysis section is developed. Plan dedicated follow-up time to review
whether they guard the mathematics and physics, rather than only reproducing
the implementation.

Use fixed analytic fields, limiting cases, independently derived integrals,
exact geometry and prescribed forcing. Fix seeds when random perturbations
are useful. Keep software-contract and regression tests, but distinguish
them from independent scientific evidence. A wrapper compared with NumPy or
a residual recomputed from the same terms is not an independent physics test.

After the first Q pipeline works, audit the test-to-claim mapping and include
deliberate-error controls for sign, pressure units, omitted boundary terms,
invalid donors and lost occupied volume. Distinguish exact discrete identities
from continuum limits requiring convergence or truncation tolerances.
Record gaps and follow-up tests. This review does not postpone the analytic
controls required during development and does not require method I.
See the [development tests and audit plan](gradient-advection-implementation-plan.md#7-implementation-order-and-tests).

## NUM-05: how is the surface anomaly used in boundary motion?

Specify the estimator for $T'_s$ in $B'=\int_A T'_s q_s\,dA$, including
whether `T2m` constrains it and how the common mean is subtracted. The material
surface estimate need not be the same as a reconstructed cell-average
temperature used in advection. Do not conflate $q_s$ with fluid $\omega$ or
introduce another mean-temperature volume-change correction.

Hold the boundary estimator fixed when isolating a wall or gradient change,
then vary it in a separately named sensitivity. Include moving-surface
analytic tests with nonzero $B'$; constant-temperature tests alone cannot
validate this term.

### NUM-05-D1: use kinematic fluid omega for surface advection

Status: user decision, accepted on 2026-12-09.

Use the kinematic surface fluid-pressure velocity as the boundary anchor for
vertical advection:

$$
\omega_{\mathrm{fluid},s}^{\mathrm{kin}}
=q_s+\mathbf v_{h,s}\cdot\nabla_h p_s,\qquad q_s=\partial_t p_s.
$$

The earlier notation $\omega_s$ for boundary motion means $q_s$. It must not be
confused with the fluid value $\omega_{\mathrm{fluid},s}$ used above. Equality of
fluid and boundary normal velocities gives the stated relation. The full ground
flux includes both horizontal and pressure components, so the Reynolds
cancellation and the comparison $A_F=G+B'$ remain consistent.

Keep $q_s$ in $B'=\int_A T'_s q_s\,dA$; use the reconstructed fluid omega for
$-\omega\,\partial_pT'$ near the ground. Retain native atmospheric omega away
from the reconstruction interval and preserve the common compression reference.
The selected surface-wind proxies, interpolation and conditioning remain part
of the numerical policy; this decision accepts the kinematic relation without
claiming that the proxy-based estimate has passed scientific validation.

### NUM-05-D2: limit initial boundary geometries

Status: user decision on scope, 2026-12-10. The main purpose of a fixed
pressure-level bottom is an exclusively atmospheric closure control.
Do not add general boundary-crossing/time-quadrature machinery for this
initial use case. The later NUM-05-D3 decision below supersedes its rejection
of surface-top crossings only; the following records the initial scope.

Support two explicit cases:

- Fixed-pressure slab: require $p_s>p_b$ at every required core/wall-halo column
  and supplied time used by the diagnostic, including time-difference
  endpoints. Verify actual gradient
  donors are atmospheric. The pressure-coordinate volume is constant, so
  $D_t\mathcal V=0$ and $B'=0$ even if surface pressure varies below the slab.
  Preserve the already implemented open bottom-face advection.
- Surface-following volume: require the whole depth from a fixed atmospheric
  top to the surface to be represented, using overflow when necessary.
  Verify column depth equals $p_s-p_t$ and
  $D_t\mathcal V=\sum_i A_iD_t p_{s,i}$, with the same geometry and
  centered-hourly stencil. Use the planned surface anomaly and $q_s=D_t p_s$
  in $B'$.

The surface-pressure/volume-tendency identity applies to the second case.
Do not impose it on a fixed slab or describe the pressure-coordinate measure
in m2 Pa as geometric volume in m3. Reuse the existing represented/geometric
volume diagnostics and common context rather than building a general
moving-boundary abstraction.

Reject unsupported terrain-intersecting fixed slabs, control-boundary
crossings and actually capped surface volumes in the new comparison.
Keep the legacy-only execution route unchanged. Crossing a native pressure
cell's center inside a supported surface domain remains covered by NUM-03-D1;
it does not activate this control-boundary rejection.

Keep the existing centered-time method and its product-rule diagnostic.
Tests should establish both volume identities, preserve the fixed-bottom
flux, and verify rejection of unsupported geometry. Detailed formulations for
the rejected cases are deferred, not prerequisites for the initial tests.
See [implementation plan section 3.6](gradient-advection-implementation-plan.md#36-boundary-motion-must-match-the-represented-domain).

### NUM-05-D3: allow surface-top crossings with a clipped boundary tendency

Status: user decision, accepted and implemented locally on 2026-12-17.
See the [implementation record](surface-top-crossing-validation.md); queued
regression and real-data crossing acceptance are separate gates. This extends NUM-05-D2 for surface-pressure
bottoms crossing the fixed top. Terrain-intersecting fixed-pressure slabs and
actually truncated surface columns remain deferred.

The next comparison should use the same PNW Bartusek surface-to-700 hPa domain
and 2021 extended-summer inputs as the historical flux calculation. Preserve
the rejected 700 hPa pilot and accepted 650 hPa results as separate experiments.
The comparison now admits these intersections. Deterministic tests cover the
new geometry; agreement with real data remains a separate question.

For fixed top pressure $p_t$, introduce a separate effective boundary and
tendency, named `q_s_b` in code:

$$
p_{s,b}=\max(p_s,p_t),\qquad
q_{s,b}=D_t p_{s,b},\qquad
\Delta p=p_{s,b}-p_t=\max(p_s-p_t,0).
$$

Apply clipping to every input time before the existing centered derivative:
$q_{s,b}(t_i)=[p_{s,b}(t_{i+1})-p_{s,b}(t_{i-1})]/(2\Delta t)$.
Use this tendency for $B'$ and its matching volume-tendency check only:

$$
B'(t_i)\approx\sum_j A_j
  [T_{s,j}(t_i)-\overline T(t_i)]q_{s,b,j}(t_i),\qquad
D_t\mathcal V=\sum_j A_jq_{s,b,j}.
$$

Use the existing T2m surface proxy for $T_s(t_i)$ even where $p_s(t_i)<p_t$.
Do not interpolate a crossing temperature or substitute a pressure-level
temperature in this first experiment. Do not apply the instantaneous
$p_s(t_i)>p_t$ mask to $B'$: a currently empty column can have nonzero boundary
motion over its time stencil. A column empty throughout the stencil has
$q_{s,b}=0$ and contributes nothing to $B'$. No extra mean-temperature correction
is introduced. Retain a positive total occupied domain volume at every required
time so the common mean remains defined.

**Approximation warning:** terrain substantially above the fixed top in
altitude means $p_s$ substantially below $p_t$ in pressure. In such domains,
the surface temperature used during crossing stencils can poorly represent
the temperature of atmosphere gained or lost inside the volume. Significant
errors are possible, especially with large temperature contrasts or extensive
crossings. The size of the pressure separation is not an error estimate.
Persistently empty columns still contribute zero boundary heat; the warning
does not imply a heat contribution wherever terrain is above the top. Record
the approximation and crossing exposure when interpreting the comparison;
no numerical error bound or acceptance threshold is established here.

Preserve physical $q_s=D_t p_s$, surface-pressure slopes and
$\omega_s^{\mathrm{kin}}=q_s+\mathbf v_{h,s}\cdot\nabla_h p_s$ unchanged.
Never use `q_s_b` in this fluid-velocity relation. For $p_s\le p_t$, the column
has zero occupied depth and contributes zero to $G_v$; its surface omega
must not become an artificial 700 hPa velocity anchor. Computing that field
over the input grid for diagnostics is distinct from using it in an occupied
vertical integral. Empty columns must not require a reconstructed vertical
profile. An occupied column within a crossing stencil still uses the physical
surface omega. Native horizontal terrain-donor handling is unchanged.

The implementation must update the geometry guards, boundary-motion assembly,
empty-column handling and affected diagnostics together. Test the independently
known clipped-volume tendency, entering/leaving signs, nonzero $B'$ at an empty
central sample, zero integrals for persistently empty columns, and unchanged
physical surface omega. Fully atmospheric slabs and previously supported
surface domains must retain their results within float64 roundoff. See
[implementation plan section 3.6](gradient-advection-implementation-plan.md#36-boundary-motion-must-match-the-represented-domain).

## Resolution record required before numerical implementation

For each issue, append the chosen interpretation, alternatives tested,
equations/locations, affected functions, analytic expectations, and evidence.
An unresolved entry must remain labeled unresolved. Storing surface fields or
choosing `full-cube` does not resolve any of these numerical questions.


## Initial implementation record

The accepted initial policies are implemented in Q-v1. The
[implementation and validation record](gradient-advection-validation.md)
specifies the 1 Pa surface-donor separation, split linear partial-cell
quadrature, precision-based geometry checks and deterministic controls.
Method I, height corrections, terrain fits and the later scientific-coverage
audit remain separate follow-up work.
