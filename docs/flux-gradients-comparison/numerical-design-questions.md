# Deferred numerical-design questions

Recorded 2026-12-04 from the user's requested surface and derivative concerns.
These issues must be resolved in later numerical work, with analytic tests
and explicit decisions. The current [staging implementation plan](staging-implementation-plan.md)
preserves the raw information needed to investigate them and does not select
an answer through preprocessing.

The common definitions remain $T'=T-\overline T$,
$G=G_h+G_v$, and $B'=\int_A T'_s q_s\,dA$. Compression uses full $T$.
Storage and compression remain shared between the compared budgets.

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

Later decisions must state the assumed location of each supplied value,
whether it is reconstructed to a center or face, how it enters an average,
and which two-column donors remain atmospheric. Preserve distinctions between
temperature and wind reference heights. Do not describe a surface diagnostic
as literally measured at a pressure-cell face merely because it is being used
to estimate a boundary value.

Affected later code: `terms._adjust_surface_field()`,
`terms.prepare_advective_faces()`, and future gradient/surface reconstruction
operators. Retrieval stores original samples and source metadata only.

## NUM-02: three-point derivatives or two-point differences?

The user's 2026-12-05 acquisition decision adds one native level on each side
of the compact integration selection, clipped at ERA5's 1000/1 hPa endpoints.
This provides raw support without choosing a derivative, midpoint grid, or
surface reconstruction. An endpoint-clipped halo or an underground neighbor
still requires an explicit numerical boundary treatment or coverage failure.
No derivative scheme is selected by the staging plan. Evaluate at least:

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

## Resolution record required before numerical implementation

For each issue, append the chosen interpretation, alternatives tested,
equations/locations, affected functions, analytic expectations, and evidence.
An unresolved entry must remain labeled unresolved. Storing surface fields or
choosing `full-cube` does not resolve any of these numerical questions.
