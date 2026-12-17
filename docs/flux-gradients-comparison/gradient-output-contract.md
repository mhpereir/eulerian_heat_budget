# Gradient advection component output contract

The saved budget preserves the elementary directional integrals and totals.
This follows the HW-analysis Stage-1 convention of retaining signed components
and assembling groups downstream. Gradient components describe coordinate
directions, whereas the flux components describe control-volume faces.

## Saved fields

All fields below are hourly series on the common budget `time` coordinate,
with integrated units `K m2 Pa s-1`. Positive values contribute warming.
Here $T'=T-\overline T$ and $d\mathcal V=dA\,dp$.

| Field | Meaning | Role |
| --- | --- | --- |
| `zonal_gradient_advection_term` | $G_x=-\int_{\mathcal V}u\,\partial_x T'\,d\mathcal V$ | Elementary directional integral |
| `meridional_gradient_advection_term` | $G_y=-\int_{\mathcal V}v\,\partial_y T'\,d\mathcal V$ | Elementary directional integral |
| `vertical_gradient_advection_term` | $G_v=-\int_{\mathcal V}\omega\,\partial_p T'\,d\mathcal V$ | Elementary directional integral |
| `surface_anomaly_motion_term` | $B'=\int_A T'_s q_s\,dA$ | Separate boundary-motion contribution |
| `gradient_advection_term` | $G=G_x+G_y+G_v$ | Volume-advection total |
| `gradient_advection_with_boundary_term` | $A_G=G+B'$ | Advection contribution used in the gradient budget |
| `horizontal_gradient_advection_term` | $G_h=G_x+G_y$ | Retained compatibility group |

The component series already existed before this contract was formalized.
This change makes their roles explicit in NetCDF and run metadata; it does
not change the calculation, numerical field inventory, or legacy flux default.
The saved horizontal integral retains its original cellwise summation order,
so regrouping $G_x+G_y$ downstream can differ at float64 roundoff.

New outputs declare `gradient_component_schema_version="1"`, the three
`gradient_component_variables` as a JSON list, the boundary-motion variable,
the two total variables and `gradient_component_normalization`. Each field
carries its symbol, role, formula, units and, where applicable, direction.
The scientific operator version remains `advection_comparison_version="Q-v1"`.
Files predating the component metadata remain readable and valid under their
original artifact contract.

## Downstream groups and normalization

`src/advection_components.py::grouped_gradient_advection()` takes the three
elementary components and $B'$. It returns `zonal`, `meridional`, `vertical`,
`horizontal`, `volume_total`, `boundary_motion` and `total`, calculated from
those components. It does not use the saved compatibility group or totals.
With `include_compression=True`, it also requires the common `adiabatic_term`
and returns `vertical_with_compression`:

$$
G_h=G_x+G_y,\qquad N_v=G_v+C,\qquad
S=G_h+N_v+B'+D_G.
$$

Keep $B'$ separate when diagnosing vertical-advection/compression cancellation.
The common `adiabatic_term` uses full temperature and the existing compression
calculation. Its legacy attributes are preserved; grouped results explicitly
carry the integrated heat units. No saved compression or storage values change.

Normalize each component or group using the same sample's pressure volume:

$$
\text{rate in K h}^{-1}
=\frac{3600}{\texttt{domain_volume}}\,\text{integrated contribution}.
$$

For example:

```python
from src.advection_components import grouped_gradient_advection

groups = grouped_gradient_advection(budget, include_compression=True)
rates = groups * (3600.0 / budget.domain_volume)
for field in rates:
    rates[field].attrs["units"] = "K h-1"
```

The helper validates the common one-dimensional time axis, finite components
and integrated gradient units. It does not mutate the input or silently align,
resample or fill missing times. Full artifact validation still owns exact
hourly coverage and provenance checks.

Existing flux fields keep `flux_contribution_<face>` and their signed face
semantics. Do not map $G_v$ to the top-face flux or invent gradient east/west
face contributions. The eventual HW-analysis adapter should preserve the
method identity and $B'$ alongside the primitive gradient components. That
adapter and changes to Stage-1 products are separate work.

## Implementation and validation

- `src/advection_components.py` owns component metadata and downstream grouping.
- `src/gradient_advection.py` attaches the metadata after integrating the
  existing terms; `src/run_outputs.py` records it through the existing path.
- `src/plot_diagnostics.py` derives horizontal advection from $G_x,G_y$.
- `scripts/validate_budget_artifacts.py` independently checks declared roles,
  required components and both total identities. A version-1 artifact may
  omit the compatibility horizontal field; the current writer retains it.
- `tests/test_advection_components.py` checks signed hand calculations,
  boundary separation, vertical cancellation, common-volume normalization,
  invalid inputs, serialization and deliberate contract corruption.

Component regrouping checks use 64 float64 epsilons times the gross magnitude
of the contributing integrals, including the saved absolute horizontal sums.
This permits changed summation order near cancellation without weakening
the existing direct algebra or legacy-reference checks. Local before/after
calculations must retain every saved numerical value, coordinate and legacy
attribute. No ERA5 retrieval or new scientific acceptance run is required for
this output-contract change.

## Local validation, 2026-12-17

Validation used the working tree based on `5399c8e626751e1cb7e69990e921ed631c18deb4`
in `dev_env` (Python 3.12.13, NumPy 2.3.5, xarray 2026.7.0, pytest 9.1.1).

- All **522 tests passed**, with warnings treated as errors, in 218.29 seconds.
  Ruff, Ruff formatting, `pip check`, all three CLI help checks, syntax checks
  for all 19 tracked shell/PBS scripts and `git diff --check` also passed.
- Before/after synthetic calculations with nonzero horizontal gradients and
  winds retained all **118 atmospheric-slab fields** and **114 surface-domain
  fields** exactly, including dtypes, coordinates and every existing attribute.
  The added metadata is the only saved-output change in these comparisons.
- The previously accepted 2021 annual file (4,414 samples, 138 fields, producer
  `5399c8e`) passed the historical artifact contract and the new grouping helper.
  Maximum regrouping differences were $7.60\times10^{-17}$ K/h for horizontal
  advection and $1.03\times10^{-16}$ K/h for advection including boundary motion.
  This was a read-only compatibility check of the existing result.
- Both comparison figures were byte-identical when rendered from that annual
  file by the baseline and updated plotting code in the same local environment.
  The comparison figure was also inspected at its original 2160-by-1800 size.

The full suite used normal host execution after the restricted execution
sandbox stalled threaded asyncio callbacks in existing Zarr tests. The same
isolated cache test passed in 3.02 seconds outside that sandbox.
