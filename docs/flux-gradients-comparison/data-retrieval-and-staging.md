# Data retrieval and staging for the gradient comparison

Investigation date: 2026-12-04. Inspected project commit:
`818c945c5d240133e3acd40300b289a63d3fd46d`, whose runtime code remains at the
pinned `production_development_staged` base
`c7c5e9f860516101533cf4173ee0a2f6f1412c19`.

This investigation is supported by source inspection, small synthetic probes,
local input metadata, and public ARCO metadata. No retrieval
or calculation code was changed, no new ERA5 field samples were downloaded,
and no remote jobs were submitted. The mathematical definitions remain those
in the [project scope](project-scope.md).

Following the user's two-mode and Venus-isolation decisions, the
[staging implementation plan](staging-implementation-plan.md) is now the
primary resource for agents. It owns the function ledger and implementation
sequence. This document retains the supporting observations and longer-term
coverage requirements; unresolved numerical choices are recorded in the
[numerical-design register](numerical-design-questions.md).

## 1. Recommendation

Add a versioned staging contract with selectable `full-cube` and `flux-cube`
modes. Both retain raw `T`, `w`, and `sp`, plus `T2m`, `u10`, and `v10`.
Full cubes additionally retain complete `u` and `v`; flux cubes retain the
existing compact wall-wind stencils. Retrieve the surface fields in both
modes and choose their numerical use separately for each calculation.
Preserve existing wall-only cache reads and the face-flux path as the reference.

For the first bounded pilot in either mode, retain all 37 native pressure
levels and the existing horizontal footprint and halo. This avoids losing
vertical stencil support before the near-surface operators have been selected.
The user-approved compact alternative, recorded on 2026-12-05, retains the
legacy integration selection plus one native level on each side, clipped at
1000 and 1 hPa. Both policies preserve the physical integration domain and
original cell bounds; the primary plan specifies their separate core and
support views.

The changes span field selection, cache identity and reconstruction, derivative
support, validation, campaign metadata, and research execution. Removing the
surface-variable rejection or storing additional wind values alone would
leave important parts of the input contract incomplete. Initial staging work
retains the acquired interval explicitly. The one-level vertical halo is in
scope. Automatic seasonal/yearly time halos, wider vertical support, and
numerical derivative choices remain later follow-ups.

## 2. Required fields and their roles

| Input | Required coverage | Role |
| --- | --- | --- |
| `T` | Full pressure-level volume and derivative support | Common mean and storage; full-temperature compression; construct `T'` for both advection methods |
| `u`, `v` | Full integration volume and horizontal halo | Horizontal gradient advection and the unchanged wall interpolation |
| `w` | Full pressure-level volume and support | Fluid pressure velocity `omega` for vertical advection, compression, and pressure-face fluxes |
| `sp` | Entire horizontal footprint and halo, including time support | Atmospheric occupancy, wall geometry, and Eulerian surface-pressure tendency `q_s` |
| `T2m` | Entire horizontal footprint and halo, aligned in time | Optional near-surface temperature reconstruction and surface anomaly estimate |
| `u10`, `v10` | Entire horizontal footprint and halo, aligned in time | Optional near-surface horizontal wind reconstruction |
| Coordinates and bounds | Original coordinates plus `p_start`, `p_end`, `p_mid` in Pa | Identical geometry, integration limits, and reproducible stencils |

Store raw temperature, not `T'`: the mean depends on the integration domain and
weights, and compression still requires full `T`. Construct `T'` and the
surface anomaly using the same calculated mean for both methods. Do not
precompute gradients, mask underground values, blend surface variables, or
derive `q_s` during retrieval. Those choices belong to the numerical experiment.

`q_s` is derived from the time dependence of surface pressure or the consistently
represented moving boundary. It is not a new source variable, and it must not
be replaced by the fluid `w` at the lowest pressure level. Surface pressure
must remain distinct from mean sea-level pressure.

The minimum new surface set is the three fields above. Skin temperature,
neutral 10 m winds, and accumulated surface fluxes are different quantities.
Geopotential or other auxiliary fields would need a separate justification if
a later reconstruction explicitly uses geometric height. The present pressure
coordinate masking does not itself require those additions.

## 3. Confirmed behavior of the current implementation

### Retrieval and field retention

The online ARCO adapter already maps `2m_temperature`,
`10m_u_component_of_wind`, and `10m_v_component_of_wind` to `T2m`, `u10`, and
`v10`. The local adapter expects `surface_temperature.nc`, `surface_ux.nc`,
and `surface_uy.nc` when surface variables are enabled.

The staged path rejects surface variables both in the retrieval CLI and in
`io.load_dataset()`. Its retrieval variable map omits them, its tile builder
does not retain them even if supplied, and reconstruction returns only the
five core fields. The entire path needs a shared field contract.

`select_wall_only_tile()` retains full selected `T`, `w`, and `sp`, but only
four wind-stencil columns for `u` and four rows for `v` in a sufficiently large
domain. Reconstruction expands these into canonical arrays with missing
interior velocities. This is adequate for the existing face calculation;
the existing staged/full-input regression tests exercise that calculation.

The current `use_surface_variables` switch couples acquisition to use of all
three surface fields. The `surface_variable_mode` parser offers additional
labels, but the active surface adjustment in `terms.py` is controlled by
`use_surface_variables`. Those labels do not provide independent temperature
and wind sensitivities.

### Geometry and derivative support

Vertical staging selects cells overlapping the requested integration interval.
It preserves pressure bounds derived from the original full level coordinate,
which must be retained. It does not explicitly retain a derivative halo. The
cache loader applies the same vertical selection again, so simply writing a
larger tile would not ensure that a gradient operator receives the extra levels.

The horizontal request and `margin_n` already provide one halo cell around the
resolved integration grid. `margin_n` removes cells from the requested box;
increasing it would shrink the physical integration domain. Derivative support
must be a separate setting, rather than an adjustment to the scientific box.

Time selection is also applied during loading and standardization. There is
currently one requested interval, rather than separate calculation and
support intervals. A new padded acquisition must survive these selections
until storage and boundary tendencies have been calculated.

### Validation and identity

The canonical schema validator checks variable names, dimensions, coordinate
order, temperature units, and regular time spacing. It does not establish
interior wind completeness, surface-field coverage, atmospheric stencil
coverage, or exact hourly spacing. These require explicit checks for the
requested method, while preserving valid face-only use of sparse winds.

The cache identifier includes source, time interval, domain request, benchmark
selection, and cache schema. It does not include wind-storage mode, surface
field inventory, or derivative-support requirements. The SQLite catalog stores
bounding coverage and request/source JSON, but no explicit capability contract.

Campaign schema version 1 permits only the existing staging settings. Shard
finalization requires every hour within the declared yearly season, rejects
outside-season times, and rejects overlapping tiles within a year. File hashes,
provenance, and hourly coverage are valuable existing checks, but do not prove
that the required interior and surface fields exist and are usable.

### Synthetic checks

The probes used five hourly samples, the native 37-level pressure coordinate,
a 43 by 43 grid at 0.25 degrees, and a one-cell margin leaving a 41 by 41
integration footprint. All supplied field values were finite. These are
structural probes, not atmospheric validation cases.

| Probe | Observed result |
| --- | --- |
| Reconstruct a surface-to-700 hPa wall-only tile | Only 2 of 41 interior columns contain finite `u`; only 2 of 41 rows contain finite `v`, or 4.878% coverage for each component |
| Apply `validate_schema()` to that reconstruction | Accepted, consistent with its existing face-flux purpose |
| Supply all three surface fields to the tile builder | None are retained |
| Stage the surface-to-700 hPa interval | 12 levels retained, ending at 700 hPa; 650 hPa support is absent |
| Stage an 850-to-700 hPa slab | Levels are 850, 825, 800, 775, 750, and 700 hPa; neither 875 nor 650 hPa is retained |
| Apply the canonical validator to a regular two-hour series | Accepted; exact-hourly enforcement needs an additional check |

The probes were reproduced in `dev_env` with warnings treated as errors and
writable plotting/font caches. Cache/shard hourly validation is stronger than
the general schema check; the two must not be confused.

## 4. Source availability and an existing local starting point

The configured source is
`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`.
The public [ARCO dataset description](https://github.com/google-research/arco-era5/blob/main/README.md)
documents the common pressure/surface grid and global hourly chunks. A direct
[metadata inspection](https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/.zmetadata)
confirmed all eight required fields and their units on the investigation date.

| Source fields | Native dimensions | Units | Chunk shape |
| --- | --- | --- | --- |
| `temperature` | time, level, latitude, longitude | K | 1 x 37 x 721 x 1440 |
| `u_component_of_wind`, `v_component_of_wind` | Same pressure-level grid | m/s | 1 x 37 x 721 x 1440 |
| `vertical_velocity` | Same pressure-level grid | Pa/s | 1 x 37 x 721 x 1440 |
| `surface_pressure` | time, latitude, longitude | Pa | 1 x 721 x 1440 |
| `2m_temperature` | Same surface grid | K | 1 x 721 x 1440 |
| `10m_u_component_of_wind`, `10m_v_component_of_wind` | Same surface grid | m/s | 1 x 721 x 1440 |

All eight arrays declare float32 storage. The store name ends in `zarr-v3`,
while this snapshot exposes `.zmetadata` and `.zarray` metadata. Treat the
dataset release name and the Zarr storage-format version as separate concepts.

The metadata snapshot was 132,785 bytes, with object generation
`1796365787904277` and SHA-256
`e3157173f8bd8047298ec14d562f8752a08bb2b8752b1461ddd3565e6937e6a2`.
It declared stable ERA5 coverage through 2026-08-31 and preliminary ERA5T
coverage through 2026-11-28. These are dated observations, not permanent
coverage promises. Validate the requested interval against the source's
declared valid range and preserve the chosen product status. Allocated array
shape alone does not establish actual data availability.

Field presence in metadata does not prove finite values or acceptable
below-ground behavior in a requested region and period. Those checks belong
to the bounded data pilot.

An existing local candidate is the ISCA-EHB dataset
`data/derived/era5/pnw_hotz_jja_full_profile_v1/year=1954/`, relative to that
separate repository. Metadata inspection found all five core NetCDF files,
each with 2,258 time samples and a 43 by 43 grid; the four pressure-level fields
contain all 37 levels. The three surface-variable files are absent.
This can support an initial investigation of the pressure-level-only operator
without re-retrieving those core fields. It is a candidate input, not a newly
validated EHB reference run or a decision on the primary study period.

If it is used, acquire any missing surface fields into a new comparison input
namespace and record their alignment and provenance. Preserve the original
ISCA-EHB files. Confirm coordinate equality, hours, units, source processing,
and checksums before treating the assembled inputs as a common dataset.

## 5. Proposed staging and loading contract

### Separate acquisition from numerical treatment

Introduce an explicit acquisition specification, separate from
`SurfaceBehaviour`. The updated example below illustrates the full-cube
contract; use `cube_mode: "flux-cube"` for the compact wind option. These
fields now belong to the implemented v3 cache contract. The serialized campaign
`staging.data_contract` for this example is:

```json
{
  "cube_mode": "full-cube",
  "surface_fields": ["T2m", "u10", "v10"],
  "pressure_coverage": "native-all",
  "vertical_halo_levels": 0,
  "source_pressure_limits_pa": [100.0, 100000.0]
}
```

The surface inventory is fixed for both new modes, not an acquisition toggle.
For `pressure_coverage: "integration"`, the normalized contract also records
the fixed one-level halo rule, with resolved core/support levels and source
endpoint clipping in provenance. It must not be confused with the legacy
unpadded selection documented in section 3.
Actual acquired times belong to the normalized source/time request. Initial
bounded pilots supply any time padding explicitly; automatic support windows
are not part of the first staging implementation.

A full-cube research cache should serve the pressure-level-only, temperature,
wind, and combined surface sensitivities. Numerical settings select how fields
are used and which estimator supplies the surface anomaly in `B'`. Storing a
field must not automatically activate it in the budget.

In `full-cube`, store canonical full `u` and `v` arrays on the same grid as
`T` and `w`; derive face values through the existing routine without also
storing a second copy of the winds. In `flux-cube`, keep compact `u_wall` and
`v_wall` and the existing sparse reconstruction. Both modes retain full-grid
surface fields. Preserve raw source values and masks; record any decoding
and unit conversions. Convert pressure and its bounds
consistently to Pa.

### Preserve separate support and integration views

The loader must return the acquired support fields, with explicit integration
indices or an equivalent documented view. Compute gradient stencils before
restricting them to the integration cells. Supply the face-flux path and the
common storage/compression calculation with the same integration geometry and
pressure selection as their reference.

The first pilot should keep all native pressure levels. Compact `integration`
acquisition must add one native neighboring level beyond each end of the
legacy overlap selection, with guards at the 1000/1 hPa sample endpoints.
For example, the 850-700 hPa core gains 875 and 650 hPa. The loader must retain
these values for a support request and return the unpadded core for the
existing face calculation. The limit applies to sample centers, not surface
pressure, original cell bounds, or bottom-overflow settings.

This acquisition choice does not finalize the derivative. An atmospheric
one-sided derivative needs enough valid points in each column, which cannot
be guaranteed by a fixed one-level halo near terrain. Source-grid endpoints
require an explicit boundary rule or a clear coverage failure in the later
calculation. Do not synthesize missing pressure levels or change the control
volume to make a stencil fit.

Additional support cells have no contribution to the integration weights.
Preserve the original full-coordinate pressure bounds and the requested
physical faces. Keeping extra support must not change `S`, `C`, or the
face-flux reference through a different mean or domain selection.

### Treat time support explicitly: numerical and campaign follow-up

The requirements below apply before evaluating the corresponding derivative
or accumulated diagnostics. The primary staging plan defers automatic
seasonal/yearly support to a separate change; its initial campaign validation
continues to enforce the declared season and reject outside-season samples.

For centered hourly storage and surface-motion derivatives, obtaining budget
samples from `t0` through `t1` requires raw inputs from `t0 - 1 hour` through
`t1 + 1 hour`. If a 49-sample trailing diagnostic must also be available at
`t0`, the raw start becomes `t0 - 49 hours`. Record analysis, budget, and
acquired intervals separately.

Keep daily/monthly storage tiles non-overlapping within an acquired interval
and combine them before differentiating. A tile boundary is not a physical
time-series endpoint. Extend campaign/shard validation to recognize declared
support outside the analysis season, including support crossing a year
boundary. Explicitly define ownership and equality checks for support shared
between yearly shards; retain rejection of conflicting overlaps. Do not
simply disable the current outside-season or duplicate-time checks.

### Version capabilities and preserve legacy caches

Use a new cache schema and fresh campaign IDs/output roots for the extended
contract. Preserve v2 identification and decoding for existing face-only runs.
Dispatch on the declared storage contract and validate actual variables and
coordinates before calculation. A v2 cache may satisfy a face request but
must fail early for a full gradient request.

Include field inventory, wind-storage mode, support requirements, actual
coordinate coverage, source identity, and schema version in normalized
acquisition metadata and cache identity. Preserve a source metadata digest
and available source generation/validity information as provenance. Capability
checks must apply to exact matches, covering tiles, time mosaics, and resume
decisions. Existing files alone are not proof that a new request is satisfied.

Version the campaign contract and update catalog/shard validation together.
If the SQLite columns change, update `TILE_COLUMNS` and the schema checks in
`shard_artifacts.py`; do not silently mix old and new catalog layouts. A field
set with surface data may satisfy a calculation that does not use those fields,
but the reverse is invalid. Benchmark fields remain a separate optional
capability, with their existing full-column scientific restriction.

## 6. Storage, network, and memory implications

The following are calculated uncompressed data-variable payloads for the
synthetic 43 by 43 example, float32 values, and 744 hours. They exclude
coordinates, metadata, derivative padding in time, benchmark fields, codec
effects, and temporary arrays. They are not measured disk or peak-memory use.

| Retained fields and levels | MiB per 31-day month | Relative to the current 12-level wall tile |
| --- | ---: | ---: |
| Existing wall winds, full `T`/`w`/`sp`, 12 levels | 142.36 | 1.00 |
| Full winds and core fields, 12 levels | 257.14 | 1.81 |
| Full winds, core and surface fields, 12 levels | 272.88 | 1.92 |
| Full winds, core and surface fields, 37 levels | 797.65 | 5.60 |

For a retained horizontal grid of `Ny` by `Nx`, `L` levels, `Nt` hours, and
`b` bytes per value, the complete eight-field payload is
`b * Nt * Ny * Nx * (4*L + 4)`. The all-level pilot has a visible local-storage
cost; do not describe every full-volume extension as merely doubling storage.

The source chunks are global and contain all 37 pressure levels for one
variable and hour. Each decodes to 153,659,520 bytes; a surface-field chunk
decodes to 4,152,960 bytes. Because the existing wall retrieval already needs
the core wind chunks, retaining the regional interior does not expand their
unique source-chunk footprint. This is an inference from the chunk layout,
not a measured claim of unchanged network traffic or runtime. Adding three
surface fields increases decoded source payload by about 2.01% relative to
the four pressure-level fields plus surface pressure; compressed traffic and
request behavior still require measurement.

Keep `chunks=None` when opening the remote store, select fields and acquired
extents before materialization, and preserve source/filesystem closure and
bounded retry behavior. The current loop loads each selected variable into
the tile and retains earlier variables, so its peak memory includes the whole
selected tile plus decoding and write buffers. Loading variables sequentially
does not bound memory to one variable.

Use a short day-sized acquisition for the first resource measurement and
then size tile duration and concurrency from measured peak memory, elapsed
time, and transferred bytes. Consider bounded time blocks written to the
temporary Zarr store before atomic publication if full tiles become too large.
Keep a complete vertical column within an analysis chunk; horizontal gradient
evaluation must handle Dask chunk boundaries correctly. The current local
chunk target is 12 time samples, all retained levels, and 36 by 36 horizontal
cells. Neither that layout nor the existing 8 GB retrieval request establishes
capacity for a new region/profile.

## 7. Implementation boundaries

| Location | Required change |
| --- | --- |
| `src/specs.py`, `src/cli.py` | Express acquisition capabilities/support independently of surface-treatment choices |
| `src_arco/variables.py`, `src/io.py` | Share core/surface maps; retain requested surface fields; enforce alignment, units, and method-specific input coverage |
| `src_arco/selection.py` | Dispatch both cube modes; retain surface fields, add the compact one-level vertical halo with 1000/1 hPa guards, and preserve core geometry and bounds |
| `src_arco/cache.py` | Version identity/lookup/reconstruction; validate capabilities for all lookup and resume paths |
| `scripts/staged_arco_retrieval.py` | Propagate the acquisition specification through parent/child attempts; select all requested fields; preserve bounded materialization, cleanup, and atomic writes |
| `src_arco/campaign.py`, campaign/manifest CLIs | Version normalized field, profile, support, and time-window settings |
| `src_arco/shard_artifacts.py`, `src_arco/consolidation.py` | Validate actual field coverage, catalog compatibility, declared acquired times, checksums, and common source/producer provenance; core/support time ownership is a later extension |
| `src_arco/run_manifest.py`, scheduler adapters | Preserve acquisition identity and resource evidence; support an explicitly separate research execution contract |
| `scripts/run_budget.py`, gradient integration boundary | Keep input support through derivative evaluation while preserving the reference integration view |
| `tests/` | Extend input-contract, numerical-equivalence, chunk-boundary, campaign/resume, and provenance regressions |

Local NetCDF loading also needs an exact coordinate/time alignment check:
`xr.merge(..., compat="identical")` does not itself require equal coordinate
indexes across component files. Compare indexes explicitly or use an exact
join after standardization; do not accept missing values introduced by a
coordinate union as usable gradient input.

## 8. Research execution and validation sequence

The production submission preflight requires the live
`production_development_staged` tip and its matching upstream. Production
dependency validation also checks that branch identity. The new project
branch is intentionally ineligible. Extensive research validation must be
possible before production integration.

Add a dedicated research submission/manifest path on this project branch
when remote execution is needed. Reuse retrieval, shard, and consolidation
mechanisms, but explicitly record the research branch, clean exact commit,
acquisition contract, environment, resources, and fresh cache namespace.
Preserve the production preflight and its strict defaults. Do not bypass it
with a branch override or merge experimental calculations into production
merely to run a validation job. Track and submit any future remote workload
through command center and the applicable scheduler workflow.

Use the user-designated `ehb-flux-gradients-comparison/` Venus workspace, with
separate `development/`, `production/`, and `campaign-data/` paths. The primary
plan specifies its `EHB_FG_*` settings, path isolation, and new research
adapter. The actual remote location remains to be verified before deployment.

The primary plan owns the staging implementation order. The broader research
validation progression is:

1. Define the acquisition specification, capability checks, and legacy/new
   schema dispatch using synthetic full-volume and sparse-wall fixtures.
2. Support both wind modes and raw surface fields through selection, writing,
   reconstruction, identity, campaign, and shard validation. Test a fully
   offline round trip and reject missing required capabilities early.
3. Before the numerical comparisons, complete the required pressure/time
   support and integration views. Test top/bottom boundaries, terrain,
   month/year seams, missing hours, and local-component misalignment. Automatic
   campaign time padding and duplicate/shared support ownership are a
   follow-up to the initial staging changes.
4. Reproduce the inherited face calculation from matched full-input and staged
   views. Surface fields present but disabled must not activate a sensitivity.
   Check common storage/compression and independently validate new diagnostics.
5. Run a bounded real-data acquisition after choosing the pilot and its
   requirements. Check all eight fields, actual coverage/finite values,
   underground stencil flags, checksums, units, and source validity. Measure
   memory, network requests/bytes, disk use, and walltime before scaling.
6. Execute the four surface-information sensitivities against the same frozen
   input set, with independent temperature/wind choices and a declared `B'`
   estimator. Only then extend the study period and Stage 2 analysis.

The initial concrete data choices still to decide are the pilot period and
region, whether to reuse the existing local core files, and the required
initial temporal support. The 37-level pilot is the recommendation here;
compact vertical profiles and larger resource requests require subsequent
evidence. No scientific acceptance thresholds are inferred from the structural
probes in this investigation.

## 9. Evidence and source pointers

The local metadata snapshot, compact probe results, and reproducibility script
are retained under the ignored project-relative directory
`tmp/flux-gradients-comparison/retrieval-audit-20261204/`. The findings above
record the quantities needed to review the proposal independently of that
scratch directory. No generated evidence is committed as source code.

- [Current input adapters](../../src/io.py)
- [Canonical validator](../../src/validate.py)
- [Tile selection and reconstruction](../../src_arco/selection.py)
- [Cache identity, coverage, and time mosaics](../../src_arco/cache.py)
- [Retrieval and child-attempt lifecycle](../../scripts/staged_arco_retrieval.py)
- [Campaign contract](../../src_arco/campaign.py)
- [Shard manifests](../../src_arco/shard_artifacts.py)
- [Consolidation checks](../../src_arco/consolidation.py)
- [Production provenance](../../src_arco/run_manifest.py)
- [Production submission requirements](../../schedulers/README.md)
- [Existing cache regressions](../../tests/test_arco_cache.py)

Read these at the inspected commit when reproducing the audit. Source links
on the research branch will evolve as implementation proceeds.
