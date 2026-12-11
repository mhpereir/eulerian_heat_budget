# 2021 atmospheric control: flux and gradient advection

The May-October 2021 PNW control completed at calculation commit
`097c7ebb5e94a3d4992707f04fc475f8db264e71` on
`project/flux-gradients-comparison`. The retrieved output passes artifact,
provenance and strict legacy-reference checks. All 12 original PNGs were opened
at their native resolution. This establishes the first real-data comparison;
it does not establish independent physical closure or validate a surface domain.

## Experiment and execution

- Region: PNW Bartusek, requested 40-60 N and 130-110 W, margin one.
  Resolved outer faces: 40.125-59.875 N and 129.875-110.125 W.
- Fixed 500-300 hPa atmospheric slab; bottom overflow disabled.
- Accepted full-cube campaign:
  `pnw-2021-mayoct-500-300-full-cube-native-20261205`.
- Input producer: `e5824dc4af5463d20c0460823179b8c1e902ac04`.
- Calculation identity: `pnw-2021-gradient-q-20261210-r01`, PBS
  `2594106.venus`, command-center A6-R003.
- Settings SHA256:
  `6761afc937814b64658874fec10ad31661fdffe52a874cda155bb870e109c512`.
- PBS finished with exit 0 on venus01. Requested four CPUs, 32 GB and 12 hours;
  observed walltime 05:45:23, CPU time 06:17:17 and peak memory 34825376 KB
  (33.21 GiB). Future annual allocations need headroom above this observed peak.
- The worker and subsequent deployment inspection both identified the clean
  pinned calculation commit. The input cache and earlier results were preserved.

The local evidence directory is
`results/flux-gradients-comparison/20261210_pnw_2021_Q_097c7eb/`.
It contains the original annual output, reference output, PBS logs, SHA256
inventory, artifact reports and reproducible hourly summary script. The remote
paths and accounting are retained in its provenance records.

## Artifact and reference checks

There are exactly 4414 unique hourly outputs, from 2021-05-01 01:00 through
2021-10-31 22:00 UTC, after excluding the two derivative endpoints. All 118
saved variables are finite. The original 29-variable projection matches the
accepted legacy full-cube reference exactly, including numeric arrays and
metadata. No comparison tolerance or scientific operator was changed.

All 16 transferred files, including 12 PNGs, the NetCDF, run metadata,
execution record and PBS log, match their remote SHA256 checksums. The NetCDF
SHA256 is `c84fa0a956022faea107641c263effbee96f42722bb84dd12fa1c50f113b99f5`.
The legacy reference SHA256 is
`c8e63ee1ac7ad96859c22de28da413baece8659da79d2f00cfbd6490a1e4deb3`.

The first artifact-check attempt rejected the omitted constant-temperature CLI
switch, saved as null, although the pinned runtime default was false. The
validator now resolves an omitted switch from the run's exact Git configuration,
records that source and its SHA256, and rejects unverifiable or enabled settings.
It does not infer historical defaults from the current checkout. The initial
failure report and the original run metadata are retained. The corrected check
passes without rewriting any retrieved artifact. The correction passed all 400
local tests with warnings treated as errors (122.53 seconds), Ruff and format
checks, all three CLI help checks and diff checks. The 16 new regression cases
cover pinned defaults, explicit overrides and unverifiable metadata.

## Hourly comparison

All rates below use the same occupied volume: multiply the saved integrated
terms by $3600/\mathcal V$ to obtain K per hour. No smoothing or selected-event
window is used for these statistics.

| Quantity | Value |
| --- | ---: |
| Legacy flux advection RMS | 0.209359 K/h |
| Gradient Q plus boundary advection RMS | 0.207682 K/h |
| RMS of flux minus gradient | 0.00331928 K/h |
| Difference RMS divided by flux RMS | 1.58545% |
| Maximum absolute method difference | 0.0118737 K/h |
| Mean flux-minus-gradient difference | -2.13963e-7 K/h |
| Flux-gradient Pearson correlation | 0.999905674 |
| Maximum absolute flux surface-on minus surface-off difference | 4.27421e-9 K/h |

The operators agree closely in this control but are not identical. The 1.58545%
statistic is a relative operator difference, not a measured error bound.
Storage, compression and geometry are shared. Both diagnosed diabatic quantities
remain residuals, so their arithmetic identities do not independently validate
physical closure.

The moving-surface term, volume tendency, horizontal terrain-affected volume
and contribution, occupied underground-center volume, missing gradient volume
and raw underground vertical-donor volume are all zero. Vertical boundary
reconstruction covers 25% of the occupied volume: this is the two partial cells
at the fixed 300 and 500 hPa faces, not terrain exposure. This atmosphere-only
domain requires the surface option to have exactly no effect and cannot test
near-surface sensitivity. The recorded 4.27421e-9 K/h surface-on/off discrepancy
was traced to dtype promotion and dimension reordering in the inactive legacy
adjustment, which changed floating-point averaging and reduction. The
[inactive-adjustment correction](gradient-advection-validation.md#inactive-surface-adjustment-correction)
returns the original field and adds exact-equality regressions. The statistics
and artifacts above retain the original calculation at `097c7eb`; they have not
been regenerated with the correction.

## Visual inspection

Start with `annual/plots/diagnostics/gradient_advection_comparison.png` and
`gradient_terrain_exposure.png`. Both are 2160 by 1800 pixels and show all six
months, readable axes and complete legends. The first figure shows the three
estimates, horizontal/vertical gradient components and signed differences. The
second confirms the zero terrain indicators and 25% fixed-face reconstruction.

The ten inherited figures were also opened at their original dimensions. Their
constant-volume scatter and single binned point are expected for this fixed
slab. The per-face advection figure retains a large overlapping legend, which
limits readability of its upper panel; use the new comparison figure first.
Original figures remain unchanged for provenance. The legacy reference has no
PNGs, so pixel comparison with that reference is unavailable.

Method I, the surface-intersecting pilot, the independent physics-test audit
and the later vertical-cancellation analysis remain separate follow-up work.
This result does not authorize production integration or branch retirement.
