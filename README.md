# EHB flux and gradient comparison

This worktree hosts the research branch
`project/flux-gradients-comparison` of the Eulerian Heat Budget repository.
Its starting point is `production_development_staged` at
[`c7c5e9f860516101533cf4173ee0a2f6f1412c19`](https://github.com/mhpereir/eulerian_heat_budget/commit/c7c5e9f860516101533cf4173ee0a2f6f1412c19).

The project has two stages:

1. Compare face-flux and volume-gradient advection, including the moving
   surface contribution, and test their sensitivity to near-surface data and
   reconstruction choices.
2. Examine cancellation between compression and vertical advection, then
   their relationship to horizontal advection.

The [staging implementation plan](docs/flux-gradients-comparison/staging-implementation-plan.md)
records the implemented acquisition contract. It specifies selectable
`flux-cube` and `full-cube` staging, mandatory retrieval of `T2m`, `u10`, and
`v10` in both modes, a separate calculation gate, the function change ledger,
compatibility requirements, tests, and ordered implementation steps.

The [gradient implementation plan](docs/flux-gradients-comparison/gradient-advection-implementation-plan.md)
records the implemented calculation: legacy flux without surface data, legacy flux
with its existing surface treatment, and gradient advection with surface data
enabled by default in the comparison. Vertical method Q uses NumPy, assigning
the surface proxies to surface pressure without height corrections. Method I
is deferred until the rest of the pipeline works. The plan maps functions,
deterministic tests developed with each section, and a later audit of whether
those tests independently guard the mathematical and physical claims.

The [gradient output contract](docs/flux-gradients-comparison/gradient-output-contract.md)
defines the saved zonal, meridional and vertical integrals, separate surface
boundary motion, and totals. Shared downstream grouping derives horizontal
advection and vertical advection plus compression from those components.

Read the [project scope](docs/flux-gradients-comparison/project-scope.md)
for the mathematical contract and experiment design, and the
[numerical-design questions](docs/flux-gradients-comparison/numerical-design-questions.md)
for the original surface-value placement, derivative, and partial-cell concerns.
The [retrieval investigation](docs/flux-gradients-comparison/data-retrieval-and-staging.md)
supplies the source inspection and data-availability evidence behind the plan.

The [gradient performance design](docs/flux-gradients-comparison/gradient-advection-performance-design.md)
defines the proposed block execution architecture and numerical-equivalence goals.
Its [implementation and test plan](docs/flux-gradients-comparison/gradient-advection-performance-implementation-plan.md)
maps the changes to functions, exact checks, float64 roundoff tolerances and
performance targets. The block kernel is implemented and tested locally; the
[performance validation record](docs/flux-gradients-comparison/gradient-advection-performance-validation.md)
records numerical equivalence and measured kernel timings. Matched ERA5/Venus
performance acceptance remains a separate step.

Dual staging, loading, versioned provenance, and the isolated execution adapter
are implemented, with offline tests and paired ERA5 acceptance. See the
[implementation and validation record](docs/flux-gradients-comparison/staging-validation.md),
the [ERA5 acceptance results](docs/flux-gradients-comparison/era5-acceptance-results.md)
and the [research adapter guide](schedulers/flux_gradients_comparison/README.md).
The [gradient validation record](docs/flux-gradients-comparison/gradient-advection-validation.md)
describes the numerical choices, deterministic controls, output contract and
remaining real-data acceptance work. Activate the comparison explicitly:

```bash
python scripts/run_budget.py --region pnw_bartusek \
  --data-source staged_arco_cache --staged-cache-root "$EHB_FG_CACHE_ROOT" \
  --zg-top-pa 30000 --zg-bottom pressure_level --zg-bottom-pa 50000 \
  --no-allow-bottom-overflow --time-start 2021-05-01T00:00:00 \
  --time-end 2021-10-31T23:00:00 \
  --advection-comparison flux-gradient-surface --vertical-gradient-method Q \
  --output-root "$EHB_FG_OUTPUT_ROOT" --write-netcdf --diagnostic-plots
```

The preset requires full-cube winds and all three surface fields. Omit the
legacy global surface flags; the preset resolves each method separately.
For the full-atmosphere benchmark, use `--advection-comparison flux-gradient`
with `--include-benchmark-variables`, a 100 Pa top and surface-pressure bottom.
This evaluates legacy flux without surface correction and surface-aware Q.
The [2021 full-column experiment](docs/flux-gradients-comparison/full-column-advection-2021-plan.md)
defines benchmark/top-face alignment, staging and validation.
The inherited face-flux calculation remains the default. Any eventual integration into
`production_development_staged` requires extensive numerical verification and
a separate integration decision.

Scientific implementation remains in `src/`, cache adapters in `src_arco/`,
orchestration in `scripts/`, and tests in `tests/`. Study documentation belongs
in `docs/flux-gradients-comparison/`; versioned experiment definitions are
planned under `experiments/flux-gradients-comparison/`. Generated artifacts
belong in ignored, uniquely named run directories under `results/` or a
configured external output root.

Future Venus execution uses the separate `ehb-flux-gradients-comparison/`
workspace, with `development/`, `production/`, and `campaign-data/` beneath
it. New `EHB_FG_*` settings must isolate source, caches, outputs, and logs from
the existing EHB project. Its actual remote path will be verified before any
deployment; no remote deployment is part of this implementation.

The inherited [budget derivation](docs/Eulerian%20Heat%20Budget%20-%20Reformulation.md)
and [code outline](docs/code_outline.md) describe the starting implementation.
