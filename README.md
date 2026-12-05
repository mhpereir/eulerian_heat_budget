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
is the implementation contract. It specifies selectable
`flux-cube` and `full-cube` staging, mandatory retrieval of `T2m`, `u10`, and
`v10` in both modes, a separate calculation gate, the function change ledger,
compatibility requirements, tests, and ordered implementation steps.

Read the [project scope](docs/flux-gradients-comparison/project-scope.md)
for the mathematical contract and experiment design, and the
[numerical-design questions](docs/flux-gradients-comparison/numerical-design-questions.md)
for unresolved surface-value placement, derivative, and partial-cell choices.
The [retrieval investigation](docs/flux-gradients-comparison/data-retrieval-and-staging.md)
supplies the source inspection and data-availability evidence behind the plan.

Dual staging, loading, versioned provenance, and the isolated execution adapter
are implemented and covered by offline tests. See the
[implementation and validation record](docs/flux-gradients-comparison/staging-validation.md)
and the [research adapter guide](schedulers/flux_gradients_comparison/README.md).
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
