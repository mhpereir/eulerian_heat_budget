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

Read the [draft project scope](docs/flux-gradients-comparison/project-scope.md)
for the mathematical contract, experiment design, directory structure,
validation requirements, and decisions still to make before implementation.
The [data retrieval and staging investigation](docs/flux-gradients-comparison/data-retrieval-and-staging.md)
sets out the required input coverage, cache changes, and research validation path.

The initial project change contains documentation only. The inherited
face-flux calculation remains the default. Any eventual integration into
`production_development_staged` requires extensive numerical verification and
a separate integration decision.

Scientific implementation remains in `src/`, cache adapters in `src_arco/`,
orchestration in `scripts/`, and tests in `tests/`. Study documentation belongs
in `docs/flux-gradients-comparison/`; versioned experiment definitions are
planned under `experiments/flux-gradients-comparison/`. Generated artifacts
belong in ignored, uniquely named run directories under `results/` or a
configured external output root.

The inherited [budget derivation](docs/Eulerian%20Heat%20Budget%20-%20Reformulation.md)
and [code outline](docs/code_outline.md) describe the starting implementation.
