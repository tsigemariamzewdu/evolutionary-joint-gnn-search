# Phase 2 Mathematical-Rigor and ACO Revision Protocol

## Purpose

This is a new, separately labelled study authorized on 18 December 2026. It
does not rewrite the completed comparative experiment or reuse its proposed-
method outcomes under a different name. Unchanged full-GNN, random-pruning,
DropEdge, and UGS records remain valid comparators; every condition affected by
the revised backbone or objective is rerun.

## Mandatory formulation

Let the observed undirected graph be `G=(V,E)` with `n=|V|`, `m=|E|`, and `c`
connected components, counting isolated vertices. For every observed edge
`(u,v)`, compute label-free cosine similarity from the row-normalized node
features. Deterministic Kruskal ordering uses decreasing cosine similarity and
canonical endpoint order for ties. The resulting maximum spanning forest
`F_cos` contains `n-c` edges.

For a binary mask `z` over non-forest edges, the decoded graph is

`E'(z) = F_cos union {e in E \ F_cos : z_e = 1}`.

Consequently, `F_cos subset E'(z) subset E`; every originally nontrivial
component remains connected; and no originally non-isolated vertex becomes
isolated. A requested target `k=round(rho*m)` is feasible exactly when
`n-c <= k <= m`.

For architecture depth `L`, hidden width `d_h`, and retained unique undirected
edge count `|E'|`, the revision-guide objective is

`MAC_guide(E',L,d_h) = L * (n*d_h^2 + |E'|*d_h)`.

Search uses two minimization objectives:

1. `1 - validation_accuracy`, after weights are trained only on training labels;
2. `MAC_guide`.

NSGA-II non-dominated rank and crowding distance control tournaments and
environmental selection. The final candidate is the Pareto member minimizing
the predeclared equal-weight compromise

`0.5*(1-validation_accuracy) + 0.5*(MAC_guide/B_GCN)`,

where `B_GCN` is the guide MAC count of the fixed two-layer, 64-channel GCN at
the condition's edge budget. Existing architecture-specific propagation and
dense MAC counts are retained as secondary audit metrics.

## Matched component study

- Datasets: Cora, CiteSeer, PubMed, Flickr.
- Paired seeds: 3101--3115.
- Candidate budget: 40 unique candidates per condition and seed.
- Candidate training: at most 60 epochs, validation patience 15.
- Final retraining: at most 200 epochs, validation patience 50.
- Primary component budget: 70% edge retention.
- Secondary proposed-method budget: 90% edge retention.
- Conditions: architecture-only full graph; graph-only cosine-forest
  sparsification with fixed GCN; joint Pareto search without repair; and full
  cosine-forest-repaired joint Pareto search.
- Test labels and metrics remain inaccessible until one seed-specific winner is
  frozen and retrained.

The matched component rerun contains 300 seed-level tasks. The six unchanged
strong baselines are read from the completed comparative result tree and are
not retrained.

## Optional ACO hybrid ablation

The guide asks for ACO or BGWO. This study selects ACO because its pheromone
state maps directly to the edge-mask genes and can incorporate the requested
cosine homophily without introducing labels.

On Flickr at 20% retention (80% sparsity), compare:

1. cosine-forest-repaired Pareto GA;
2. the same GA with ACO-guided non-backbone proposals.

Both use seeds 3101--3115 and 40 unique candidate fits. Pheromones are initialized
uniformly, evaporated by a versioned rate, bounded away from zero, and reinforced
from validation-derived Pareto survivors. Proposal weights combine pheromone
and nonnegative normalized cosine similarity. Test outcomes never affect the
pheromone state. The primary hybrid contrast is paired test accuracy analyzed
with the two-sided Wilcoxon signed-rank test using Pratt zeros at alpha 0.05;
effect size and all raw outcomes are reported regardless of direction.

## Feasibility boundary

The guide's `|E_MST|=|V|-1` identity holds only for connected graphs. For the
approved datasets the forest-imposed minimum retention and maximum sparsity are:

| Dataset | Minimum retention | Maximum sparsity | Input isolated vertices |
|---|---:|---:|---:|
| Cora | 49.83% | 50.17% | 0 |
| CiteSeer | 63.47% | 36.53% | 48 |
| PubMed | 44.48% | 55.52% | 0 |
| Flickr | 19.84% | 80.16% | 0 |

Flickr at 80% sparsity is therefore the only feasible point in the requested
80--90% range. Ninety-percent sparsity is infeasible on all four datasets while
`F_cos subset E' subset E` is enforced. The manuscript will state this proof and
will not manufacture a 90% result by dropping the backbone or inventing edges.

## Compute and stopping rules

The study contains 330 new seed-level tasks. Recorded D-020 timings imply about
35--40 aggregate machine-hours, with an estimated 12--18 hours elapsed when
split across the existing x86 machine and three concurrent workers on the M4
Pro. Unit tests and one no-test smoke per new method must pass before locked
runs. Infrastructure failures may be retried with the identical configuration
and seed; predictive outcomes cannot trigger hyperparameter changes, exclusions,
or additional seeds.
