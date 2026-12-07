# Phase 7 Implementation Summary — Topology-Aware Pareto Search

## Current status

Phase 7 is complete. The implementation, unit tests, no-test smoke run,
720-candidate Pareto experiment, 24-fit fidelity study, frozen selection, and 36
locked final retrains completed on 2026-12-06.

Phase 7 is a declared method revision. It does not replace, delete, or reinterpret
the negative Phase 6 result. Cora is development evidence because its test results
have already been inspected. An unchanged ten-seed confirmation has now completed
on previously unevaluated CiteSeer; its result and narrower claim boundary are in
`docs/CITESEER_CONFIRMATION_RESULTS.md`.

## Resource-aware objectives

NSGA-II-style selection minimizes three objectives simultaneously:

1. validation cross-entropy;
2. retained unique-edge ratio;
3. directed-message cost normalized by the full-graph Phase 1 GCN.

The third objective is a transparent deployment-work proxy, not measured energy or
hardware latency. Pareto hypervolume uses the fixed reference `(2.5, 1.0, 10.0)`.
One compromise per run is frozen using the equal-weight mean of each objective
divided by its reference coordinate. Test metrics never enter Pareto selection,
hypervolume, compromise selection, topology repair, or fidelity analysis.

## Topology-aware graph variation

Each direct mask is deterministically repaired to:

- remain inside its declared retention interval;
- preserve complete undirected edge pairs; and
- give every node with observed incident edges at least one retained edge.

An equal-weight label-free priority combines normalized endpoint-feature cosine,
open-neighborhood Jaccard similarity, and endpoint-degree structural importance.
Uniform graph crossover is followed by retention-preserving swaps. Among small
random pools, mutation prefers removing low-priority eligible edges and adding
high-priority absent edges. This keeps stochastic exploration while making edge
variation less destructive than independent Phase 6 bit flips.

## Matched protocol

| Constraint | Retention interval | Evolution candidates | Random candidates |
|---|---:|---:|---:|
| High | 70–95% | 60 per seed | 60 per seed |
| Wide | 50–95% | 60 per seed | 60 per seed |

Both methods use seeds 1001–1003, identical architecture space, training fidelity,
information, objective definitions, hypervolume reference, and candidate counts.
Candidates train for at most 80 epochs/patience 20. Evolution uses population 12,
crossover 0.8, architecture mutation 0.2, and graph swap fraction 0.005.

The two constraint intervals are an explicit ablation. Phase 7 does not silently
choose the interval that looks best after test evaluation.

## Fidelity-rank diagnostic

Twelve deterministic high-retention joint candidates are separately trained from
identical initial weights for 30 and 120 epochs. Spearman correlation of validation
loss ranks and top-quartile overlap quantify whether cheaper candidate evaluation
preserves selection order. This diagnostic is reported after the protocol is
frozen and cannot modify the current run.

## Verification evidence

The repository currently has 66 passing tests after the CiteSeer/PubMed dataset
adapters and frozen configurations were added. Resource-aware tests cover topology repair,
minimum degree, retention bounds, topology-aware crossover/mutation, Pareto
dominance, nondominated sorting, exact three-dimensional hypervolume, deterministic
seeded evolution/random search, uniqueness, and hard budget completion.

Smoke artifact:
`results/resource_aware_search/cora_resource_aware_joint_search_smoke_20261206T103847Z`.

It completed 32/32 search candidates and 8/8 paired fidelity fits with zero
failures and zero test evaluations. All graphs had zero isolated nodes, all
retention constraints held, Pareto fronts and positive hypervolumes were produced,
and low/high fidelity pairs used identical seeds. Smoke fitness and rank outcomes
are operational evidence only.

## Pareto-search results

| Constraint/method | Hypervolume | Front size | Selected validation loss | Retained edges | Normalized messages |
|---|---:|---:|---:|---:|---:|
| High evolution | 3.8790 ± 0.2724 | 13.3 | 0.8119 | 0.7961 | 0.7357 |
| High random | 4.1886 ± 0.1430 | 9.7 | 0.7715 | 0.7815 | 1.0691 |
| Wide evolution | 5.6454 ± 0.6274 | 13.3 | 0.8838 | 0.6633 | 0.9086 |
| Wide random | 6.5014 ± 0.0704 | 11.7 | 0.8757 | 0.6180 | 0.9523 |

Random search had higher observed mean hypervolume under both constraints. The
paired evolution-minus-random difference was −0.3097 for high retention, 95%
interval [−1.2989, 0.6796], and −0.8560 for wide retention, interval [−2.2402,
0.5282]. Neither difference is reliable with three seeds, but the primary Pareto
outcome does not favor evolution.

## Fidelity-rank result

The 30-versus-120-epoch validation-loss ranks had Spearman rho 0.5385
(descriptive p=0.0709). Two of three high-fidelity top-quartile candidates were
also in the low-fidelity top quartile. Candidate fidelity preserves ranking only
moderately, which helps explain noisy winner behavior and supports a later
speed–fidelity ablation rather than assuming cheap rankings are exact.

## Locked final results

| Constraint/method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | 0.7611 ± 0.0462 | 0.7516 ± 0.0448 | 0.7961 | 0.7357 | 77,004 |
| High random | 0.7696 ± 0.0195 | 0.7605 ± 0.0163 | 0.7815 | 1.0691 | 129,996 |
| Wide evolution | 0.7541 ± 0.0154 | 0.7437 ± 0.0152 | 0.6633 | 0.9086 | 78,864 |
| Wide random | 0.7446 ± 0.0203 | 0.7397 ± 0.0270 | 0.6180 | 0.9523 | 145,740 |

Wide evolution has the most encouraging descriptive result: +0.0096 accuracy over
wide random, along with lower mean message cost and substantially fewer parameters.
However, it retained 0.0453 more edges, its mean Pareto hypervolume was lower, and
the accuracy interval [−0.0095, 0.0286] includes zero. High evolution had lower
accuracy than high random but substantially lower observed message and parameter
costs; those intervals also include zero.

The scientifically correct conclusion is that topology/resource-aware evolution
produced some promising deployment trade-offs but did not establish a reliable GA
advantage. P4 is implemented because resource cost enters selection. A superiority
claim requires an unchanged confirmatory experiment on untouched datasets.

## Cost and audit

- Search candidates: 720/720; failures and search test accesses: 0.
- Fidelity fits: 24/24 with paired initialization and no test access.
- Final retrains/locked tests: 36/36.
- Candidate epochs: 42,140; fidelity epochs: 1,800; final epochs: 4,294.
- Candidate-training time: 2,576.36 seconds.
- Fidelity-training time: 92.90 seconds.
- Final-training time: 208.64 seconds.
- End-to-end time: 3,067.45 seconds (51.12 minutes).
- Peak RSS: 603,372 KiB (approximately 589 MiB).
- Artifact size: approximately 156 MiB.
- Pre-test SHA-256:
  `d46b4d21bf6094115758b6e913a7c66b1fa0ae49e6c9fcf8e810d24a82291ee5`.

Reportable artifact:
`results/resource_aware_search/cora_resource_aware_joint_search_20261206T104506Z`.

## Acceptance and limitations

Phase 7 satisfies resource-objective, hard-constraint, constraint-ablation,
fidelity-rank, matched-budget, topology-validity, repeated-seed, cost-separation,
and locked-evaluation criteria. Limitations are three seeds, one development
graph, moderate rank agreement, equal candidate counts but unequal compute, a
hand-defined message proxy/reference, and direct masks that do not establish
scalability. No publication claim should describe Cora as untouched confirmation.

## Unchanged CiteSeer confirmation update

The D-016 confirmation reused the exact Phase 7 method hashes and changed only
the dataset and predeclared seeds. It completed 2,400 search candidates over ten
paired outer seeds, 24 fidelity fits, and 120 locked final retrains.

The primary hypervolume comparison remained inconclusive: high evolution minus
random was +0.0497 with 95% interval [−0.0405, +0.1398], while wide evolution
minus random was −0.0607 [−0.2168, +0.0953]. Under the frozen wide constraint,
however, evolution improved accuracy by +0.0451 [+0.0137, +0.0764], improved
Macro-F1 by +0.0420 [+0.0131, +0.0709], and reduced normalized message cost by
−0.2566 [−0.4385, −0.0748] at essentially unchanged retention.

This is positive confirmation of a condition-specific predictive/message-cost
trade-off, not general Pareto dominance or universal GA superiority. See
`docs/CITESEER_CONFIRMATION_RESULTS.md` for the paired results, audit, costs,
checksums, and publication wording.

## PubMed feasibility update

A later deadline-scoped transfer reused the frozen method on PubMed with one
outer search seed and three final retraining seeds. Random search again had
higher Pareto hypervolume under both constraints. Conditional on that one outer
seed, evolution's final compromises were more accurate than matched random on
all three retraining seeds: +0.0073 mean accuracy under high retention and
+0.0163 under wide retention, with lower normalized message cost. The full-graph
GCN remained more accurate, smaller, and faster. This is supportive feasibility
evidence, not a repeated confirmation or search-seed uncertainty estimate; see
`docs/PUBMED_FEASIBILITY_RESULTS.md`.
