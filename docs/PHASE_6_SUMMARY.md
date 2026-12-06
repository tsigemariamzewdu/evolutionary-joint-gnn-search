# Phase 6 Implementation Summary — Joint Graph–Architecture Search

## Current status

Phase 6 is complete. The implementation, unit tests, five-condition smoke run,
600-candidate matched experiment, frozen selection, and 45 locked final
evaluations completed on 2026-12-06.

## Joint chromosome

A candidate contains two distinct components:

- a Boolean mask over the 5,278 canonical observed undirected Cora edges; and
- one legal architecture from the frozen 2,025-specification D-011 grammar.

Decoding the graph always restores both directed entries for each retained pair.
Architecture decoding preserves depth, operator, width, dropout, padding, and
residual invariants. Joint crossover and mutation vary both components; ablation
operators freeze the component they are not authorized to optimize.

## Matched conditions

| Condition | Graph decision | Architecture decision | Candidate budget |
|---|---|---|---:|
| Joint evolution | Evolved | Evolved | 40 |
| Joint random | Randomly sampled | Randomly sampled | 40 |
| Graph-only evolution | Evolved | Fixed Phase 1 GCN | 40 |
| Architecture-only evolution | Fixed full graph | Evolved | 40 |
| Sequential evolution | Evolved and frozen in first stage | Evolved on frozen graph | 20 + 20 |

Each condition uses outer seeds 801, 802, and 803. Evolution uses population 10,
two elites, tournament size 3, crossover probability 0.8, architecture mutation
probability 0.2, and direct per-edge mutation probability 0.01. Every candidate
trains for at most 60 epochs with patience 15. Validation cross-entropy is the sole
fitness; resource-aware fitness remains Phase 7 work.

After all 15 winners freeze, each is retrained from scratch with seeds 901, 902,
and 903 under the 200-epoch/patience-50 protocol and receives one locked test
evaluation. The primary uncertainty unit is the outer search seed after averaging
the three final retrains.

## Fairness and interpretation

All conditions receive 40 candidate fits, identical training fidelity, validation
information, initialization derivation, and final-retraining counts. Sequential
search deliberately splits its total budget; it does not receive 40 graph plus 40
architecture evaluations. New Phase 6 controls are run rather than reusing Phase 4
or 5 results with different seeds.

Equal candidate count does not equal identical computation because architectures
and retained-edge counts change per-epoch cost. Candidate epochs, wall time,
parameters, directed message proxy, retention, structural outcomes, and failures
are therefore recorded separately.

## Verification evidence

The full repository suite currently has 55 passing tests. Phase 6 tests cover
joint variation validity, fixed-component controls, deterministic seeded behavior,
unique exact budgets, elitism, random search, and sequential staging/freezing.

The smoke artifact is
`results/joint_search/cora_joint_graph_architecture_search_smoke_20261206T095433Z`.
It completed 40/40 candidates with zero failures and zero test evaluations. The
artifact audit confirmed symmetry, unique candidates, fixed ablation components,
and exact sequential staging. Smoke outcomes are not scientific results.

## Candidate-stage results

| Condition | Best validation loss | Retained-edge ratio | Selected parameters |
|---|---:|---:|---:|
| Joint evolution | 0.8004 ± 0.0491 | 0.6405 ± 0.0988 | 79,324 ± 26,933 |
| Joint random | 0.8220 ± 0.0522 | 0.6764 ± 0.0217 | 97,356 ± 2,778 |
| Graph-only evolution | 1.3149 ± 0.0194 | 0.6914 ± 0.0758 | 23,063 ± 0 |
| Architecture-only evolution | 0.6133 ± 0.0180 | 1.0000 ± 0 | 128,668 ± 55,019 |
| Sequential evolution | 0.8047 ± 0.0580 | 0.6953 ± 0.0786 | 104,097 ± 84,687 |

Joint evolution found slightly lower observed mean validation loss than joint
random, but the paired difference was −0.0216 with 95% t interval [−0.2172,
0.1740]. Architecture-only had substantially lower candidate validation loss than
joint evolution. Graph-only losses are not directly comparable as architecture
capacity is deliberately fixed, but all conditions use the same validation-loss
definition and training fidelity.

## Locked final results

| Condition | Test accuracy | Test macro-F1 | Retained-edge ratio |
|---|---:|---:|---:|
| Joint evolution | 0.7407 ± 0.0205 | 0.7273 ± 0.0236 | 0.6405 ± 0.0988 |
| Joint random | 0.7486 ± 0.0402 | 0.7403 ± 0.0319 | 0.6764 ± 0.0217 |
| Graph-only evolution | 0.7786 ± 0.0124 | 0.7683 ± 0.0129 | 0.6914 ± 0.0758 |
| Architecture-only evolution | 0.7984 ± 0.0067 | 0.7902 ± 0.0075 | 1.0000 ± 0 |
| Sequential evolution | 0.7513 ± 0.0360 | 0.7433 ± 0.0310 | 0.6953 ± 0.0786 |

Joint evolution selected the sparsest graphs on average, retaining 64.1% of
observed edges, but it did not improve predictive performance:

- versus joint random: accuracy −0.0079, 95% interval [−0.1364, 0.1206];
- versus graph-only: accuracy −0.0379, interval [−0.1195, 0.0438];
- versus architecture-only: accuracy −0.0578, interval [−0.1015, −0.0140];
- versus sequential: accuracy −0.0107, interval [−0.1511, 0.1297].

Architecture-only was reliably more accurate than joint evolution within this
protocol. The other intervals are wide and include zero. Sequential was
descriptively dominated by graph-only at the condition means: it retained slightly
more edges and achieved lower accuracy.

The correct RQ1 conclusion is that D-014 joint evolution did not improve the
accuracy–sparsity trade-off under this budget. It produced greater sparsity, but
the predictive cost was material. This is a valid negative result and should not
be hidden or retuned after observing test outcomes.

## Cost and audit

- Candidate evaluations: 600/600, all unique within each run.
- Candidate failures and search-time test evaluations: 0.
- Final retrains and locked test evaluations: 45/45.
- Candidate epochs: 29,823; final epochs: 5,078.
- Candidate-training time: 1,008.64 seconds.
- Final-training time: 200.38 seconds.
- End-to-end time: 1,277.90 seconds (21.30 minutes).
- Peak RSS: 564,624 KiB (approximately 551 MiB).
- Artifact size: approximately 127 MiB.
- Pre-test SHA-256:
  `a26771ad12de349479c14c7d0cc73f447169677cb0f28377ea3f06c737929777`.

Reportable artifact:
`results/joint_search/cora_joint_graph_architecture_search_20261206T095245Z`.

## Acceptance and limitations

Phase 6 satisfies joint encode/decode, variation, repair, frozen-control,
matched-candidate-budget, repeated-seed, trace, locked-evaluation, predictive,
sparsity, structural, deployment-proxy, and cost-reporting requirements.

Important limitations are three outer seeds, only 40 evaluations in a huge joint
space, low-fidelity candidate selection, validation-loss-only fitness, unequal
per-candidate compute despite equal candidate counts, one small transductive graph,
and a high-dimensional direct mask. Phase 6 does not establish resource-aware P4,
robustness, differentiable comparison, or scalability.
