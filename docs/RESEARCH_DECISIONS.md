# Research Decision Log

## How to use this log

Record choices that affect the scientific question, information boundary, search space, fairness, compute, metrics, or claims. Do not silently convert a proposal into an implementation default.

Statuses:

- **Proposed:** under discussion; not authorized as a final protocol.
- **Approved:** explicitly accepted by the research group.
- **Rejected:** must not be used unless reopened with new justification.
- **Superseded:** replaced; preserve the record and link the replacement.

For a change, add a dated note instead of erasing history. Approval should identify who/what approved it and when. “User brief” below means the initialization requirements supplied on 2026-12-05.

## Approved scope and integrity decisions

| ID | Status | Decision | Rationale / consequence | Source |
|---|---|---|---|---|
| D-001 | Approved | Treat input-graph structure and neural architecture as separate optimization targets and study their joint optimization. | Prevents conflating an edge mask with neural connectivity. | User brief; literature review §1.6 and §1.8 |
| D-002 | Approved | Graph and architecture decisions use derivative-free search; candidate GNN weights may use backpropagation. | “Derivative-free” describes the outer decisions, not weight training. | User brief; literature review §1.8 |
| D-003 | Approved | Begin empirical development with Cora and complete phases in order. | Reduces initial cost and keeps foundational validation ahead of joint search. | User brief |
| D-004 | Approved | Keep training, validation/search selection, and test evaluation roles separate; test data cannot drive search. | Required to prevent optimistic bias and leakage. | User brief |
| D-005 | Approved | Preserve symmetry for undirected graphs and explicitly define edge/self-loop counting. | Essential for correct masks, sparsity, and fair cost reporting. | User brief |
| D-006 | Approved | Include random search and graph-only, architecture-only, sequential, and joint ablations under defensible budgets. | Required to attribute benefit to evolutionary and joint search. | User brief |
| D-007 | Approved | Initially evaluate over-smoothing/representation diversity and robustness as outcomes; add them to the objective only through a justified ablation. | Avoids expanding the objective before establishing the baseline question. | User brief; literature review §1.8 |
| D-008 | Approved | Do not start Phase 1 until the group reviews and authorizes the initialization output. | Explicit phase gate. | User brief |
| D-009 | Approved | Use PyG Planetoid Cora with its public split, row-normalized features, a two-layer 16-hidden-unit GCN, ReLU, 0.5 dropout, Adam (learning rate 0.01, weight decay 0.0005), validation-loss checkpointing, at most 200 epochs with patience 50, five seeds, CPU-first execution, and locked final test evaluation. | Establishes the Phase 1 protocol. GCN normalization/self-loops are model operations; input-edge statistics remain separate. | Group approval in repository conversation, 2026-12-05 |

## Proposed algorithmic and experimental decisions

| ID | Status | Proposal | Decision needed before | Main alternatives / issue |
|---|---|---|---|---|
| D-101 | Proposed | Represent a joint candidate as \(C=(M,O)\). | Phase 6 | Confirm whether graph and architecture genes are varied together or by scheduled operators. |
| D-102 | Proposed | Use direct binary genes over unique undirected observed edges as the reference graph encoding. | Phase 5 | Define repair, connectivity/isolation policy, mutation rate scaling, and maximum feasible graph size. |
| D-103 | Proposed | Use a compact edge score combining feature similarity, neighborhood similarity, and structural importance; evolve simplex weights and retention. | Phase 5 | Define each score, preprocessing, normalization, ties, transductive boundary, and whether the constrained mask family is acceptable. |
| D-104 | Proposed | Minimize validation loss plus retained-edge and normalized deployment-cost penalties. | Phase 4 for loss; Phase 7 for full objective | Choose loss versus selection metric, cost measure, normalization, coefficients, constraints, or Pareto treatment. |
| D-105 | Proposed | Search GCN/GAT/GraphSAGE, 2–4 layers, hidden widths 16–64, heterogeneous layers, and residuals. | Phase 3 | Formalize allowable aggregators, heads, activations, dropout, normalization, residual projection, and output layer. |
| D-106 | Proposed | Make GASSIP the primary differentiable joint comparator and investigate EGNAS as an evolutionary architecture comparator. | Phase 8 | Verify authoritative code, license, environment, protocol match, and achievable budget before claiming reproduction. |
| D-107 | Proposed | Use accuracy, a justified F1 metric, retained-edge ratio, representation distance/Dirichlet energy, wall/GPU time, peak memory, and inference cost. | Phases 1, 2, 7, and 9 respectively | Predeclare formulas, averaging, measurement tools, and primary/secondary outcomes. |
| D-108 | Proposed | Use CPU-compatible code with optional CUDA. | Phase 1 | CPU supports correctness; approved GPU resources may be necessary for later matched searches. |
| D-109 | Proposed | Use fixed-budget evolutionary and random search comparisons. | Phase 4 | Select the primary unit: candidate evaluations, trained epochs, wall time, GPU-hours, or a combination with a hard cap. |
| D-110 | Proposed | Retrain selected candidates from scratch before locked test evaluation. | Phase 4 | Decide training schedule, seeds, number of selected candidates, and whether selection/final-run randomness is nested. |
| D-111 | Proposed | Evaluate controlled edge perturbation and missing-feature robustness after selection. | Phase 9 | Define mechanisms, severity grid, whether corruptions affect training/evaluation, and robust-search ablation. |
| D-112 | Proposed | Use repeated paired seeds with confidence intervals and effect sizes. | Phase 1 (baseline reporting) and Phase 9 (comparisons) | Select run count via feasibility/power reasoning, interval method, paired test, multiplicity policy, and practical-effect threshold. |

## Rejected claims and practices

| ID | Status | Rejected item | Reason |
|---|---|---|---|
| D-201 | Rejected | Claim that joint input-graph and architecture optimization has never been attempted, or that this approach is first without new evidence. | GASSIP is direct prior art; the established gap is comparative. |
| D-202 | Rejected | Mark P1–P5 as demonstrated or claim “superior coverage” before implementation and evidence. | These are planned capabilities; promotional formatting cannot override evidence. |
| D-203 | Rejected | Use validation/test labels in graph scoring, training on non-training labels, or test results in candidate/hyperparameter selection. | This is data leakage and invalidates generalization estimates. |
| D-204 | Rejected | Claim GASSIP or another baseline is reproduced merely because code runs. | Reproduction requires verified implementation, protocol, configuration, and evaluation. |
| D-205 | Rejected | Treat cross-paper runtimes as a normalized ranking or conflate multi-GPU speedup/deployment efficiency with optimizer search efficiency. | Hardware, spaces, fidelities, datasets, and reported quantities differ. |
| D-206 | Rejected | Infer over-smoothing solely from predictive accuracy. | Representation collapse requires a direct representation measure. |
| D-207 | Rejected | Use Cora/CiteSeer/PubMed results as proof of large-scale scalability. | They do not represent large graph regimes. |
| D-208 | Rejected | Launch full searches without a written compute estimate and explicit budget. | Candidate training can become prohibitively expensive and unfair. |

## Open decisions requiring group resolution

Before Phase 1:

- Cora dataset source/version and split policy (canonical public split versus predeclared generated splits).
- Minimum Python/PyTorch/PyG versions and dependency-lock strategy.
- Baseline training protocol: epochs, early stopping, optimizer, metric definitions, and number of seeds.
- Whether all-node features/topology are allowed under the transductive protocol and how this will be described.
- Available CPU/GPU hardware and a rough total project compute envelope.

Before graph/search phases:

- Unique-edge and self-loop convention; connectivity and isolated-node constraints.
- Exact graph-score components and leakage-safe computation.
- Architecture grammar and search-space cardinality.
- Primary compute budget and matching rule.
- Candidate-evaluation fidelity, duplicate handling, caching, and any weight inheritance.
- Fitness coefficients or alternative constrained/Pareto formulation.
- Final retraining/test protocol, representation-diversity measure, robustness suite, and statistical analysis plan.
- Baseline reproduction threshold and fallback when GASSIP cannot be executed fairly.

## Decision entry template

```markdown
### D-XXX — Short title

- Status: Proposed | Approved | Rejected | Superseded
- Date:
- Owner/approver:
- Phase/RQ affected:
- Decision:
- Alternatives considered:
- Evidence or rationale:
- Consequences and follow-up:
- Supersedes / superseded by:
```
