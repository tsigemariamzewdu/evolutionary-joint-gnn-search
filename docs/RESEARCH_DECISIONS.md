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
| D-010 | Approved | Phase 2 compares unsparsified Cora with random, cosine-feature, and Jaccard-neighborhood edge retention at 100%, 90%, 75%, 50%, 25%, and 10%. Random uses graph seeds 101–505 and all methods use model seeds 11–55. | Establishes a moderate, label-free reference sparsification study with paired model seeds and separable graph/model variation. | Explicit user approval in repository conversation, 2026-12-05 |
| D-011 | Approved | Phase 3 uses heterogeneous GCN/GraphSAGE/GAT layer sequences of depth 2–4, shared hidden widths 16/32/64, dropout 0/0.3/0.5, and optional residuals between equal-width hidden layers. | Freezes a moderate 2,025-specification architecture grammar before architecture search. | User instruction to begin the previously proposed moderate Phase 3 implementation, 2026-12-06 |
| D-012 | Approved | Phase 4 compares evolutionary and uniform random architecture search under three search seeds and exactly 40 unique candidate evaluations per method/seed, using 60-epoch validation-loss fitness and locked post-search retraining. | Establishes a matched architecture-only search comparison before graph or joint search. | User instruction to begin the previously described Phase 4 protocol, 2026-12-06 |
| D-013 | Approved | Phase 5 compares direct undirected-edge masks and compact label-free score/retention chromosomes, each under matched evolutionary and random search with three seeds and 40 candidates. | Establishes graph-only representation evidence before joint search without tuning a resource penalty to favor a method. | User approved the proposed moderate Phase 5 protocol and instructed implementation, 2026-12-06 |
| D-014 | Approved | Phase 6 combines the direct edge mask with the D-011 architecture grammar and compares joint evolution, joint random, graph-only, architecture-only, sequential, and locked final outcomes under 40-evaluation budgets. | Tests RQ1 with required controls while preserving the Phase 4/5 fidelity and information boundary. | User instructed progression to Phase 6 after accepting the recommendation to use the direct representation, 2026-12-06 |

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

### D-010 — Moderate Phase 2 reference sparsification protocol

- Status: Approved
- Date: 2026-12-05
- Owner/approver: research-group user in repository conversation
- Phase/RQ affected: Phase 2; reference evidence supporting later RQ1 comparisons
- Decision: represent each non-self-loop input edge once as the canonical pair
  `(min(u,v), max(u,v))`; retain or remove the whole pair and decode retained
  pairs into exactly two directed entries. Use deterministic half-up rounding for
  retained counts. Do not repair connectivity or isolated nodes; measure them.
  Compare the shared 100% graph with random, endpoint cosine-feature similarity,
  and endpoint open-neighborhood Jaccard similarity at 90%, 75%, 50%, 25%, and
  10%. Use graph seeds `[101, 202, 303, 404, 505]` for random retention and model
  seeds `[11, 22, 33, 44, 55]` in a full factorial design. Resolve score ties by
  canonical endpoint order. Allow all-node row-normalized features and observed
  topology transductively for unsupervised scoring; prohibit every label and mask.
  Freeze the complete grid before one locked test evaluation per trained model.
- Alternatives considered: a minimal random/cosine study with three seeds; fewer
  retention levels; connectivity repair; paired rather than factorial graph/model
  seeds; and deferring Jaccard similarity.
- Evidence or rationale: the approved moderate design remains inexpensive on Cora,
  supplies structural and feature-based references, exposes aggressive retention
  behavior, and separates graph-sampling from model-initialization variation.
- Consequences and follow-up: report accuracy, macro-F1, loss, retained edges,
  isolated nodes, components, largest-component size, preprocessing/training time,
  inference latency, memory, mean, sample SD, 95% t intervals, and paired deltas
  from the unsparsified baseline. For random retention, inference across model
  seeds uses graph-seed-marginalized values; graph-seed variation is also reported
  separately. Do not use test outcomes to revise the grid or later search choices.
- Supersedes / superseded by: resolves the Phase 2 edge/scoring/statistical subset
  of the open graph/search decisions; does not approve the Phase 5 compact encoding.

### D-011 — Moderate Phase 3 architecture grammar

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation
- Phase/RQ affected: Phase 3 and the Phase 4 architecture search space
- Decision: an architecture has 2–4 message-passing layers, one operator per layer
  from GCN, mean-aggregation GraphSAGE, and GAT, a shared hidden width from
  `{16, 32, 64}`, dropout from `{0.0, 0.3, 0.5}`, and an optional residual flag.
  Residuals are legal only for depth 3–4 and connect equal-width hidden-layer
  states; they never project raw inputs or class logits. Hidden GAT layers use four
  concatenated heads with per-head width `hidden_width / 4`; a GAT output layer
  uses one non-concatenated head. Hidden layers use ReLU then dropout; the output
  layer returns logits without activation or dropout. GCN normalization/self-loops
  and GAT self-loops are enabled; configurable GCN normalization is not cached so
  a model cannot silently reuse normalization for a different graph. Architecture
  encodings have fixed length with explicit unused-layer sentinels. The deployment
  proxy reports trainable parameters and directed edge messages, counting one
  message per edge for GCN/GraphSAGE and one per attention head for GAT.
- Alternatives considered: homogeneous-only operators; depth 2–3; learned residual
  projections at input/output boundaries; per-layer widths; one-head hidden GAT;
  and normalization layers.
- Evidence or rationale: this grammar is expressive enough for heterogeneous search
  while keeping dimensions and residual semantics unambiguous. All hidden widths
  divide evenly across four GAT heads.
- Consequences and follow-up: the exact cardinality is
  `3^2×3×3 + 3^3×3×3×2 + 3^4×3×3×2 = 2,025`. Phase 3 must validate every legal
  specification with a Cora CPU forward/backward pass before Phase 4. Phase 4 may
  search only this frozen grammar unless a new approved decision supersedes D-011.
- Supersedes / superseded by: resolves D-105 for Phases 3–4; not superseded.

### D-012 — Matched Phase 4 evolutionary and random architecture search

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation
- Phase/RQ affected: Phase 4 and the architecture-only ablation required by RQ1
- Decision: compare evolution and uniform random search over the exact 2,025-spec
  D-011 space using outer seeds `[401, 402, 403]`. Each method/seed evaluates
  exactly 40 unique architectures. Evolution uses population 10, two elites,
  tournament size 3, uniform crossover probability 0.8, per-gene mutation
  probability 0.2 with at least one mutation, deterministic repair, duplicate
  rejection, and evaluation caching. Random search samples 40 unique architectures
  uniformly without replacement. Candidate weights train for at most 60 epochs
  with patience 15, Phase 1 Adam hyperparameters, and validation loss as the sole
  fitness. Candidate initialization is a deterministic function of outer seed and
  architecture encoding. Test labels/metrics are unavailable to both searches.
  After all searches freeze their winners, each of the six selected architectures
  is retrained independently with seeds `[501, 502, 503]` under the full Phase 1
  200-epoch/patience-50 protocol and receives one locked test evaluation per
  retrain. Primary final uncertainty averages the three retrains within each outer
  search seed and treats the three outer seeds as the statistical units.
- Alternatives considered: 20-candidate minimal search; 100+ candidates; one
  search seed; accuracy or parameter-penalized fitness; test evaluation of every
  candidate; shared weights; and one final retrain per winner.
- Evidence or rationale: the design fits the deadline while giving evolution and
  random search identical spaces, information, candidate fidelity, and evaluation
  budgets. Nested retraining separates candidate-search noise from final training
  noise without allowing test feedback into search.
- Consequences and follow-up: record every proposed/evaluated encoding, population
  diversity, elites, duplicates, repairs, cached events, epochs, time, best-so-far
  trace, selected architectures, parameter/message costs, and failures. Search
  cost, final retraining cost, and inference cost remain separate. Phase 4 makes
  no graph-optimization or joint-search claim.
- Supersedes / superseded by: resolves D-104 for Phase 4 as validation-loss-only
  fitness, D-109 for the Phase 4 budget unit, and D-110 for Phase 4 final retraining;
  later resource-aware phases may supersede these within their own scope.

### D-013 — Matched graph-only representation search

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation
- Phase/RQ affected: Phase 5; graph-only ablation supporting later RQ1.
- Decision: keep the D-009 two-layer GCN fixed and compare direct masks over
  canonical observed undirected edges with a compact chromosome containing
  nonnegative simplex weights for cosine feature similarity, Jaccard neighborhood
  similarity, and endpoint-degree structural importance plus retention in
  [0.1, 0.9]. Score components are min-max normalized; constant components become
  zero; top-score ties use canonical edge order. Both representations compare
  evolution and matched random sampling using outer seeds `[601, 602, 603]` and
  exactly 40 unique candidates per method/representation/seed. Evolution uses
  population 10, two elites, tournament size 3, crossover 0.8, compact per-gene
  mutation 0.2, and direct per-edge mutation 0.01. Candidates use 60 epochs and
  patience 15 with validation loss as sole fitness. Each of 12 frozen winners is
  retrained with seeds `[701, 702, 703]` for at most 200 epochs/patience 50 before
  one locked test evaluation. Isolated nodes and connectivity are measured rather
  than repaired. All-node features and full observed topology are allowed
  transductively for label-free scoring; no labels construct graph candidates.
- Alternatives considered: connectivity repair; validation-loss-plus-sparsity
  scalarization; a single representation; one search seed; and unequal budgets by
  chromosome dimension.
- Evidence or rationale: comparisons within each representation isolate GA versus
  random search under identical candidate counts and initialization distributions.
  Direct and compact results are not treated as perfectly capacity-matched because
  their dimensionality and expressivity differ. Sparsity remains an outcome in
  Phase 5; resource penalties are reserved for Phase 7 to avoid post-hoc tuning.
- Consequences and follow-up: record predictive, sparsity, structural,
  preprocessing, search-cost, duplicate, repair, and failure outcomes. Cora alone
  supports correctness and feasibility, not novelty or scalability claims.
- Supersedes / superseded by: resolves D-102 and D-103 for Phase 5 only; Phase 6
  must separately approve the graph representation used in the joint chromosome.

### D-014 — Joint graph–architecture search and ablations

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: Phase 6 and RQ1.
- Decision: represent a candidate as a direct Boolean mask over the 5,278
  canonical observed Cora edges plus one legal D-011 architecture. Compare five
  conditions under outer seeds `[801, 802, 803]` and exactly 40 candidate fits per
  condition/seed: joint evolution, joint uniform random search, graph-only
  evolution with the Phase 1 GCN fixed, architecture-only evolution with the full
  graph fixed, and sequential evolution. Sequential search allocates 20 fits to
  graph search with the Phase 1 GCN, freezes its winner, then allocates 20 fits to
  architecture search. Evolution uses population 10, two elites, tournament size
  3, crossover probability 0.8, architecture mutation probability 0.2, and direct
  per-edge mutation probability 0.01. Joint children vary both components;
  controls vary only their authorized component. Candidate weights train for at
  most 60 epochs/patience 15, with validation loss as sole fitness. After all 15
  winners freeze, each retrains with seeds `[901, 902, 903]` for at most 200
  epochs/patience 50 and receives one locked test evaluation.
- Alternatives considered: compact graph genes; a resource/sparsity penalty;
  unequal budgets for sequential search; reuse of Phase 4/5 results despite
  different seeds; and a joint-only comparison against random.
- Evidence or rationale: direct masks produced stronger predictive outcomes than
  compact masks in Phase 5, although the within-representation GA advantage was
  inconclusive. New matched controls avoid attributing differences caused by
  seeds or budgets to joint search. Validation-loss-only fitness preserves
  continuity; Phase 7 owns resource-aware objectives.
- Consequences and follow-up: the direct joint chromosome is high-dimensional and
  Cora-specific. Report accuracy/F1 jointly with retained edges, parameters,
  messages, search cost, and uncertainty. Phase 6 cannot establish P4, robustness,
  or scalability.
- Supersedes / superseded by: resolves D-101 for Phase 6 and selects D-102's direct
  representation for the joint chromosome; Phase 7 may change the fitness only
  within a separately approved resource-aware protocol.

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
