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
| D-015 | Approved | Phase 7 develops topology-aware NSGA-II-style joint search over validation loss, retained edges, and normalized message cost, with matched random search, retention-constraint ablation, and fidelity-rank analysis. | Tests a method revision transparently without erasing Phase 6 or tuning from locked Cora test results. | User approved the preregistered resource-aware redesign, 2026-12-06 |
| D-016 | Approved | Freeze the Phase 7 method and confirm it without algorithmic changes on CiteSeer using ten independent outer search seeds. | Separates Cora method development from a higher-powered, previously unevaluated-dataset confirmation and prevents result-driven tuning. | User explicitly requested unchanged CiteSeer confirmation with preferably ten seeds, 2026-12-06 |
| D-017 | Approved | After confirmation, run the unchanged Phase 1 full-graph GCN on CiteSeer with ten new seeds as a contextual reference. | Determines whether the positive evolution-versus-random result is competitive with a standard model; it is post-confirmation context and cannot alter D-016. | User instructed immediate progression under the submission deadline, 2026-12-07 |
| D-018 | Approved | Add PubMed as a third-dataset feasibility study: ten-seed fixed GCN plus one outer seed of the frozen Phase 7 protocol. | Supplies deadline-scoped third-dataset evidence while making the lack of repeated search seeds explicit. | User explicitly approved the faster PubMed feasibility route, 2026-12-07 |
| D-019 | Approved | Use full-graph GCN and matched random search as the direct deadline comparators; classify GASSIP and EGNAS as published, unmatched context after a provenance/compatibility audit. | GASSIP has no located authoritative public code; EGNAS has incompatible dependencies, a search-time test-access conflict, and no input-graph optimization. | User approved the faster third-dataset and external-comparator route, 2026-12-07 |
| D-020 | Approved | Freeze the comparative study in `docs/COMPARATIVE_EVALUATION_PROTOCOL.md`: Cora/CiteSeer/PubMed/Flickr; full GCN/GAT/GraphSAGE, random pruning, canonical DropEdge, UGS, and repaired joint search; 70%/90% edge budgets; normalized Dirichlet energy and message-passing MACs; 15 paired seeds; Wilcoxon tests with Holm correction; and a four-row ablation. | Establishes stronger baselines and statistical evidence while preventing result-driven tuning. A 50% repaired condition is rejected because CiteSeer's spanning forest alone requires 63.47% retention. | Group approval, 2026-12-09 |
| D-021 | Approved | If a UGS mask-learning round becomes non-finite after at least one valid validation checkpoint, stop that round and restore its best finite checkpoint; keep failing when no finite checkpoint exists, and record the stop epoch/stage. | CiteSeer UGS seed 3103 failed before test access because the raw-mask objective became non-finite. This narrow numerical guard preserves all frozen hyperparameters, pruning rules, budgets, and validation selection while preventing a late invalid update from discarding an already valid round. | User approved the proposed numerical-safety recovery after the recorded failure, 2026-12-10 |
| D-022 | Approved | Add a separately labelled revision-guide study using a cosine-only maximum spanning forest, NSGA-II selection over validation error and the guide-defined MAC objective, and a Flickr ACO hybrid ablation at the feasible 80% sparsity boundary. | Implements both mandatory mathematical upgrades and the optional “ACO or BGWO” pathway without relabelling the completed D-020 experiment. The original six-baseline records remain unchanged; only affected search conditions are rerun. | User instructed the group to address all comments, 2026-12-18 |

Implementation clarification for D-020 (2026-12-09, before any locked
comparative test run): the fixed 64-channel two-layer GCN defines a hard
message-passing-MAC ceiling at each graph budget. Every searchable architecture
is filtered/repaired to stay at or below that ceiling. Full-graph GCN/GAT/SAGE
remain required contextual references and are not called sparse-budget-matched.
This clarification implements the frozen budget-matching rule and was not
chosen from predictive results; all checks to this point were no-test smokes.

Implementation clarification for D-021 (2026-12-10): the guard applies only
after a finite validation-selected checkpoint exists. Non-finite objectives,
gradients, or validation losses before the first checkpoint remain fatal. A
guarded round records `numerical_stop_epoch` and `numerical_stop_stage`, restores
the same best finite validation checkpoint already used by the frozen procedure,
and then performs the unchanged magnitude-pruning and rewinding steps. No failed
CiteSeer UGS seed reached the locked test evaluation before this decision.

Outcome note for D-020 (2026-12-11): all four 210-task dataset grids completed,
giving 36/36 baseline cells, 20/20 ablation cells, and 840/840 locked seed-level
outcomes. At both 70% and 90% retention, repaired joint search significantly
outperformed all six requested baselines on Flickr after within-budget Holm
correction; its strongest-baseline paired median gains were 1.941 and 2.420
accuracy percentage points versus full GraphSAGE (`p_adj=0.000366` for both).
The result did not transfer to Cora, CiteSeer, or PubMed. Connectivity repair
significantly improved accuracy over unrepaired joint search only on Cora. The
approved claim is therefore a statistically significant Flickr result under the
frozen protocol, not universal SOTA superiority. Full evidence and hashes are in
`docs/COMPARATIVE_EVALUATION_RESULTS.md`.

Implementation clarification for D-022 (2026-12-18, before any new locked
test run): the guide's single-tree formula assumes a connected input graph. The
implementation therefore uses its graph-theoretically exact generalization: a
cosine-similarity maximum spanning forest containing `n-c` observed edges for
an input with `c` connected components. It preserves each original component
and creates no additional isolated nodes, but it does not claim to connect
vertices that are isolated in the input. In particular, CiteSeer contains 48
pre-existing isolated vertices, and inventing feature-similarity edges for them
would violate the guide's `E' subset E` boundary.

The D-022 search uses two minimization objectives: `1 - validation_accuracy`
and the guide-defined `L * (n * d_h^2 + |E'| * d_h)` MAC count. NSGA-II rank
and crowding determine survival and tournaments. A frozen equal-weight
compromise score normalizes validation error by 1 and MACs by the fixed
two-layer, 64-channel GCN ceiling. The previous, more operator-specific MAC
accounting remains reported as a secondary audit metric. Candidate count,
training fidelity, final retraining, seeds, and locked-test boundary remain
matched to D-020.

The four component conditions are rerun at 70% retention, and the repaired
joint condition is also rerun at 90% retention: 300 seed-level tasks. The
optional ACO study adds repaired GA and GA+ACO at 20% retention on Flickr using
the same 15 paired seeds and 40-candidate budget: 30 tasks. ACO evaporates and
deposits pheromone only from validation-selected Pareto information and biases
non-backbone edge proposals with cosine homophily; test outcomes never update
pheromones. The paired accuracy contrast uses the same Wilcoxon/Pratt procedure
with Holm correction if more than one hybrid contrast is reported.

The protected-forest feasibility limit is reported rather than bypassed. The
maximum possible sparsities are 50.17% on Cora, 36.53% on CiteSeer, 55.52% on
PubMed, and 80.16% on Flickr. Thus Flickr at 80% sparsity is the only requested
80--90% point feasible on the approved datasets, and 90% is infeasible on all
four. This mathematical infeasibility is not treated as a failed run. The 330
new tasks are estimated at 35--40 aggregate machine-hours from the recorded
D-020 timings, or approximately 12--18 elapsed hours when divided between the
existing x86 PC and three concurrent workers on the M4 Pro. Full runs may begin
only after unit tests and no-test smokes pass.

Outcome note for D-022 (2026-12-20): all 22 revised cells completed with 330
locked outcomes and were analyzed against the 540 unchanged D-020 baseline
outcomes. The strict 870-outcome analysis produced an overall corrected
Win/Tie/Loss count of 2/19/27. The two significant wins were against UGS at 70%
retention on CiteSeer (median `+2.900` pp, `p_adj=0.001526`) and Flickr (median
`+1.967` pp, `p_adj=0.004338`). No significant win occurred against full GCN,
GAT, GraphSAGE, random pruning, or DropEdge. Repair prevented every additional
isolated vertex but did not significantly improve accuracy over unrepaired
joint search. At 80% Flickr sparsity, GA+ACO was numerically higher than GA but
nonsignificant (`p=0.276855`). The final claim is therefore a connectivity and
resource-aware formulation with dataset-specific UGS gains, not universal SOTA
or a significant ACO advantage. Full evidence and hashes are in
`docs/PHASE_2_REVISION_RESULTS.md`.

## Proposed algorithmic and experimental decisions

| ID | Status | Proposal | Decision needed before | Main alternatives / issue |
|---|---|---|---|---|
| D-101 | Proposed | Represent a joint candidate as \(C=(M,O)\). | Phase 6 | Confirm whether graph and architecture genes are varied together or by scheduled operators. |
| D-102 | Proposed | Use direct binary genes over unique undirected observed edges as the reference graph encoding. | Phase 5 | Define repair, connectivity/isolation policy, mutation rate scaling, and maximum feasible graph size. |
| D-103 | Proposed | Use a compact edge score combining feature similarity, neighborhood similarity, and structural importance; evolve simplex weights and retention. | Phase 5 | Define each score, preprocessing, normalization, ties, transductive boundary, and whether the constrained mask family is acceptable. |
| D-104 | Proposed | Minimize validation loss plus retained-edge and normalized deployment-cost penalties. | Phase 4 for loss; Phase 7 for full objective | Choose loss versus selection metric, cost measure, normalization, coefficients, constraints, or Pareto treatment. |
| D-105 | Proposed | Search GCN/GAT/GraphSAGE, 2–4 layers, hidden widths 16–64, heterogeneous layers, and residuals. | Phase 3 | Formalize allowable aggregators, heads, activations, dropout, normalization, residual projection, and output layer. |
| D-106 | Superseded | Make GASSIP the primary differentiable joint comparator and investigate EGNAS as an evolutionary architecture comparator. | Phase 8 | D-019 resolves the deadline comparator set after the required audit; a future study may reopen an isolated reproduction. |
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

### D-015 — Topology-aware Pareto joint search

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: Phase 7, P4, and later confirmatory RQ1 evaluation.
- Decision: develop on Cora training/validation data using NSGA-II-style selection
  over three minimization objectives: validation cross-entropy, retained unique
  edge ratio, and directed-message cost normalized by the full-graph Phase 1 GCN.
  Direct masks are repaired to give every originally non-isolated node minimum
  degree one. Uniform graph crossover is followed by retention-preserving swaps
  that preferentially remove low-priority and restore high-priority edges from an
  equal-weight, label-free mixture of normalized cosine, Jaccard, and endpoint-
  degree scores. Architecture variation remains D-011. Compare Pareto evolution
  and matched Pareto random sampling under high `[0.70, 0.95]` and wide
  `[0.50, 0.95]` retention constraints, seeds `[1001, 1002, 1003]`, and 60 unique
  candidates per method/constraint/seed. Candidates use 80 epochs/patience 20.
  Pareto hypervolume uses the fixed reference `(2.5, 1.0, 10.0)`. One compromise
  per run is frozen by the equal-weight mean of each objective divided by its
  fixed reference coordinate, retrained with
  seeds `[1101, 1102, 1103]`, and receives one locked test evaluation. Separately,
  12 predeclared random high-retention candidates use identical initial weights at
  30 and 120 epochs to measure Spearman validation-loss rank agreement and top-
  quartile overlap; this diagnostic does not change the current frozen run.
- Alternatives considered: retrying Phase 6 seeds; test-guided retention choice;
  scalar penalties; compact genes; no topology repair; accuracy-only fitness; and
  omitting the random or constraint controls.
- Evidence or rationale: Phase 6 demonstrated that validation-loss-only direct
  joint search selected sparse but weak final models. Phase 2 validation/reference
  evidence and graph-validity principles motivate studying high retention and
  minimum-degree preservation, but two retention ranges prevent silently choosing
  one favorable constraint. Resource objectives enter selection, establishing P4
  if executed. Cora is now development evidence; later unchanged confirmation on
  untouched datasets is required for a publishable superiority claim.
- Consequences and follow-up: report all Pareto fronts, hypervolumes, compromise
  outcomes, resource metrics, repair events, rank stability, costs, and negative
  results. Do not overwrite or reinterpret Phase 6. No Cora outcome may tune the
  method after locked Phase 7 evaluation.
- Supersedes / superseded by: supersedes D-014 fitness and variation only for the
  explicitly labeled Phase 7 method revision; D-014 remains the Phase 6 result.

### D-016 — Frozen Phase 7 confirmation on CiteSeer

- Status: Approved
- Date: 2026-12-06
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: Phase 7 confirmation, P4, and RQ1.
- Decision: run the D-015 method unchanged on PyG Planetoid CiteSeer's public
  split. The objectives, cost normalization, topology score, graph and
  architecture operators, repair rule, two retention ranges, population size,
  60-candidate budget, candidate and final training fidelities, hypervolume
  reference, compromise rule, random comparator, and fidelity diagnostic remain
  exactly as in D-015. Only the dataset and predeclared seeds change. Use ten
  paired outer search seeds `[2001, ..., 2010]`, final-training seeds
  `[2101, 2102, 2103]` for every frozen compromise, and fidelity seed `2201`.
  Each outer seed is the statistical unit; the three retrains are averaged within
  that unit. Report paired evolution-minus-random uncertainty separately for both
  frozen constraints, without choosing a constraint from the outcome. Search and
  fidelity analysis cannot access test metrics; the 40 compromises freeze before
  120 locked final retrains and test evaluations.
- Freeze evidence: the Cora Phase 7 config and three method files have SHA-256
  values `fb8cc1e...`, `bc2ebd04...`, `3692038a...`, and `853e0dcf...`,
  respectively. The confirmation entry point imports that runner and substitutes
  only the checksum-validated CiteSeer loader. Exact hashes and the comparison
  boundary are recorded in `docs/CITESEER_CONFIRMATION_PROTOCOL.md`.
- Dataset boundary: before this decision, no CiteSeer predictive or test metric
  had been computed. Contract inspection established 3,327 nodes, 3,703 features,
  six classes, 4,552 unique undirected non-self-loop edges, and public split
  counts 120/500/1,000 for train/validation/test. Raw Planetoid file hashes are
  embedded in the loader and must match before execution.
- Alternatives considered: five outer seeds; rerunning Cora; changing retention
  bounds using Cora outcomes; changing the hypervolume reference for CiteSeer;
  or keeping only the promising wide-constraint outcome. Ten seeds improve the
  uncertainty estimate, while retaining both frozen constraints avoids selective
  confirmation.
- Consequences and follow-up: this run can provide cross-dataset confirmation or
  a stronger negative/inconclusive result, but one additional small citation
  graph cannot prove scalability or broad superiority. No Phase 7 method change
  is permitted after the smoke check; any change would be a new, explicitly
  labeled development phase and would invalidate the unchanged-confirmation claim.
- Outcome note (2026-12-07): the unchanged ten-seed run completed. The primary
  hypervolume intervals included zero under both constraints. Under the frozen
  wide constraint, evolution nevertheless improved locked accuracy and Macro-F1
  and lowered normalized message cost with paired 95% intervals excluding zero.
  This supports a condition-specific predictive/resource claim, not universal
  Pareto dominance; details are in `docs/CITESEER_CONFIRMATION_RESULTS.md`.
- Supersedes / superseded by: does not supersede D-015; it freezes and transfers
  D-015 to a new dataset.

### D-017 — Post-confirmation full-graph CiteSeer GCN reference

- Status: Approved
- Date: 2026-12-07
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: deadline-scoped Phase 8 foundation and RQ1 context.
- Decision: apply the exact D-009 two-layer GCN architecture, optimizer,
  validation-loss checkpointing, 200-epoch/patience-50 schedule, public split,
  normalized features, and locked-test boundary to checksum-validated CiteSeer.
  Use ten new deterministic seeds `[2301, ..., 2310]`. No hyperparameter may be
  tuned from the completed D-016 result. The full observed graph is retained, so
  retained-edge ratio and normalized directed-message cost are both 1.0.
- Evidence or rationale: D-016 establishes a positive wide evolution-versus-random
  predictive/message-cost comparison, but that alone does not show whether either
  search condition is competitive with a conventional full-graph GCN. This small
  internal reference is higher priority under the deadline than attempting an
  unverified external reproduction.
- Consequences and follow-up: report this as post-confirmation contextual evidence,
  not part of the untouched confirmatory hypothesis. Use an independent two-sample
  interval when comparing its ten model seeds with the ten outer-seed marginal
  Phase 7 values; do not manufacture pairing. Completing this reference does not
  complete Phase 8's GASSIP/EGNAS provenance and reproduction investigation.
- Outcome note (2026-12-07): all ten runs completed. The full-graph GCN achieved
  0.7068 accuracy and 0.6758 Macro-F1, both higher than wide evolution by
  independent intervals excluding zero. Evolution reduced edges/messages but used
  more parameters and higher measured latency. The positive D-016 claim is thus
  limited to evolution versus matched random search.
- Supersedes / superseded by: none; does not change D-009 or D-016.

### D-018 — PubMed contextual baseline and one-seed feasibility transfer

- Status: Approved
- Date: 2026-12-07
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: deadline-scoped Phases 8–9 feasibility and RQ1 context.
- Decision: before observing any PubMed predictive metric, freeze the canonical
  Planetoid public split and raw hashes. Run the unchanged D-009 full-graph GCN
  under ten new seeds `[2401, ..., 2410]`. Separately transfer D-015 unchanged to
  PubMed using one outer search seed `2501`, final seeds `[2601, 2602, 2603]`,
  and fidelity seed `2701`. Keep both retention constraints, both methods, 60
  candidates per run, candidate/final fidelities, objectives, operators,
  hypervolume reference, compromise rule, and fidelity diagnostic unchanged.
- Evidence or rationale: a full repeated PubMed confirmation and external-baseline
  reproductions cannot safely fit the remaining CPU-only deadline. One complete
  outer seed preserves the search method and budget while providing a third-
  dataset feasibility check; the ten-seed fixed baseline supplies stable context.
- Consequences and follow-up: the search result is descriptive and cannot support
  uncertainty, significance, or a third-dataset confirmation claim. It must never
  be pooled with Cora/CiteSeer as if all had equal replication. A later full study
  needs at least five predeclared outer seeds and matched external comparators.
- Outcome note (2026-12-07): all 240 candidates, 24 fidelity fits, and 12 final
  retrains completed. Random search had higher Pareto hypervolume under both
  constraints. Conditional on the single outer seed, evolution nevertheless
  improved final accuracy over random by 0.0073 (high) and 0.0163 (wide) and
  lowered normalized message cost; it was higher on every paired final seed.
  The full-graph GCN remained more accurate, smaller, and faster. The PubMed
  result is positive feasibility evidence only; details and limits are in
  `docs/PUBMED_FEASIBILITY_RESULTS.md`.
- Supersedes / superseded by: none; does not change D-015 or D-016.

### D-019 — Deadline comparator classification after external audit

- Status: Approved
- Date: 2026-12-07
- Owner/approver: research-group user in repository conversation.
- Phase/RQ affected: Phase 8 and the deadline-scoped RQ1 comparison; future RQ2.
- Decision: retain matched Pareto random search as the causal search-strategy
  comparator and the locally executed full-graph GCN as contextual reference.
  Include GASSIP and EGNAS only in a separately labelled published-results table.
  Do not call either external method reproduced and do not calculate controlled
  effects or runtime rankings against their paper values.
- Evidence or rationale: the GASSIP paper and exact PDF checksum were verified,
  but no authoritative public implementation, source version, software license,
  or executable configuration was located. EGNAS has an official repository at
  pinned commit `3a879036347e6d296ec678013f51816a18d850f3`, but no repository
  license; its documented PyTorch 1.13/CUDA 11.7 stack is incompatible with the
  validated CPU environment, its import smoke fails on missing `torch_scatter`,
  and its released loop reads test accuracy every epoch. EGNAS also searches
  architecture/hyperparameters rather than the input graph. Full details are in
  `docs/BASELINE_REPRODUCTION_AUDIT.md`.
- Consequences and follow-up: the deadline submission can make matched local
  evolution-versus-random claims and show external paper numbers only as
  unmatched context. RQ2 remains unanswered by controlled evidence. A future
  comparison requires author code or a declared GASSIP reimplementation plus an
  isolated EGNAS environment and a predeclared, leakage-safe matching protocol.
- Supersedes / superseded by: supersedes D-106 for the current deadline only.

### D-209 — Journal extension evidence boundary

- Status: Approved for implementation
- Date: 2026-12-28 Africa/Nairobi
- Owner/approver: Group 16 extension request
- Phase/RQ affected: Journal extension, baseline validity and learning/evolution ablations
- Decision: Use a distinct `extension_v1` identity, deterministic canonical learned scores without jitter, matched validation search, the original and operator cost definitions, and a locked final split. Keep upstream UGS, the historical local UGS and the nonnegative local variant separately identified. Require complete paired families and withhold a UGS significance claim for a single-class comparator group.
- Evidence or rationale: Frozen Flickr UGS was constant at 42.343% over 15 runs at 70% retention. Raw-feature validation improved class coverage in the historical audit while exposing separate numerical stops. The new estimator and same-score random-search control separate feature preparation, computational definition, and search efficacy.
- Consequences and follow-up: Use the experimental machine to verify performance and estimate runtime. Select the 15- or 30-seed schedule before extension test access. Keep past observations and original analysis in their frozen protocols. See `reports/experiment_plan.md`.

### D-210 — Pre-run cross-dataset schedules and UGS evidence

- Status: Proposed for the pre-run choice
- Decision: Offer fixed 15- and 30-seed scopes at the same 40-fit search budget. Choose the scope from feasibility and pilot wall time before opening extension test scores. Use a predefined analysis profile to reproduce the conclusions without UGS using the same run records.
- Evidence or rationale: The exact historical Flickr score matches the raw test majority. The historical validation audit reproduced single-class predictions. A complete method group with a new single-class local UGS seed is withheld from the principal Pareto calculation as well as the UGS significance family. Raw diagnostics and all seed dispositions remain in the standard analysis.
- Follow-up: Run the validation diagnostic and report baseline provenance. See `reports/prioritized_execution_plans.md`.

### D-211 — Validation-only real Cora pilot

- Status: Approved for the local pilot
- Decision: Use the public Cora split, 70% unique edge retention for sparse methods, and development seeds 9101–9103. Use the production grammar, operator objective, and scoring/repair/search algorithms, with a five-member population and 20 unique candidate fits. Keep the candidate schedule at 60 epochs and patience 15. Cap teacher and final training at 100 epochs and patience 15. Use a 0.005 validation accuracy band for tuned and searched models, with shared baseline tuning and one cached teacher per seed. Store the pilot under `results/extension_pilot/`.
- Evidence boundary: This pilot validates feasibility and supplies descriptive seed-level comparisons. Test targets are inaccessible to fitting, selection, reporting and statistics. It has no role in confirmatory statistical tables.
- Follow-up: Measure all six methods on seed 9101, then estimate the remaining budget before starting 9102 and 9103.

### D-212 — Focused optimization pilot on approved development seeds

- Status: Approved in the development-pilot request
- Decision: Freeze the Cora width frontier, equal-budget inference/search controls, nested retention and train-node-only KD grid on seeds 9101–9103 before any new validation outcomes. Rebuild and verify old checkpoints using their exact schedules. Keep the unchanged search grammar, common operator cost and protected forest. Treat the higher-retention combined method as development-selected.
- Evidence boundary: All measurements are validation-only. New staging directories and checksummed checkpoints protect both prior results and split identity. The original evaluation and confirmation protocols continue to use cross-entropy by default.
- Operational protocol: See reports/cora_optimization_pilot_protocol.md.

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
