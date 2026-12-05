# Research Context

## Project objective

This project investigates whether a derivative-free, nature-inspired optimizer can jointly choose a sparse input graph and a valid GNN architecture while preserving predictive quality, representation diversity, and robustness under an explicit computational budget. Conventional gradients may train a candidate GNN's weights; they do not optimize the graph or architecture decisions in the evolutionary condition.

The immediate task is repository initialization. No method has been implemented and no result has been produced.

## Source documents inspected

1. `PRISMA_Informed_Related_Work_Gap_Analysis__3_.pdf` (14 pages, November 2026) is the scientific evidence base. It contains the PRISMA-informed search record, a 30-reference priority bibliography, thematic synthesis, P1–P5 evidence matrices, the comparative gap, a conceptual objective, and threats to validity.
2. `Detailed Guideline (1).pdf` (5 pages, titled *Strategic Publication Guidelines for High-Impact Research Papers 2026*) specifies a paper structure: a concise abstract, gap-led introduction, thematic related work with a comparison table, reproducible mathematical and algorithmic description, RQ-linked evaluation, ablations, statistical uncertainty, limitations, and artifact availability.

Text was successfully extracted locally with `pypdf`. The review itself warns that it is access-restricted and PRISMA-informed rather than a complete PRISMA 2020 systematic review: full three-database deduplication, full-text exclusion accounting, and the original qualitative quality instrument are incomplete. Its 30 references are a priority bibliography, not a fully adjudicated inclusion set. These boundaries constrain novelty claims and should remain in the revised review.

## Two optimization targets

The project must maintain a precise distinction:

- **Input-graph structure optimization** changes the edges through which information propagates, for example by retaining a subset of observed undirected edges.
- **GNN architecture optimization** changes the neural computation, such as per-layer message-passing operators, aggregation behavior, propagation depth, hidden width, and residual connectivity.

Changing only one target is not joint optimization.

## Established evidence and research gap

The reviewed literature already includes:

- GASSIP: differentiable graph sparsification, architecture search, and network pruning.
- EGNAS, BRKGA-GNN, CAS-DGNN, and ABG-NAS: evolutionary or hybrid GNN architecture search.
- G-RNA and other work on robustness-oriented architecture or graph masks.
- LRGNN: differentiable depth and skip-connection search with representation-distance analysis.
- FastGNAS: infrastructure for scaling GNAS execution.
- Hybrid/supernet systems showing that evolutionary selection and weight sharing can coexist.

Therefore, the defensible gap is not that joint graph and architecture optimization has never been attempted. The review does not find a comprehensive, controlled comparison between **discrete evolutionary joint graph–architecture optimization** and **differentiable joint optimization** under matched conditions across:

1. predictive performance and the accuracy–sparsity trade-off;
2. representation preservation or over-smoothing behavior;
3. graph-scale and memory behavior;
4. candidate-evaluation fidelity and end-to-end search cost; and
5. robustness under controlled perturbations or missing features.

This is a comparative, experimentally testable gap. Cross-paper runtime or accuracy numbers are not a substitute because search spaces, datasets, splits, hardware, training schedules, and cost definitions differ.

## Target properties

| Code | Planned property | Operational evidence required |
|---|---|---|
| P1 | Input-graph structure optimization | The method explicitly searches, learns, prunes, or reweights input edges/adjacency masks. |
| P2 | GNN architecture optimization | The method searches message passing, aggregation, propagation, layers, or neural connectivity. |
| P3 | Nature-inspired derivative-free search | Evolutionary, genetic, swarm, or related selection controls graph/architecture decisions; weight gradients remain allowed. |
| P4 | Resource-aware search | A resource quantity enters fitness or a constraint, rather than being reported only afterward. |
| P5 | Robustness testing | Evaluation changes conditions through attacks, missing attributes, graph perturbations, or distribution shifts. Multiple ordinary datasets alone do not count. |

All five are planned capabilities. A manuscript table must label them as planned until implementation and evidence justify a stronger label. This evidence rule overrides the publication guideline's generic suggestion that the proposed row visually show superior coverage.

## Conceptual method

A candidate is

\[
C = (M, O),
\]

where \(M\) represents or parameterizes an input-edge mask and \(O\) represents valid architectural choices. A preliminary scalar objective is

\[
F(M,O) = L_{\mathrm{val}}(M,O)
  + \lambda_{\mathrm{edge}}\frac{\lVert M\rVert_0}{|E|}
  + \lambda_{\mathrm{cost}}\,\widehat{C}_{\mathrm{deploy}}(M,O),
\]

subject to graph-validity constraints, architecture-validity constraints, and an explicit search-compute budget. Lower fitness is better. The validation loss is computed after training candidate weights on the training split. Test labels and test metrics are excluded from candidate selection.

This formula is provisional. The deployment-cost definition, normalization reference, coefficient selection, and whether constraints or Pareto optimization are preferable remain open decisions. Search cost must be recorded separately from deployment cost.

The eventual evolutionary loop is expected to include initialization, selection, crossover, mutation, elitism, and validity checking or repair. This expectation does not yet select a specific evolutionary family, population size, variation operators, or candidate-training scheme.

### Candidate graph encodings

**A. Direct binary edge encoding.** One gene represents one unique observed undirected edge. It is transparent and suitable as a reference on Cora but grows linearly with the number of unique edges and may create costly or invalid masks.

**B. Compact parameterized selection.** Each edge receives a score based on feature similarity, neighborhood similarity, and structural importance. The chromosome evolves nonnegative mixture weights summing to one plus a target retention ratio, and the top-ranked edges are retained. This is compact but restricts the masks that can be expressed and may incur feature/scoring preprocessing costs. The score components, normalization, tie handling, transductive assumptions, and leakage controls are not finalized.

Approach B is a proposed direction, not a validated novel algorithm. Approach A is a reference representation, not automatically a scalable solution.

### Provisional architecture space

The initial ideas are GCN, GAT, and GraphSAGE message-passing operators; 2–4 layers; hidden dimensions from 16–64; heterogeneous per-layer choices; and optional residual connections. These require a formal grammar before use. In particular, “operator” and “aggregator” should not be double-counted, residual dimension mismatches need a defined projection rule, and activation, heads, dropout, normalization, and output-layer behavior need explicit treatment.

## Experimental research questions

- **RQ1:** Does joint evolutionary optimization improve the accuracy–sparsity trade-off compared with graph-only and architecture-only optimization?
- **RQ2:** How does evolutionary joint optimization compare with differentiable joint optimization under matched computational resources?
- **RQ3:** Does joint optimization preserve node-representation diversity across propagation depths?
- **RQ4:** How robust are discovered graph–architecture combinations under controlled graph perturbations and missing node features?

Every reported table and figure should identify the RQ it answers.

## Evaluation design principles

- Begin with Cora and semi-supervised node classification; expand to CiteSeer and PubMed only after the earlier phase is accepted.
- Compare a fixed standard GNN, random sparsification, feature-similarity sparsification, random architecture search, architecture-only evolution, graph-only evolution, sequential optimization, joint evolution, and a verified differentiable joint comparator where feasible.
- Use the same dataset version, split, preprocessing, allowed information, operator space, training/evaluation protocol, and defensible budget across matched comparisons.
- Separate outer search strategy from inner candidate evaluation. Weight sharing, inheritance, early stopping, and low-fidelity training may change ranking quality and must be controlled or ablated.
- Report predictive metrics (at minimum accuracy and a justified F1 variant), retained-edge ratio, search wall time, CPU/GPU time, peak memory, model/deployment metrics, final-training cost, and inference cost.
- Measure representation diversity directly—for example with a predeclared normalized pairwise distance or Dirichlet-energy formulation—rather than inferring over-smoothing from accuracy alone.
- Use repeated independent runs and uncertainty. Predeclare the statistical unit, number of runs, interval method, and paired test/effect size where appropriate; do not add p-values mechanically when assumptions are unmet.
- Robustness conditions must specify perturbation mechanism, severity, randomness, and whether perturbations occur at search time, final training time, or evaluation time.

## Leakage boundary

The node-classification setting is transductive unless a later decision says otherwise. Even in a transductive protocol:

- only training labels may update model weights;
- validation labels may select candidates and hyperparameters;
- test labels and test metrics may be used only for locked final evaluation;
- graph scoring must not use validation or test labels;
- any use of all-node features or full topology for unsupervised scoring must be declared and applied consistently to baselines;
- preprocessing fitted from labels or outcome statistics must be fitted only on the permitted split.

## Known ambiguities and feasibility concerns

1. **Budget equivalence:** wall-clock time, candidate trainings, epochs, GPU-hours, and energy are not interchangeable. The primary budget and stopping rule are undecided.
2. **Fitness specification:** deployment cost, its normalization, and coefficient selection are undefined. Validation loss may favor different candidates than validation accuracy or Macro-F1.
3. **Edge semantics:** unique undirected edge counting, self-loops, duplicate/coalesced edges, connectivity constraints, and isolated-node policy are not yet fixed.
4. **Encoding fairness:** direct masks have far more degrees of freedom than compact scoring. Equal generations or mutations would not imply equal search effort.
5. **Candidate cost:** even a modest population times generations times training epochs can require hundreds of candidate trainings. CPU-only joint search may be impractical without a measured low-fidelity protocol.
6. **Evaluation bias:** early stopping, weight inheritance, supernet sharing, and caching can improve speed while changing rankings. Their use must be consistent or explicitly studied.
7. **Differentiable comparator:** GASSIP is the most relevant comparator, but compatibility, maintained code, dependency versions, dataset protocol, and hardware feasibility must be verified before calling it reproduced.
8. **Representation metric:** the exact diversity metric, layer normalization, sampled node pairs, and relationship to depth are undecided.
9. **Robustness protocol:** perturbation types/severities and missing-feature mechanisms are not specified; tuning on test corruptions would leak evaluation information.
10. **Statistical design:** the number of seeds, pairing strategy, confidence interval, multiplicity handling, and minimum practically relevant effect are open.
11. **Scalability claim:** Cora is a correctness and feasibility study. CiteSeer and PubMed are still small citation benchmarks and cannot establish large-scale scalability.
12. **Literature evidence:** the review's access restrictions and incomplete full-text accounting mean all final novelty and “state of the art” claims require careful, current source verification.
13. **Publication guide:** its exact abstract form and “superior coverage” language may conflict with a target venue or the evidence. Venue instructions and scientific honesty take precedence.
14. **Final model protocol:** whether selected candidates are retrained from scratch, how training epochs are chosen, and how often the locked test set is evaluated remain undecided.

## Intended paper outputs

The final research paper should include a precise mathematical formulation, reproducible algorithm description and pseudocode, complexity analysis, RQ-linked experiments, fair baselines, ablations, statistical uncertainty, internal/external validity limitations, and an artifact-availability statement that is true at submission time. The revised literature review must retain its evidence boundaries and avoid universal or first-of-kind claims not supported by the search.
