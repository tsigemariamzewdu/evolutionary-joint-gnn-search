# Implementation Plan

## Phase policy

Phases are ordered gates. Do not start Phase 1 until the group approves the initialization artifacts. For every later phase: resolve relevant entries in `RESEARCH_DECISIONS.md`, estimate cost before running, implement the smallest testable unit, satisfy the acceptance criteria, record real runs in `EXPERIMENT_LOG.md`, and obtain group review before materially expanding the search.

## Phase 0 — Repository initialization (current)

**Goal:** establish the persistent scientific and engineering rules without implementing research code.

**Acceptance criteria**

- Both source PDFs are located and inspected.
- `AGENTS.md`, `RESEARCH_CONTEXT.md`, `IMPLEMENTATION_PLAN.md`, `RESEARCH_DECISIONS.md`, and `EXPERIMENT_LOG.md` exist.
- The gap, conceptual method, evidence boundaries, open decisions, phase gates, and experiment template are documented.
- No GNN, sparsification, evolutionary-search code, or claimed result is introduced.
- The group reviews and explicitly authorizes Phase 1.

## Phase 1 — Reproducible GCN baseline on Cora

**Goal:** create a trustworthy training and evaluation foundation.

**Planned work:** project packaging; configuration loading; Cora loading; split and mask validation; deterministic seed control; a standard two-layer GCN; training, validation-based selection, locked test evaluation; metric/runtime/environment logging; unit and smoke tests.

**Acceptance criteria**

- A clean checkout can install documented dependencies and run a CPU smoke configuration.
- Dataset version, feature/label dimensions, directed storage count, unique undirected edge count, self-loop convention, and split counts are logged and asserted.
- Training reads training labels only; early stopping/model selection reads validation labels only; automated tests demonstrate that test labels/metrics do not enter training or selection.
- Identical seed and configuration reproduce the same CPU result within a documented tolerance.
- At least three predeclared seeds complete; actual metrics, uncertainty, runtime, hardware, versions, and failures are logged without claiming benchmark superiority.
- Configuration, checkpoint selection, and final-evaluation procedures are documented.

## Phase 2 — Reference graph sparsification

**Goal:** validate graph operations independently of architecture search.

**Planned work:** unique-undirected-edge utilities; symmetric mask application; random retention; feature-similarity ranking; retention sweeps; graph and predictive metrics with the Phase 1 architecture fixed.

**Acceptance criteria**

- Tests prove symmetry, exact/defined retention rounding, deterministic tie handling, no accidental duplicate edges, and the declared self-loop policy.
- Random and similarity methods use identical requested retention levels and at least three sparsification seeds where stochastic.
- Graph scoring uses no validation/test labels; any transductive use of all-node features/topology is explicitly logged.
- Retention levels include the unsparsified graph and predeclared nontrivial levels.
- Accuracy/F1, retained-edge ratio, isolated nodes/components as applicable, preprocessing time, training time, and uncertainty are recorded.

## Phase 3 — Configurable GNN architecture builder

**Goal:** express and validate the architecture search space without search.

**Planned work:** a typed architecture specification/grammar, GCN/GAT/GraphSAGE construction, depth and width choices, optional residuals, and validity repair or rejection.

**Acceptance criteria**

- Every legal specification builds and completes forward/backward CPU smoke tests on Cora.
- Invalid depth/operator/residual/dimension combinations fail clearly or are deterministically repaired according to documented rules.
- Encode/decode round trips preserve specifications.
- Parameter counts and a declared deployment-cost proxy are independently checked on representative cases.
- The exact search-space cardinality (or a justified bound) is documented before Phase 4.

## Phase 4 — Architecture-only search

**Goal:** test the evolutionary machinery while the input graph stays fixed.

**Planned work:** architecture chromosome; initialization; selection; crossover; mutation; elitism; constraint handling; fitness evaluation; random-search comparator; strict budget accounting.

**Acceptance criteria**

- Unit tests cover chromosome validity, variation operators, elite preservation, deterministic seeded behavior, and hard budget termination.
- Evolution and random search receive the same architecture space, candidate-training fidelity, validation information, and primary budget.
- The test split remains inaccessible during search.
- Population diversity, candidate count, invalid/duplicate/cache events, best-so-far validation fitness, and search cost are logged.
- At least one tiny end-to-end search smoke test completes; any full run has a written cost estimate and approval first.

## Phase 5 — Graph-only search and representation study

**Goal:** compare direct and compact graph encodings with architecture fixed.

**Planned work:** direct binary mask reference; compact score-weight/retention representation; constraint repair; graph-only evolution; matched random-search controls; expressivity and cost analysis.

**Acceptance criteria**

- Both representations decode deterministically to symmetric valid graphs under explicit edge/self-loop conventions.
- Compact mixture weights satisfy nonnegativity and sum-to-one tolerance; retention and tie rules are tested.
- Direct-mask crossover/mutation cannot split an undirected pair or silently exceed the budget.
- Comparisons state how unequal dimensionality and expressivity are handled; candidate evaluations and compute are matched or normalized defensibly.
- Predictive, sparsity, structural, preprocessing, and search-cost outcomes are recorded over repeated seeds.
- No claim of compact-encoding novelty or scalability is made from Cora alone.

## Phase 6 — Joint evolutionary graph–architecture search

**Goal:** combine approved graph and architecture representations in one valid chromosome and evaluate RQ1.

**Planned work:** joint representation; coordinated variation/repair; joint fitness; graph-only, architecture-only, sequential, joint, and random-search ablations.

**Acceptance criteria**

- Joint encode/decode, crossover, mutation, and repair tests preserve all graph and architecture invariants.
- All ablations use the same data protocol and defensible matched budgets; differences are documented.
- Validation drives search and the test split is evaluated only after the selection protocol is locked.
- Repeated runs report the accuracy/F1–retained-edge trade-off with uncertainty, not only a single scalar fitness.
- Search traces and failure modes are retained sufficiently to audit each conclusion.

## Phase 7 — Resource-aware objectives and candidate evaluation

**Goal:** establish P4 and quantify speed–fidelity trade-offs.

**Planned work:** define cost metrics and normalization; hard budget enforcement; compare candidate-training fidelities; optional caching/inheritance only as declared ablations; consider scalar, constrained, or Pareto formulations.

**Acceptance criteria**

- Search cost, final retraining cost, and inference/deployment cost are separately measured.
- The primary resource constraint has a unit, measurement method, reference value, and tested stopping behavior.
- At least one ablation varies \(\lambda_{\mathrm{edge}}\), \(\lambda_{\mathrm{cost}}\), or the corresponding constraints.
- Low-fidelity versus fuller candidate rankings are compared with a predeclared rank-agreement measure on a manageable sample.
- Wall time, CPU/GPU time, peak memory, evaluated candidates, and epochs are logged; hardware parallelism is not presented as optimizer efficiency.

## Phase 8 — Baseline reproduction investigation

**Goal:** establish which literature baselines can be compared faithfully, especially GASSIP and EGNAS.

**Planned work:** locate authoritative implementations; pin compatible environments; map datasets/splits/search spaces/budgets; run minimal verification; document deviations and feasibility.

**Acceptance criteria**

- Each candidate baseline has a provenance record (paper, repository/version, license, configuration, and checksum or commit).
- A method is called “reproduced” only if its implementation and protocol are verified; otherwise label it reimplementation, partial reproduction, or unavailable with reasons.
- GASSIP/EGNAS smoke results are checked against internally consistent expectations without fabricating agreement.
- The final comparator set and matching rules are approved before full experiments.
- Failed setup attempts and irreconcilable protocol differences are logged.

## Phase 9 — Full comparative evaluation

**Goal:** answer RQ1–RQ4 with controlled experiments and honest limits.

**Planned work:** approved datasets; evolutionary versus differentiable comparison; graph-only, architecture-only, sequential, joint, and random controls; robustness; representation diversity; scalability/resource profiling; ablations; statistical analysis.

**Acceptance criteria**

- An experiment manifest freezes hypotheses/RQs, configurations, seeds, split IDs, budgets, metrics, stopping rules, statistical methods, and exclusion rules before final runs.
- Methods use identical data and matched resources wherever claimed; all departures are visible.
- Direct representation-diversity metrics are reported across depths; accuracy alone is not treated as smoothing evidence.
- Perturbation and missing-feature type, severity, seed, and stage are predeclared; robustness tests do not feed back into selection unless explicitly studying robust search.
- Repeated runs report effect sizes and justified intervals/tests, including negative and inconclusive outcomes.
- Scalability conclusions are limited to measured graph sizes and hardware. Search, final training, and inference costs remain separate.
- Each result artifact maps to an RQ, configuration, code revision, and experiment-log entry.

## Phase 10 — Reproducibility verification and paper preparation

**Goal:** produce auditable artifacts, a revised review, and a defensible research paper.

**Planned work:** clean-room rerun; artifact audit; result-table generation from raw records; mathematical/pseudocode/complexity write-up; limitations; revised literature review; archive preparation.

**Acceptance criteria**

- A fresh environment reproduces designated tables/figures from versioned configurations and raw result records.
- Reported values are programmatically traceable; manual copying is independently checked.
- The paper includes formulation, variable/constraint definitions, pipeline figure, pseudocode, complexity, setup, baselines, ablations, uncertainty, and internal/external validity limitations.
- Claims use the correct evidence level: planned, implemented, observed, or statistically supported.
- Citation metadata and novelty statements are reverified against authoritative sources.
- Code/data/configuration availability and archival statements describe artifacts that actually exist.

## Phase 11 — Revision-guide exactness and optional ACO hybrid

**Goal:** implement the instructor's cosine-backbone and validation-accuracy/MAC
Pareto formulation exactly where mathematically feasible, and evaluate the
optional nature-inspired hybrid pathway without rewriting completed evidence.

**Planned work:** cosine-only maximum spanning forest; guide-defined MAC
calculation; two-objective NSGA-II selection; matched rerun of the four component
conditions; Flickr 80%-sparsity GA-versus-GA+ACO ablation; feasibility proof for
disconnected and originally isolated graphs; regenerated statistical analysis
and manuscript.

**Acceptance criteria**

- Unit tests prove that cosine alone determines deterministic forest membership,
  every forest edge is protected, feasible masks meet the exact target, and no
  originally non-isolated vertex becomes isolated.
- The guide MAC formula is independently checked on representative depths,
  widths, node counts, and edge counts.
- Search tests prove two-objective dominance, crowding selection, hard candidate
  termination, deterministic compromise selection, and absence of test access.
- ACO tests prove deterministic seeded proposals, pheromone evaporation/bounds,
  homophily-weighted reinforcement, and unchanged forest protection.
- The full protocol, seeds, budgets, feasibility boundary, compute estimate,
  failure policy, and paired Wilcoxon analysis are frozen in
  `docs/PHASE_2_REVISION_PROTOCOL.md` before locked runs.
- All completed and failed runs are appended to `docs/EXPERIMENT_LOG.md`; the
  original D-020 records and claims remain auditable and unchanged.
- The final PDF states that 80% sparsity is feasible only on Flickr and that 90%
  is infeasible under the protected observed-edge forest on all four datasets.

## Proposed repository structure

Only the documentation files are created during initialization. The remaining paths are a proposal for later phases.

```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml                 # packaging and core tooling (Phase 1)
├── configs/
│   ├── baseline/
│   ├── sparsification/
│   ├── search/
│   └── evaluation/
├── docs/
│   ├── RESEARCH_CONTEXT.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── RESEARCH_DECISIONS.md
│   └── EXPERIMENT_LOG.md
├── src/
│   └── joint_gnn_search/
│       ├── data/                  # loading, splits, preprocessing
│       ├── models/                # configurable GNNs
│       ├── training/              # train/validate/final-evaluate
│       ├── sparsification/        # masks, scorers, graph invariants
│       ├── representations/       # graph/architecture chromosomes
│       ├── fitness/               # objectives and cost accounting
│       ├── search/                # random and evolutionary methods
│       ├── metrics/               # prediction, graph, smoothing, cost
│       └── experiments/           # orchestration and result schema
├── tests/
│   ├── unit/
│   └── integration/
├── scripts/                       # thin reproducible entry points
├── results/                       # ignored generated outputs; schema documented
└── artifacts/                     # ignored checkpoints/search traces by default
```

The structure intentionally separates scientific concerns while avoiding a framework-heavy design. New top-level directories should be introduced only when their phase begins.
