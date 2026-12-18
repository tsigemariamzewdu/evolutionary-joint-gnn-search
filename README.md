# Evolutionary Joint GNN Search

Research code for derivative-free joint optimization of input-graph structure
and GNN architecture. The project is phase-gated; see
[`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md),
[`docs/RESEARCH_CONTEXT.md`](docs/RESEARCH_CONTEXT.md), and the frozen
[`comparative evaluation protocol`](docs/COMPARATIVE_EVALUATION_PROTOCOL.md).

## Current status: comparative study complete; revision-guide study in progress

The four-dataset evaluation grid is complete: Cora, CiteSeer, PubMed, and
Flickr each have 210/210 finished tasks. Across 36 baseline cells and 20
ablation cells, the analysis includes 840/840 locked seed-level outcomes using
15 paired seeds per cell.

The main positive result is scale-dependent. On Flickr, connectivity-repaired
joint search significantly outperformed full GCN, GAT, and GraphSAGE, random
pruning, canonical DropEdge, and UGS at both 70% and 90% retention. Against the
strongest requested baseline, full GraphSAGE, paired median accuracy gains were
1.941 and 2.420 percentage points, respectively; both Holm-adjusted p-values are
0.000366. This superiority did not transfer to Cora, CiteSeer, or PubMed, and
the repository does not claim universal state-of-the-art performance.

The complete numerical audit and claim boundary are in
[`docs/COMPARATIVE_EVALUATION_RESULTS.md`](docs/COMPARATIVE_EVALUATION_RESULTS.md).
Final report files, including the manuscript, PDF, statistical appendix, vector
diagram, author metadata, and checklist, are documented in
[`paper/README.md`](paper/README.md).

On 18 December 2026, the group authorized a separate study implementing the
instructor's Phase 2 mathematical-rigor guide. It uses a cosine-only maximum
spanning forest, two-objective NSGA-II selection over validation error and the
guide-defined MAC equation, and the optional ACO homophily-pheromone pathway.
The frozen protocol and feasibility proof are in
[`docs/PHASE_2_REVISION_PROTOCOL.md`](docs/PHASE_2_REVISION_PROTOCOL.md). The
earlier 840 outcomes remain unchanged and are not relabelled as results of the
new method.

Run a no-test implementation smoke:

```bash
env -u PYTHONPATH .venv/bin/run-phase2-revision \
  --dataset Cora \
  --condition full_repaired_joint \
  --guidance ga \
  --retention 0.7 \
  --smoke
```

Inspect the restartable task count without training:

```bash
env -u PYTHONPATH .venv/bin/run-phase2-revision-grid \
  --dataset Flickr \
  --part all \
  --dry-run
```

The frozen grid contains 75 tasks for each citation dataset and 105 for Flickr,
including 15 paired standard-GA and GA+ACO searches at 20% retention. Generate
only a clearly labelled progress report while the grid is incomplete with:

```bash
env -u PYTHONPATH .venv/bin/analyze-phase2-revision --allow-incomplete
```

The protected forest makes 90% sparsity infeasible on all four approved
datasets; Flickr at 80% sparsity is the only feasible point in the requested
80%--90% interval. The final report will state this mathematical boundary rather
than weaken the connectivity guarantee or invent edges.

## Phase 1: Cora GCN baseline

The current implementation is a configuration-driven, full-batch two-layer GCN baseline. It uses the PyTorch Geometric Planetoid Cora public split, training labels for gradient updates, validation labels for checkpoint selection, and test labels only in the final evaluation of a frozen checkpoint.

Create an isolated environment and install the project:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

Run the tests without downloading Cora:

```bash
.venv/bin/python -m pytest
```

Run a short training-only smoke check. This downloads Cora on first use but deliberately skips the test split:

```bash
.venv/bin/run-cora-baseline --config configs/baseline/cora_gcn.yaml --smoke
```

Run the approved five-seed baseline, including one locked test-metric computation per seed:

```bash
.venv/bin/run-cora-baseline --config configs/baseline/cora_gcn.yaml
```

Generated datasets and results are ignored by Git. Each result directory contains the resolved configuration, dataset conventions, per-seed records, aggregate metrics, timings, environment versions, and Git state.

For same-seed CPU reproducibility in the same recorded software and hardware
environment, integer outcomes (including selected epoch) must match exactly and
losses and classification metrics must have an absolute difference no greater
than `1e-7`. The deterministic integration test enforces the stronger condition
of exact equality. Two seed-11 smoke runs on 2026-12-05 also produced identical
epoch histories and frozen validation metrics; wall-clock and latency measurements
are expected to vary and are excluded from this comparison.

The smoke command is an implementation check, not a reportable experiment. Actual runs must be appended to [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

## Phase 2: Reference graph sparsification

Phase 2 compares the full Cora graph with random, cosine-feature, and
Jaccard-neighborhood edge retention under the fixed Phase 1 GCN. The approved
grid, seeds, edge conventions, information boundary, and output location are in
`configs/sparsification/cora_reference.yaml` and D-010 in the decision log.

Run the no-test smoke grid:

```bash
.venv/bin/run-cora-sparsification --config configs/sparsification/cora_reference.yaml --smoke
```

Run the locked 180-model grid:

```bash
.venv/bin/run-cora-sparsification --config configs/sparsification/cora_reference.yaml
```

The runner records each graph condition and model fit separately, then reports
model-seed-marginal uncertainty, graph-seed variation for random retention, and
paired changes from the full graph. See `docs/PHASE_2_SUMMARY.md` for the audited
result summary and limitations.

## Phase 3: Configurable architecture builder

Phase 3 defines a frozen 2,025-specification space over heterogeneous GCN,
GraphSAGE, and GAT layers. Specifications have fixed-length encodings, explicit
validity rules, optional hidden residuals, and parameter/edge-message costs.

Validate five representative architectures on Cora:

```bash
.venv/bin/validate-cora-architectures --config configs/architecture/cora_space_validation.yaml --smoke
```

Validate every legal architecture:

```bash
.venv/bin/validate-cora-architectures --config configs/architecture/cora_space_validation.yaml
```

See `docs/PHASE_3_SUMMARY.md` for the grammar, cardinality derivation, encoding,
cost semantics, exhaustive validation evidence, and limitations.

## Phase 4: Architecture-only search

Phase 4 compares budget-matched evolutionary and uniform random search over the
frozen 2,025-architecture space while keeping the full Cora graph fixed.

Run the no-test search smoke check:

```bash
.venv/bin/run-cora-architecture-search --config configs/search/cora_architecture_search.yaml --smoke
```

Run the full matched search and locked final evaluation:

```bash
.venv/bin/run-cora-architecture-search --config configs/search/cora_architecture_search.yaml
```

Interrupted runs can be resumed safely with `--resume RESULT_DIRECTORY`; an
exclusive filesystem lock prevents concurrent writers. See
`docs/PHASE_4_SUMMARY.md` for the selected architectures, matched-budget results,
locked comparison, costs, incident record, and limitations.

## Phase 5: Graph-only representation search

Phase 5 keeps the approved two-layer GCN fixed and compares direct undirected-edge
masks with compact label-free score/retention chromosomes. Evolution and random
search receive matched candidate budgets within each representation.

Run the no-test smoke check:

```bash
.venv/bin/run-cora-graph-search --config configs/search/cora_graph_search.yaml --smoke
```

The completed full protocol evaluated 480 candidates and froze 12 winners before
36 locked retrains. Direct evolution showed a positive observed mean accuracy
difference over direct random search, but the three-seed confidence interval
included zero; compact evolution showed no advantage. See
`docs/PHASE_5_SUMMARY.md` for results, costs, checksums, and limitations. Generated
artifacts are written beneath `results/graph_search/` and remain ignored by Git.

## Phase 6: Joint graph–architecture search

Phase 6 combines direct undirected-edge masks with the frozen 2,025-architecture
grammar. It compares joint evolution, joint random search, graph-only evolution,
architecture-only evolution, and sequential graph-then-architecture evolution
under equal 40-candidate budgets.

Run the no-test smoke check:

```bash
.venv/bin/run-cora-joint-search --config configs/search/cora_joint_search.yaml --smoke
```

The completed protocol evaluated 600 candidates, froze 15 winners, and performed
45 locked final retrains. Joint evolution selected the sparsest graphs but did not
improve predictive performance; architecture-only was the strongest accuracy
condition. See `docs/PHASE_6_SUMMARY.md` for paired intervals, costs, checksums,
and limitations. Generated artifacts remain ignored beneath `results/joint_search/`.

## Phase 7: Topology-aware resource-aware search

Phase 7 is a preregistered method revision, not a favorable-seed rerun. It uses
topology-aware edge swaps, minimum-degree repair, and Pareto selection over
validation loss, retained edges, and normalized directed-message cost. Evolution
is compared with matched random sampling under two retention constraints.

Run the no-test smoke check:

```bash
.venv/bin/run-cora-resource-aware-search --config configs/search/cora_resource_aware_search.yaml --smoke
```

The completed protocol included 720 Pareto-search candidates, a 24-fit
fidelity-rank study, 12 frozen compromises, and 36 locked final retrains. Wide
evolution showed a promising mean accuracy/resource trade-off but did not beat
random search reliably or in mean Pareto hypervolume. See
`docs/PHASE_7_SUMMARY.md` for complete results and publication limitations.

The unchanged confirmation uses CiteSeer and ten independent outer search seeds.
Its predeclared boundary, budget, checksums, and interpretation rules are in
`docs/CITESEER_CONFIRMATION_PROTOCOL.md`. Run the no-test smoke check with:

```bash
.venv/bin/run-citeseer-resource-aware-confirmation \
  --config configs/search/citeseer_resource_aware_confirmation.yaml \
  --smoke
```

The completed unchanged run evaluated 2,400 search candidates and 120 locked
final retrains. Under the wide-retention condition, evolution improved CiteSeer
accuracy by 4.51 percentage points and Macro-F1 by 4.20 points while reducing
normalized message cost; paired ten-seed intervals excluded zero. The primary
hypervolume comparison did not show an evolutionary advantage, so the evidence
supports a condition-specific predictive/resource trade-off rather than general
GA superiority. See `docs/CITESEER_CONFIRMATION_RESULTS.md` for the full audit.

The next deadline-scoped Phase 8 foundation is an untuned, post-confirmation
full-graph CiteSeer GCN reference. Its smoke command is:

```bash
.venv/bin/run-citeseer-gcn-contextual \
  --config configs/baseline/citeseer_gcn_contextual.yaml \
  --smoke
```

The ten-seed reference reached 0.7068 ± 0.0058 test accuracy, higher than wide
evolution's 0.6885 ± 0.0162. Evolution retained about 29% fewer edges and used
about 31% fewer normalized messages, but selected more parameters and had higher
measured latency.

Phase 8's external-baseline investigation is complete, but GASSIP and EGNAS were
not reproduced. GASSIP had no authoritative public implementation located;
EGNAS's official release has an incompatible legacy CUDA stack, a failed import
smoke in this environment, and a search-time test-access conflict. They are
published, unmatched context only. See `docs/BASELINE_REPRODUCTION_AUDIT.md` and
`docs/PHASE_8_STATUS.md` for the provenance, protocol mapping, and claim rules.

Deadline-scoped PubMed commands use a checksum-frozen public split. Run the
no-test checks with:

```bash
.venv/bin/run-pubmed-contextual baseline --smoke
.venv/bin/run-pubmed-contextual search --smoke
```

The full baseline uses ten seeds and completed at 0.7915 ± 0.0044 test accuracy
and 0.7883 ± 0.0034 Macro-F1. The one-outer-seed search also completed. Random
search had higher Pareto hypervolume under both constraints, while evolution's
frozen final models were descriptively more accurate and used fewer normalized
messages: +0.0073 accuracy under high retention and +0.0163 under wide retention.
The standard GCN remained more accurate, smaller, and faster. This must be
described as feasibility evidence rather than confirmation; see
`docs/PUBMED_FEASIBILITY_RESULTS.md` for results, costs, hashes, and limitations.

## Completed comparative evaluation

The frozen protocol compares the repaired joint method with full-graph GCN,
GAT, and GraphSAGE, static random pruning, canonical DropEdge, and a declared
modern UGS reimplementation. Sparse conditions use exact 70% and 90% edge
targets. Proposed architectures must also remain at or below the applicable
two-layer 64-channel GCN message-passing-MAC ceiling. Full-graph references are
reported as context and are not mislabeled as sparse-budget-matched.

The study reports test accuracy, Macro-F1, train/inference edge retention,
train/inference message-passing MACs, normalized Dirichlet energy, parameter
counts, and execution metadata. Paired accuracy comparisons use two-sided
Wilcoxon signed-rank tests with Pratt zeros and Holm correction within each
dataset/budget family. The requested ablation contains architecture-only,
sparsification-only, unrepaired joint, and connectivity-repaired joint search.

Verify that a copied or resumed dataset grid is complete without starting work:

```bash
env -u PYTHONPATH .venv/bin/run-evaluation-grid \
  --dataset Flickr \
  --part all \
  --dry-run
```

A complete grid ends with `0 pending tasks; 210 already complete`. To reproduce
a dataset from scratch, remove `--dry-run`. The launcher is restartable and
skips only seed records that already completed one locked test evaluation.

Generate the final mean±SD, Wilcoxon/Holm, effect-size, and Win/Tie/Loss tables:

```bash
env -u PYTHONPATH .venv/bin/analyze-evaluation
```

The analyzer rejects incomplete cells by default. `--allow-incomplete` is only
for explicitly labelled progress reports and cannot create a significance claim
from partial seeds.

### Final evidence and paper artifacts

- [`docs/COMPARATIVE_EVALUATION_PROTOCOL.md`](docs/COMPARATIVE_EVALUATION_PROTOCOL.md): frozen
  methods, budgets, metrics, seeds, statistical plan, and stopping rules.
- [`docs/BASELINE_PROVENANCE.md`](docs/BASELINE_PROVENANCE.md):
  DropEdge/UGS source audit, implementation adaptations, and claim boundary.
- [`docs/COMPARATIVE_EVALUATION_RESULTS.md`](docs/COMPARATIVE_EVALUATION_RESULTS.md): completed-grid
  audit, hashes, main findings, negative transfer results, and ablation summary.
- [`paper/FINAL_MANUSCRIPT.md`](paper/FINAL_MANUSCRIPT.md): authoritative editable
  manuscript; DOCX and generic A4 PDF renderings are in the same directory.
- [`paper/STATISTICAL_APPENDIX.md`](paper/STATISTICAL_APPENDIX.md): every summary,
  paired test, and Win/Tie/Loss table generated from locked records.
GASSIP and EGNAS remain published, unmatched context rather than reproduced
baselines. The supported claim is statistically significant superiority over
the six locally executed requested baselines on Flickr under the frozen 15-seed
protocol—not universal SOTA dominance.
