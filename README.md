# Evolutionary Joint Search of Sparse Graphs and GNN Architectures

## Group 16 roster and contribution matrix

| Member | Student ID | Full-paper contribution |
|---|---|---|
| Tsigemariam Zewdu | UGR/6174/15 | Research conceptualization and coordination; joint graph–GNN search methodology; algorithm integration; experimental evaluation; manuscript drafting and final revisions |
| Nebiyou Chaine | UGR/1398/15 | Literature screening and technical extraction; benchmark and baseline analysis; experimental methodology documentation; review of comparative results |
| Dagim Abate | UGR/9640/15 | Evolutionary optimization literature synthesis; theoretical and algorithmic analysis; interpretation of optimization trade-offs; methodology and discussion contributions |
| Firaol Ayana | UGR/5016/15 | PRISMA review methodology and flow diagram; research figures and visual reporting; experimental-results presentation; manuscript organization |
| Yetmegeta Ewunetu | UGR/1582/15 | Research-gap identification; comparative analysis; interpretation of experimental results and limitations; manuscript editing and quality review |

Research code for derivative-free joint optimization of input-graph structure
and GNN architecture. The project is phase-gated; see
[`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md),
[`docs/RESEARCH_CONTEXT.md`](docs/RESEARCH_CONTEXT.md), and the frozen
[`comparative evaluation protocol`](docs/COMPARATIVE_EVALUATION_PROTOCOL.md).

## Correction, 26 December 2026: Flickr results superseded

All original Flickr runs used row-normalized features, which shrank the inputs so
much that the models barely trained. UGS then predicted one class for every node,
so the reported Flickr win over UGS was not valid and is withdrawn. All 240 Flickr
runs were repeated with raw features and otherwise unchanged settings (commit
`e691b9bb6894860cc2aac640b953d003ec2c99cb`, whose files are identical to
the local commit `0f25c0f` named in the run manifests).

With the corrected Flickr runs, the 48 Holm-corrected comparisons give 1 win, 14
ties, and 33 losses. The single win is over our own UGS implementation on CiteSeer
at 70% retention. The original numbers below, and the Flickr superiority statements
in `docs/COMPARATIVE_EVALUATION_RESULTS.md` and `docs/PHASE_2_REVISION_RESULTS.md`,
are kept only as a record of the frozen submission.

## Current status: four-dataset study and full paper complete

The cosine-backbone Pareto study is complete on Cora, CiteSeer, PubMed, and
Flickr. Its 22 search cells contain 330 locked outcomes using 15 paired seeds.
The strict analysis combines them with 36 frozen strong-baseline cells (540
outcomes), for 870 locked outcomes in total. The proposed method uses a
cosine-only maximum spanning forest, NSGA-II over validation error and the exact
analytical MAC equation, and an optional ACO edge-guidance ablation.

Across 48 Holm-corrected comparisons, the result is 2 wins, 19 ties, and 27
losses. The two significant wins are over UGS at 70% retention on CiteSeer and
Flickr. There is no significant win over full GCN, GAT, GraphSAGE, random
pruning, or DropEdge. Repair prevents every additional isolated node, but does
not significantly improve accuracy over unrepaired joint search. At Flickr's
feasible 80% sparsity boundary, GA+ACO is numerically higher than GA but the
paired result is nonsignificant (`p=0.276855`). The repository therefore makes
no universal SOTA or significant ACO-advantage claim.

The frozen protocol is in
[`docs/PHASE_2_REVISION_PROTOCOL.md`](docs/PHASE_2_REVISION_PROTOCOL.md), final
evidence is summarized in
[`docs/PHASE_2_REVISION_RESULTS.md`](docs/PHASE_2_REVISION_RESULTS.md), and the
submission paper package is documented in [`paper/README.md`](paper/README.md).

## From-scratch optimization implementation

The project does not depend on DEAP, NiaPy, PySwarms, pymoo, or another
metaheuristic framework. The optimization machinery is implemented directly in
the repository:

- NSGA-II nondominated sorting, crowding distance, tournaments, and
  environmental selection: [`search/resource_aware.py`](src/joint_gnn_search/search/resource_aware.py).
- Deterministic Kruskal cosine maximum-spanning-forest construction and exact
  connectivity repair: [`sparsification/topology_aware.py`](src/joint_gnn_search/sparsification/topology_aware.py).
- ACO pheromone initialization, proposal weighting, evaporation,
  Pareto-survivor reinforcement, and bounded updates:
  [`search/revision_guide.py`](src/joint_gnn_search/search/revision_guide.py).
- Architecture encoding, uniform crossover, mutation, and legality repair:
  [`search/architecture.py`](src/joint_gnn_search/search/architecture.py).

## Frozen public evidence and provenance

- Final paper: [`Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf`](paper/Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf).
- Strict 22-cell analysis: [`analysis.json`](results/phase2_revision_analysis/20261220T115912Z/analysis.json)
  and [`tables.md`](results/phase2_revision_analysis/20261220T115912Z/tables.md).
- All 870 compact seed-level outcomes:
  [`per_seed_outcomes.jsonl`](results/frozen_submission_20261220/per_seed_outcomes.jsonl).
- Self-contained supporting archive:
  [`GROUP16_SUPPORTING_RESULTS_2026-12-20.zip`](paper/GROUP16_SUPPORTING_RESULTS_2026-12-20.zip).
- Frozen experiment implementation:
  [`b1e39023b192d020d40f10d10d69f8f1afc10e4a`](https://github.com/tsigemariamzewdu/evolutionary-joint-gnn-search/commit/b1e39023b192d020d40f10d10d69f8f1afc10e4a),
  protected by tag `experiment-b1e3902`.
- The cleaned public submission is identified by tag `v1.0-submission`.

The full raw result trees, downloaded datasets, transfer archives, and model
checkpoints remain excluded. They are not needed to audit the reported tables,
paired tests, cost summaries, or convergence curves.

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
including 15 paired standard-GA and GA+ACO searches at 20% retention. The
restartable runner now reports zero pending tasks. Recreate the strict final
analysis with:

```bash
env -u PYTHONPATH .venv/bin/analyze-phase2-revision
```

The protected forest makes 90% sparsity infeasible on all four approved
datasets; Flickr at 80% sparsity is the only feasible point in the requested
80%--90% interval. The paper reports this mathematical boundary rather than
weakening the connectivity guarantee or inventing edges.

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

- [`docs/PHASE_2_REVISION_PROTOCOL.md`](docs/PHASE_2_REVISION_PROTOCOL.md):
  frozen cosine-forest, protocol-MAC, Pareto, and ACO study design.
- [`docs/PHASE_2_REVISION_RESULTS.md`](docs/PHASE_2_REVISION_RESULTS.md): final
  completeness audit, findings, hashes, and bounded claim statement.
- [`docs/BASELINE_PROVENANCE.md`](docs/BASELINE_PROVENANCE.md): DropEdge/UGS
  source audit, implementation adaptations, and claim boundary.
- [`paper/Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf`](paper/Evolutionary_Joint_Search_of_Sparse_Graphs_and_GNN_Architectures.pdf):
  canonical final paper.
- [`paper/STATISTICAL_APPENDIX.md`](paper/STATISTICAL_APPENDIX.md): complete
  summary and paired-test tables generated from locked records.
- [`results/frozen_submission_20261220/per_seed_outcomes.jsonl`](results/frozen_submission_20261220/per_seed_outcomes.jsonl):
  all 870 compact locked outcomes.

GASSIP and EGNAS remain published, unmatched context rather than reproduced
baselines. The supported positive comparisons are limited to the evaluated
local UGS implementation at 70% retention on CiteSeer and Flickr. The overall
record is 2 wins, 19 ties, and 27 losses; the repository does not claim
universal SOTA performance or a significant ACO advantage.
