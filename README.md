# Evolutionary Joint GNN Search

Research code for studying derivative-free joint optimization of input-graph structure and GNN architecture. Development is phase-gated; see [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) and [`docs/RESEARCH_CONTEXT.md`](docs/RESEARCH_CONTEXT.md).

The consolidated manuscript, generic PDF/DOCX review copies, method figure,
author metadata, and final submission checklist are in
[`paper/`](paper/README.md). The manuscript preserves the evidence hierarchy:
CiteSeer is repeated confirmation, PubMed is one-outer-seed feasibility, and
GASSIP/EGNAS are published unmatched context rather than reproduced baselines.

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

## Resubmission benchmark

The frozen regrade protocol is in `docs/RESUBMISSION_PROTOCOL.md`. It adds Cora,
CiteSeer, PubMed, and Flickr; full-graph GCN/GAT/GraphSAGE; random pruning;
canonical DropEdge; a declared UGS reimplementation; the connectivity-repaired
joint method; normalized Dirichlet energy; message-passing MACs; 15 paired seeds;
Holm-corrected Wilcoxon tests; and the requested four-row component ablation.
DropEdge/UGS sources, the pinned official UGS commit, implementation adaptations,
and claim boundaries are recorded in `docs/RESUBMISSION_BASELINE_PROVENANCE.md`.

Smoke checks never read test metrics:

```bash
env -u PYTHONPATH .venv/bin/python -m \
  joint_gnn_search.experiments.resubmission_baselines \
  --config configs/resubmission/baselines.yaml \
  --dataset Cora --method ugs --retention 0.7 --smoke

env -u PYTHONPATH .venv/bin/python -m \
  joint_gnn_search.experiments.resubmission_ablation \
  --config configs/resubmission/connectivity_ablation.yaml \
  --dataset Cora --condition full_repaired_joint --retention 0.7 --smoke
```

Remove `--smoke` to execute a complete 15-seed cell. Each sparse joint-search
cell enforces both the exact edge budget and a hard message-passing-MAC ceiling
defined by the fixed two-layer GCN. Full-graph references are intentionally
reported as context rather than called sparse-budget-matched.

For long runs, use the restartable one-seed launcher. It skips only seed records
that already completed a locked test evaluation, so an interruption loses at
most one seed:

```bash
env -u PYTHONPATH .venv/bin/python -m \
  joint_gnn_search.experiments.resubmission_grid \
  --dataset Cora --part baselines
```

Use `--part ablation` after the baseline stage and `--dry-run` to inspect the
pending command list without starting work.

After all cells finish, generate the paper-ready mean±SD, paired Wilcoxon/Holm,
and Win/Tie/Loss tables with:

```bash
env -u PYTHONPATH .venv/bin/python -m \
  joint_gnn_search.experiments.analyze_resubmission
```

The analyzer rejects incomplete cells by default. `--allow-incomplete` creates
an explicitly labelled progress report and never treats partial seeds as a
significance result.
