# Evolutionary Joint GNN Search

Research code for studying derivative-free joint optimization of input-graph structure and GNN architecture. Development is phase-gated; see [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) and [`docs/RESEARCH_CONTEXT.md`](docs/RESEARCH_CONTEXT.md).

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
