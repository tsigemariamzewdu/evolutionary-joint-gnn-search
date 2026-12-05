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
