# Frozen Phase 7 CiteSeer Confirmation

## Purpose

This is an unchanged transfer of the Phase 7 topology-aware Pareto method from
Cora to CiteSeer. Cora was used for method development, so the CiteSeer result is
the confirmation. A favorable result is not guaranteed and no CiteSeer outcome
may be used to rewrite this protocol.

## What is frozen

- Two methods: Pareto evolution and matched Pareto random sampling.
- Two retention constraints: high `[0.70, 0.95]` and wide `[0.50, 0.95]`.
- Three minimization objectives: validation cross-entropy, retained unique-edge
  ratio, and directed-message cost normalized by the full-graph two-layer GCN.
- D-011 architecture space, topology-priority score, retention-preserving swaps,
  minimum-degree repair, crossover and mutation probabilities, and compromise
  selection rule.
- 60 unique candidates per method, constraint, and outer seed; population 12;
  80 candidate epochs with patience 20; 200 final epochs with patience 50.
- Hypervolume reference `(2.5, 1.0, 10.0)` and the 12-candidate 30/120-epoch
  fidelity-rank diagnostic.

Only the dataset and seeds change. Outer seeds are `2001` through `2010`, final
retraining seeds are `2101`, `2102`, and `2103`, and the fidelity seed is `2201`.

## Confirmatory comparison

The primary comparison is the paired evolution-minus-random hypervolume
difference across the ten outer seeds, reported separately for both frozen
retention constraints with a mean and 95% interval. Predictive metrics, retained
edges, message cost, parameters, and latency are secondary trade-off outcomes.
Both constraints and all completed runs are reported regardless of direction.

The statistical unit is the outer search seed. For final predictive metrics, the
three from-scratch retrains of each selected compromise are averaged within each
outer seed before the ten-seed summary. No candidate is selected using test data.

## Budget and information boundary

The hard search budget is 2 methods × 2 constraints × 10 seeds × 60 candidates =
2,400 candidate fits. The separate fidelity study uses 24 fits. Forty compromises
freeze before 120 final retrains. Maximum work is 192,000 candidate epochs, 1,800
fidelity epochs, and 24,000 final-training epochs (217,800 total).

The public split uses training labels for weight updates, validation labels for
checkpoint/search selection, and test labels only after `pretest_selection.json`
has been written. All-node features and observed topology are allowed for the
same label-free topology scores used in Phase 7.

## Freeze and data checksums

| Artifact | SHA-256 |
|---|---|
| `configs/search/cora_resource_aware_search.yaml` | `fb8cc1e6c7eec08891e958f8ffa0e480b7c75b8b2a853781a2dcfe19df6e503e` |
| `src/joint_gnn_search/search/resource_aware.py` | `bc2ebd04d76505fa50cf5b0e50c62039b82f2e7a786eef7b9aed2e27f33dbf73` |
| `src/joint_gnn_search/sparsification/topology_aware.py` | `3692038a9dfd3c1387a2ca63f815a703ac288024e29d227abdc75f68853ad1e7` |
| `src/joint_gnn_search/experiments/cora_resource_aware_search.py` | `853e0dcf71e97efeb17eb9815fafa3ff6abbd0cb50c929d7de75268583e50d2e` |
| `configs/search/citeseer_resource_aware_confirmation.yaml` | `1cdd65f21f5745021d49000a0ce5e3bf4f6404d86c6a706880f0ed9d38a3ccb6` |

These are execution-time freeze hashes, not promises that later maintenance
commits leave file bytes unchanged. Commit `374dccf` reconstructs the exact
pre-cleanup runner hash above. A later semantics-preserving cleanup removed an
unreferenced duplicate module, reformatted the runner, and replaced temporary
dataset-loader monkey-patching with an explicit injected loader; it did not
change objectives, seeds, budgets, selection, repair, or evaluation behavior.

The CiteSeer loader additionally validates all eight raw Planetoid files against
the exact SHA-256 map in `src/joint_gnn_search/data/citeseer.py`. Its frozen graph
contract is 3,327 nodes, 3,703 features, six classes, 9,104 stored symmetric edge
entries, 4,552 unique undirected edges, no input self-loops, and split counts of
120 train, 500 validation, 1,000 test, and 1,707 unassigned nodes. The original
graph has 48 isolated nodes; minimum-degree repair preserves degree for every
originally non-isolated node but cannot invent edges for those 48 nodes.

## Commands

The smoke run performs reduced training and never evaluates the test split:

```bash
env -u PYTHONPATH .venv/bin/run-citeseer-resource-aware-confirmation \
  --config configs/search/citeseer_resource_aware_confirmation.yaml \
  --smoke
```

The full locked confirmation is:

```bash
env -u PYTHONPATH .venv/bin/run-citeseer-resource-aware-confirmation \
  --config configs/search/citeseer_resource_aware_confirmation.yaml
```

The completed outcome and its claim boundary are reported separately in
`docs/CITESEER_CONFIRMATION_RESULTS.md`; this protocol remains the pre-result
record of what was frozen.
