# Phase 2 Summary — Reference Graph Sparsification

## Purpose and status

Phase 2 tests graph operations independently of architecture search. It keeps the
approved Phase 1 two-layer GCN fixed and changes only the input-edge set. The
protocol was frozen in D-010 before locked test access. The full run completed all
36 graph conditions and 180 model fits on 2026-12-05 without a failed condition.

This is reference evidence on Cora, not a claim that any method is generally
superior, scalable, or suitable as the final graph representation.

## Protocol in plain language

- Start from 5,278 unique undirected Cora edges.
- Compare the full graph with random retention, cosine similarity of endpoint
  features, and Jaccard similarity of endpoint neighborhoods.
- Retain 90%, 75%, 50%, 25%, or 10% of unique edges. Half-edge counts are rounded
  to the nearest integer with halves rounded up.
- Preserve an edge as a complete undirected pair, stored once in each direction.
- Add no input self-loops and perform no connectivity repair.
- Use five graph seeds for random retention and all five Phase 1 model seeds.
- Use all-node features or topology only for unsupervised transductive scoring;
  never pass labels or split masks to a sparsifier.
- Select model checkpoints by validation loss, then evaluate each frozen model on
  the locked test split exactly once.

For random retention, the primary uncertainty calculation first averages over
the five graph seeds within each model seed, then summarizes the five model-seed
marginal means. This avoids treating the 25 factorial runs as 25 independent
model replicates. Graph-seed marginal variation is retained separately in the
manifest.

## Predictive results

Values are mean ± sample standard deviation over the five model-seed marginal
means. Random conditions are first averaged over their five graph seeds.

| Method | Retained | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Full graph | 100% | 0.7916 ± 0.0043 | 0.8132 ± 0.0061 | 0.8019 ± 0.0065 |
| Random | 90% | 0.7863 ± 0.0031 | 0.8020 ± 0.0053 | 0.7913 ± 0.0053 |
| Cosine | 90% | 0.7568 ± 0.0058 | 0.7940 ± 0.0086 | 0.7838 ± 0.0080 |
| Jaccard | 90% | 0.7892 ± 0.0059 | 0.7768 ± 0.0050 | 0.7640 ± 0.0049 |
| Random | 75% | 0.7708 ± 0.0026 | 0.7862 ± 0.0014 | 0.7741 ± 0.0018 |
| Cosine | 75% | 0.7492 ± 0.0046 | 0.7618 ± 0.0087 | 0.7474 ± 0.0073 |
| Jaccard | 75% | 0.7832 ± 0.0063 | 0.7628 ± 0.0033 | 0.7507 ± 0.0034 |
| Random | 50% | 0.7270 ± 0.0047 | 0.7472 ± 0.0025 | 0.7354 ± 0.0020 |
| Cosine | 50% | 0.6988 ± 0.0079 | 0.7382 ± 0.0047 | 0.7241 ± 0.0063 |
| Jaccard | 50% | 0.6928 ± 0.0151 | 0.7138 ± 0.0068 | 0.7034 ± 0.0075 |
| Random | 25% | 0.6660 ± 0.0103 | 0.6822 ± 0.0071 | 0.6671 ± 0.0065 |
| Cosine | 25% | 0.6508 ± 0.0084 | 0.6670 ± 0.0067 | 0.6489 ± 0.0080 |
| Jaccard | 25% | 0.6568 ± 0.0111 | 0.6682 ± 0.0123 | 0.6553 ± 0.0121 |
| Random | 10% | 0.5930 ± 0.0239 | 0.6160 ± 0.0104 | 0.5993 ± 0.0083 |
| Cosine | 10% | 0.5752 ± 0.0222 | 0.5972 ± 0.0126 | 0.5798 ± 0.0101 |
| Jaccard | 10% | 0.6096 ± 0.0163 | 0.6234 ± 0.0162 | 0.6030 ± 0.0142 |

The 90%-random condition had the smallest observed test-accuracy reduction from
the full graph: −0.0112, with a paired 95% t interval of [−0.0153, −0.0072]. All
other predeclared sparse conditions had larger observed reductions. These
intervals describe five paired model seeds and are not corrected hypothesis tests.

## Structural results

Random values are means over five graph seeds. Cosine and Jaccard graphs are
deterministic. Components include isolated nodes.

| Method | Retained | Unique edges | Isolated nodes | Components | Largest component |
|---|---:|---:|---:|---:|---:|
| Full graph | 100% | 5,278 | 0 | 78 | 2,485 |
| Random | 90% | 4,750 | 56.4 | 137.6 | 2,407.8 |
| Cosine | 90% | 4,750 | 69 | 159 | 2,384 |
| Jaccard | 90% | 4,750 | 137 | 222 | 2,329 |
| Random | 75% | 3,959 | 175.4 | 269.4 | 2,254.6 |
| Cosine | 75% | 3,959 | 175 | 292 | 2,181 |
| Jaccard | 75% | 3,959 | 504 | 591 | 1,918 |
| Random | 50% | 2,639 | 505.8 | 650.2 | 1,766.6 |
| Cosine | 50% | 2,639 | 529 | 738 | 1,524 |
| Jaccard | 50% | 2,639 | 1,239 | 1,337 | 867 |
| Random | 25% | 1,320 | 1,170.2 | 1,449.6 | 613.4 |
| Cosine | 25% | 1,320 | 1,207 | 1,564 | 85 |
| Jaccard | 25% | 1,320 | 1,554 | 1,832 | 24 |
| Random | 10% | 528 | 1,901.6 | 2,182.6 | 33.0 |
| Cosine | 10% | 528 | 1,904 | 2,207 | 10 |
| Jaccard | 10% | 528 | 2,109 | 2,310 | 10 |

All three methods fragment the graph as retention falls. Jaccard retention
produced the most isolated nodes at every nontrivial level in this run. This is
consistent with concentrating retained edges among nodes with overlapping
neighborhoods, but Phase 2 does not establish a general causal explanation.

## Cost and audit

- Completed graph conditions: 36/36.
- Completed model fits: 180/180.
- Maximum configured epochs: 36,000; early stopping remained available.
- Total model-training wall time: 428.48 seconds.
- End-to-end experiment wall time: 456.24 seconds (7.60 minutes).
- Peak process resident memory: 609,912 KiB (approximately 596 MiB).
- Result size: approximately 12 MiB across 218 JSON files.
- Test evaluations: exactly one per trained model; zero test metrics in any
  training history or selection input.
- Base Git revision: `d70080e7d2c3ea7e93376c53e986bbb2bba34c03`, with the
  Phase 2 dirty state captured in the manifest.
- Artifact path:
  `results/sparsification/cora_reference_sparsification_20261205T142319Z`.
- Artifact-set SHA-256:
  `c63e3cbb0b6a386f5fae005ca5a92fee48c4dff6a6f37d0ab67e430b2b8c0a8b`.

## Acceptance and limitations

Phase 2 now has tested symmetry, exact retention rounding, deterministic tie
handling, duplicate prevention, explicit self-loop behavior, at least five
stochastic graph seeds, identical retention levels, a declared transductive
information boundary, repeated predictive results, structural outcomes, runtime,
memory, and uncertainty.

Limitations remain: this is one small transductive citation graph, one fixed GCN,
three simple reference methods, and no connectivity-preserving comparator. The
test grid was locked, but its outcomes must not be used to tune later search
spaces. No large-scale, robustness, novelty, or superiority claim follows from
these observations.
