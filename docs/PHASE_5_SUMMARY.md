# Phase 5 Implementation Summary — Graph-Only Search

## Current status

Phase 5 is complete. The implementation, no-test smoke verification, 480-candidate
matched search, frozen selection, and 36 locked final evaluations all completed on
2026-12-06.

## Question and controlled boundary

Phase 5 asks whether evolution improves graph-only search relative to random
sampling, and how the graph representation affects expressivity and cost. The
approved Phase 1 two-layer GCN remains fixed, so architecture differences cannot
explain the results. Training labels fit weights, validation loss selects graph
candidates, and test labels are unavailable until all winners are frozen.

Graph construction uses the observed undirected topology. Compact cosine scoring
uses all row-normalized node features and Jaccard/degree scoring uses the full
observed topology. This is declared transductive, label-free preprocessing.

## Representations

### Direct mask

One Boolean gene controls each canonical unique observed undirected edge. Decoding
adds or removes both stored directions together, excludes input self-loops, and
cannot split an undirected pair. Uniform crossover acts per edge and mutation
flips each edge with probability 0.01, with at least one flip.

This representation can express any subset of observed edges but contains
thousands of genes on Cora. It is a transparent reference, not a scalable claim.

### Compact score and retention

Four genes define three nonnegative mixture weights and a retention ratio in
[0.1, 0.9]. Weights are deterministically projected onto the simplex. The score
components are:

- cosine similarity of endpoint features;
- Jaccard similarity of open neighborhoods;
- normalized endpoint-degree sum as structural importance.

Each component is min-max normalized to [0, 1]; a constant component becomes
zero. The highest combined-score edges are retained, with canonical edge order
breaking ties. This chromosome is interpretable and small but cannot express all
direct masks.

## Matched protocol

- Representations: direct and compact.
- Methods within each representation: evolution and random search.
- Outer seeds: 601, 602, and 603.
- Unique-candidate budget: 40 per representation/method/seed; 480 total.
- Evolution: population 10, two elites, tournament size 3, crossover 0.8.
- Candidate training: at most 60 epochs, patience 15.
- Sole fitness: minimum validation cross-entropy.
- Frozen winners: 12.
- Final retraining: seeds 701, 702, and 703, at most 200 epochs/patience 50.
- Locked test evaluations: 36, exactly one per final retrain.

Connectivity is not repaired. Isolated nodes, connected components, degree
statistics, and realized retention are measured. This matches Phase 2 conventions
and avoids silently adding edges after selection.

Candidate counts are matched within and across representations, but direct and
compact encodings have unequal dimensionality and expressivity. Their raw results
therefore describe a representation comparison, not a perfectly capacity-matched
causal contrast.

## Verification evidence

The test suite contains 48 passing tests. Phase 5 tests cover direct-mask symmetry
and dimension, compact simplex repair, retention bounds, deterministic score ties,
exact decoded edge counts, deterministic seeded searches, unique hard budgets,
and elite preservation.

The smoke artifact is
`results/graph_search/cora_graph_representation_search_smoke_20261206T093315Z`.
It completed 32/32 candidates across all four representation/method combinations,
with zero failures and zero test evaluations. Smoke results are operational
evidence only because training was limited to two epochs.

## Full search results

| Representation | Method | Best validation loss | Retained-edge ratio |
|---|---|---:|---:|
| Direct | Evolution | 1.2934 ± 0.0107 | 0.7563 ± 0.0862 |
| Direct | Random | 1.3025 ± 0.0045 | 0.7511 ± 0.0824 |
| Compact | Evolution | 1.3078 ± 0.0041 | 0.7633 ± 0.1512 |
| Compact | Random | 1.3096 ± 0.0104 | 0.7650 ± 0.0600 |

Evolution found lower observed mean candidate validation loss in both
representations. The paired evolution-minus-random difference was −0.0090 for
direct masks, with 95% t interval [−0.0411, 0.0231], and −0.0018 for compact
chromosomes, with interval [−0.0352, 0.0317]. Neither interval excludes zero.

## Locked final results

The statistical unit is the outer search seed. Three final retrains are averaged
within each outer seed before the three-seed mean, sample SD, and t interval are
computed.

| Representation | Method | Test accuracy | Test macro-F1 | Retained-edge ratio |
|---|---|---:|---:|---:|
| Direct | Evolution | 0.7954 ± 0.0124 | 0.7857 ± 0.0113 | 0.7563 ± 0.0862 |
| Direct | Random | 0.7871 ± 0.0146 | 0.7756 ± 0.0133 | 0.7511 ± 0.0824 |
| Compact | Evolution | 0.7708 ± 0.0175 | 0.7571 ± 0.0192 | 0.7633 ± 0.1512 |
| Compact | Random | 0.7714 ± 0.0047 | 0.7617 ± 0.0050 | 0.7650 ± 0.0600 |

For direct masks, evolution's observed accuracy difference over random was
+0.0083, with 95% interval [−0.0543, 0.0710]; macro-F1 difference was +0.0101,
with interval [−0.0455, 0.0657]. For compact chromosomes, accuracy difference was
−0.0007, interval [−0.0338, 0.0325], and macro-F1 difference was −0.0046,
interval [−0.0404, 0.0313].

The direct-mask GA therefore showed a promising positive mean difference but no
reliable advantage at three outer seeds. Compact GA showed no advantage. The
correct Phase 5 conclusion is inconclusive rather than a claim of GA superiority.

## Cost and audit

- Candidate evaluations: 480/480; all unique within their run.
- Candidate failures: 0.
- Candidate test evaluations: 0.
- Final retrains and locked test evaluations: 36/36.
- Candidate epochs: 28,800; final epochs: 7,200.
- Candidate-training time: 310.44 seconds.
- Final-training time: 83.87 seconds.
- End-to-end wall time: 682.57 seconds (11.38 minutes).
- Peak RSS: 584,128 KiB (approximately 570 MiB).
- Artifact size: approximately 100 MiB.
- Pre-test SHA-256:
  `3e9ce0221d3de78f3945fc7fff13b835b48f3fe6e93e746492da6727555d4bd9`.

Reportable artifact:
`results/graph_search/cora_graph_representation_search_20261206T093046Z`.

## Acceptance and limitations

Phase 5 satisfies its correctness, matched-budget, repeated-seed, information
boundary, structural reporting, cost reporting, and locked-evaluation criteria.
Direct and compact representations remain unequal in dimensionality and
expressivity; comparisons across them are descriptive. Three seeds produce wide
intervals, all candidates reached their epoch caps, and one small transductive
graph cannot establish novelty or scalability.
