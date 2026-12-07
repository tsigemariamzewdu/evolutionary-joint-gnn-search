# Phase 4 Summary — Architecture-Only Search

## Purpose and status

Phase 4 tests the evolutionary machinery while the input graph remains the full,
unchanged Cora graph. It compares evolutionary architecture search with uniform
random search under the same D-011 architecture space, candidate-training
fidelity, validation information, hardware, outer seeds, and budget.

The reportable run completed all six searches, 240 candidate fits, and 18 locked
final retrains on 2026-12-06. An earlier concurrent attempt is retained but
invalidated in INC-20261206-001 and contributes no reported result.

## Matched search protocol

- Methods: evolutionary search and uniform random search.
- Outer search seeds: 401, 402, and 403.
- Budget: exactly 40 unique architectures per method/seed.
- Candidate fidelity: at most 60 epochs, patience 15.
- Candidate fitness: minimum validation cross-entropy; lower is better.
- Test access during search: none.
- Full architecture space: the 2,025 legal D-011 specifications.
- Final evaluation: each of the six frozen winners was retrained from scratch with
  seeds 501, 502, and 503 under the 200-epoch/patience-50 protocol, followed by one
  locked test evaluation per retrain.

Evolution used population 10, two elites, tournament size 3, uniform crossover
probability 0.8, per-gene mutation probability 0.2 with at least one mutation,
deterministic repair, duplicate rejection, and evaluation caching. Random search
sampled 40 unique architectures uniformly without replacement.

Candidate initialization was a deterministic function of the outer seed and
architecture encoding. Thus, if both methods evaluated the same architecture in
the same outer seed, they received the same weight initialization.

## Selected architectures

| Method | Outer seed | Selected operators | Width | Dropout | Residual | Candidate validation loss | Parameters | Edge messages |
|---|---:|---|---:|---:|---|---:|---:|---:|
| Evolution | 401 | SAGE → GCN → GCN | 32 | 0.0 | No | 0.6629 | 93,031 | 37,084 |
| Evolution | 402 | GCN → GAT → GCN | 64 | 0.5 | Yes | 0.6162 | 96,519 | 79,584 |
| Evolution | 403 | GAT → GAT → SAGE | 64 | 0.3 | Yes | 0.5993 | 97,095 | 116,668 |
| Random | 401 | GCN → SAGE → GCN | 64 | 0.5 | No | 0.6413 | 100,487 | 37,084 |
| Random | 402 | SAGE → SAGE → GAT | 64 | 0.5 | Yes | 0.6721 | 192,213 | 34,376 |
| Random | 403 | GAT → GAT → SAGE | 64 | 0.5 | Yes | 0.6435 | 97,095 | 116,668 |

All six selected architectures were frozen in `pretest_selection.json` before any
final test evaluation. Its SHA-256 is
`3fda50cc2f319925c1a121c2774f44cdd8adf70b2afc94ff4f41989770913b0e`.

## Candidate-stage search results

Across the three outer seeds:

| Method | Best candidate validation loss | Candidate epochs/run | Search seconds/run |
|---|---:|---:|---:|
| Evolution | 0.6261 ± 0.0329 | 1,927.7 ± 194.5 | 116.79 ± 26.50 |
| Random | 0.6523 ± 0.0172 | 1,886.7 ± 38.6 | 121.29 ± 10.13 |

The paired evolution-minus-random best-fitness difference was −0.0262, with a 95%
t interval of [−0.1299, 0.0776]. Evolution found a lower mean candidate-stage
validation loss, but three outer seeds do not establish a reliable difference.

Evolution proposed nine duplicates/cache hits in total and performed 46 repair
operations. No duplicate consumed the 40-unique-candidate budget, no candidate
failed, and every generation preserved its recorded elites. Random search had no
duplicates because it sampled without replacement.

Candidate evaluations were budget-matched, but early stopping produced different
epoch totals. Across both methods, 11,443 of the maximum 14,400 candidate epochs
were consumed. Candidate-training wall time was 700.14 seconds and total search-run
wall time was 714.25 seconds.

## Locked final results

The primary statistical unit is the outer search seed. For each selected winner,
the three final retrains are first averaged; means, sample SDs, and t intervals are
then computed over the three outer-seed values.

| Method | Test accuracy | Test macro-F1 | Validation accuracy | Parameters |
|---|---:|---:|---:|---:|
| Evolution | 0.7966 ± 0.0155 | 0.7856 ± 0.0153 | 0.7907 ± 0.0117 | 95,548 ± 2,199 |
| Random | 0.7997 ± 0.0102 | 0.7897 ± 0.0108 | 0.7913 ± 0.0087 | 129,932 ± 53,964 |

The paired evolution-minus-random test-accuracy difference was −0.0031 with a 95%
t interval of [−0.0563, 0.0501]. The macro-F1 difference was −0.0041 with interval
[−0.0640, 0.0559]. These wide intervals include zero, so the correct conclusion is
that Phase 4 found no reliable predictive advantage for either search method at
this budget.

Evolution's selected architectures had fewer parameters on average, but parameter
count was not part of fitness. This is an incidental observation, not evidence
that evolution optimized deployment cost.

## Cost and audit

- Candidate evaluations: 240/240; 120 per method.
- Candidate failures: 0.
- Final retrains: 18/18.
- Locked test evaluations: 18, exactly one per final retrain.
- Test evaluations during search: 0.
- Candidate epochs: 11,443.
- Final retraining epochs: 1,688.
- Candidate-training wall time: 700.14 seconds.
- Final-training wall time: 125.68 seconds.
- End-to-end experiment wall time: 1,113.70 seconds (18.56 minutes).
- Peak process RSS: 533,124 KiB (approximately 521 MiB).
- Result size: approximately 11 MiB.
- Manifest SHA-256:
  `0fe0e2d5fa21ef2f736d85dcc1450fa1a0afd7c66aaad68d3549e389c0bb46d1`.
- Artifact-set SHA-256:
  `40207cd36b86395a43e9fc41492eebd5635c21b1ddb68c0de65b4fd380022ce8`.

Reportable artifact:
`results/architecture_search/cora_architecture_search_20261206T084656Z`.

## Acceptance and limitations

Phase 4 now has tests and artifacts for chromosome validity, repair, crossover,
mutation, elitism, deterministic seeded behavior, duplicate handling, caching,
population diversity, hard budget termination, matched random search, test
isolation, end-to-end smoke execution, full repeated searches, and locked final
evaluation.

Important limitations are the small three-seed outer sample, evaluation of only
40/2,025 architectures per run, low-fidelity candidate training, validation-loss
fitness only, one small transductive graph, and unmatched candidate epoch totals
caused by early stopping despite matched candidate counts. Phase 4 changes no graph
edges and therefore does not demonstrate graph optimization or joint optimization.
