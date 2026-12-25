# Journal revision protocol

**Status: PROPOSED, 25 December 2026. Not frozen.** No final test run may start
until the audit is reviewed and the open decisions in section 9 are settled.

This is a follow-up to the frozen submission `v1.0-submission` (`a5a6444`).
Frozen results are not deleted, overwritten, or reinterpreted. Experiment
implementation of record for the submission: `experiment-b1e3902`.

## 1. Question and success criterion

At the same edge budget and the same measured inference budget, is the revised
method more accurate than tuned, published graph sparsifiers, while preserving
every original connected component?

A positive result is either:

- higher test accuracy than a valid baseline at a matched budget, paired seeds,
  Holm-adjusted p < 0.05; or
- a superior accuracy-latency-memory front under the analysis declared here.

Claims name the methods, datasets, and budgets tested. A positive result is the
target, not an assumption. Ties and losses are reported.

## 2. Disclosure of earlier test access

- Test outcomes for seeds 3101-3115 were seen in the frozen submission.
- Saved test outcomes were viewed again while planning this revision. They
  showed graph-only search ahead of random pruning on CiteSeer at 70% retention,
  and joint search behind random pruning and DropEdge at 90%.
- These observations influenced the proposed retention levels. They are
  hypotheses, not evidence, and need confirmation on unseen data.
- One Phase 1 UGS Flickr run (seed 3101) was repeated outside the results folder
  to verify a crash fix, which evaluated the test set once more.
- Development runs in this revision overwrite test labels before training.

## 3. Data

| Dataset | Features | Split |
|---|---|---|
| Cora, CiteSeer, PubMed | Row-normalized, unchanged | Public |
| Flickr | **Raw published features** (`normalize_features: false`) | Official |
| Chameleon, Roman-Empire | To be declared before use | Official masks |
| ogbn-arxiv | To be declared before use | Official, if runtime allows |

Raw Flickr features are fixed in advance, following the PyTorch Geometric
GraphSAINT example. They are not chosen by test performance. All 240 earlier
Flickr outcomes used row normalization and are invalid for new claims.

## 4. Baselines

Full GCN, GAT, and GraphSAGE; random pruning; DropEdge; official UGS; DSpar;
effective resistance; TEDDY; SGS-GNN where it can be run. GASSIP and AdaGLT only
if authoritative code is available.

- Every trainable baseline gets the same declared validation-only budget,
  initially 40 configurations: width, learning rate, weight decay, dropout,
  depth, and method-specific pruning parameters.
- Same split, features, seeds, and edge budget for every method.
- Ports to the current stack are labelled as ports and list every change.
- Methods that also prune weights or distil are reported edge-only and in full.
- DropEdge uses the full graph at inference and is marked accordingly.

## 5. Revised method

1. Start from the strongest validation-tuned backbone.
2. Stage 1: graph-only search. The spanning forest is protected; optional edges
   start from a simple sparsifier and evolve by swaps.
3. Stage 2: local architecture refinement around the best sparse graph.
4. Proposed budget: 150 + 150 evaluations, after a smaller pilot succeeds.

Controls with the same budget: the starting graph without evolution, random
search, and graph-only search. Evolution is credited only if it beats them.

**Budgets.** Every comparison fixes both retained edges and an inference-latency
cap. Message passing is only about 2-4% of operator-aware MACs in the frozen
selected citation-graph models, so a latency cap alone would not test
sparsification.

## 6. Forest ablation

Maximum-cosine, random, minimum-cosine, edge-betweenness, and, if feasible,
effective-resistance forests, with identical edge budget, architecture,
candidate budget, seeds, and training.

## 7. Measurement

All timing on one Mac (M4 Pro, 14 cores, 48 GB), CPU, with no other experiment
running. Record versions, threads, peak memory, training and search time,
latency after warm-up, evaluations, epochs, retained edges, and both MAC counts.
Accuracy runs may be parallel; timing runs may not. Existing parallel Flickr
timings are not used.

New outcomes go under `results/journal_revision/`. The older grid runners skip
seeds that already have a result, so reusing an old output folder would silently
keep invalid Flickr runs.

## 8. Statistics

15 paired seeds. Primary comparisons: revised method against official UGS,
DSpar, tuned random pruning, and tuned DropEdge. Paired two-sided Wilcoxon
signed-rank, Pratt zeros, Holm correction within each declared family, p < 0.05,
rank-biserial effect size, mean and sample SD, and a confidence interval for the
accuracy difference. "Not significant" is a tie, not equivalence. No dataset,
seed, or comparator is removed for being unfavourable.

## 9. Open decisions

| Decision | Options | Proposal |
|---|---|---|
| Selection rule | Cheapest within 0.5 points of the best validation accuracy; or most accurate under a latency cap | Latency cap primary, 0.5-point rule secondary |
| Retention | 90% primary and 70% secondary; or add a level near each connectivity limit | Add the near-limit level |
| Confirmation | Seeds 3101-3115 on seen splits; or an unseen split or dataset | Unseen dataset, with 3101-3115 kept for continuity |
| Target | Sparsifiers only, or full-graph models too | Ask Dr. Beakal |
| Deadline | Unknown | Ask Dr. Beakal |

Connectivity limits (lowest retention that can keep every component): Cora
49.8%, CiteSeer 63.5%, PubMed 44.5%, Flickr 19.8%.

## 10. Order

Audit and review; baseline tuning; small Cora pilot; go/no-go; freeze; Flickr
baselines; revised method; forest ablation; new datasets; locked analysis;
manuscript.
