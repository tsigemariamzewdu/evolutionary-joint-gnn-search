# Search with a complete cost model

Fixed on 27 December 2026, before any run of this study. Script: `scripts/complete_cost_search.py`.

**Why.** The review says that the cost formula used by the search ignores input features, GAT heads, and GraphSAGE root transforms,
and that the cost ranking can reverse under a fuller count. Here the search optimizes the fuller count itself.

**Complete cost, in multiply-accumulates of one inference pass.** The audit count of `architecture_macs`
(every stored edge direction, self-loops, input features, both GraphSAGE transforms) plus the attention scores of GAT layers:
two products per node and output channel over all heads. Activations, softmax, and normalization are not counted.
The ceiling is the complete cost of the reference model, a two-layer GCN of width 64 at 70% of the edges.

**What changes.** Only the cost: in the second objective, the ceiling, and the choice of the cheapest candidate within 0.5 points
of the best validation accuracy. The search (`scripts/revision_study.py`, repaired joint search, 300 evaluations), training,
and seeds (5101 to 5115) are those of the revision study.

**Datasets.** Cora, then CiteSeer, then PubMed. A dataset is analysed only when all 15 runs exist. Unfinished datasets are named and not quoted.

**Known before this study.** All results of the revision study, including the test accuracy of its search and baselines.

**Analysis, one Holm family per dataset.** Accuracy-first candidate, paired two-sided Wilcoxon (Pratt), p < 0.05:
1. test accuracy against the same search with the original formula;
2. complete cost of the selected model against the same search with the original formula;
3. test accuracy against the tuned full GCN; 4. test accuracy against tuned random pruning.
The knee point is reported without a test. Every comparison is reported.
