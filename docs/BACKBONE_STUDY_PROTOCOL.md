# Stronger backbones and official-style DSpar: rules fixed before any of its runs

Written 27 December 2026. It answers experiment 6 of the pre-submission review (GCNII, APPNP, GATv2)
and part of experiment 1 (DSpar). Question: does the advantage of the trained protected forest,
found with one GCN in the locked final test, also appear with stronger models?

## Method

- Cora, CiteSeer, PubMed; public splits; 15 new paired seeds, 6101-6115; tuning seed 6001.
- Backbones, in this order: two-layer GCN, APPNP, two-layer GATv2, eight-layer GCNII.
- Each backbone is tuned once per dataset on the **full** graph with 24 validation trials (200 epochs,
  patience 50), so that no pruning rule is favoured. All rules then use that setting (500 epochs,
  patience 100; checkpoint by validation loss).
- Kept edges: 50% on Cora and PubMed, 65% on CiteSeer, as in the locked final test. Every pruned graph of
  a dataset has the same number of edges.
- Rules: full graph (reference); **trained forest with trained fill**, whose scores come from the same
  backbone trained on the full graph with training labels; random forest with random fill; cosine
  forest with cosine fill; random; DSpar.
- DSpar follows Algorithm 1 of the authors' code (commit 4b71f37): directed edges drawn with replacement
  in proportion to 1/d_i + 1/d_j, with importance weights count / (draws x probability), summed over both
  directions. Sampling stops at the shared number of undirected edges instead of the authors' epsilon, which
  is defined only for their datasets. GATv2 takes no edge weights and uses the same edges unweighted.
- The test set is read once per frozen final model. No score is printed while runs are unfinished.

## Statistics and reporting

One Holm family of 12 per backbone: trained forest against the four other pruning rules on three
datasets. Paired two-sided Wilcoxon (Pratt zeros), p < 0.05. The full graph is reported as a mean,
without a claim. A backbone is analysed only when all three datasets are finished; every comparison of a
finished backbone is reported, whatever the result. Unfinished backbones are named, and none of
their scores are quoted.

## Known limits

The trained forest is not part of the evolutionary search. Test scores of related rules on these datasets
had been seen in the final test. The trained forest needs one extra full-graph training. Runs are on one
Apple M4 Pro (CPU), at the same time as other runs, so no times are reported.
