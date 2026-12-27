# Flickr: baselines tuned with the same budget as the search

Fixed on 27 December 2026, before any run of this study. Script: `scripts/flickr_equal_tuning.py`.

**Why.** In the main study each search evaluated 40 candidates, while the baselines used fixed settings.
The revision study removed this imbalance with 300 trials per method, but not on Flickr, where that takes days.
Here every baseline gets 40 trials, the budget that our Flickr search had.

**Known before this study.** The main-study test results of our method and of the fixed-setting baselines on Flickr.
Our method's 15 results are reused unchanged. Nothing of our method is retuned or rerun.

**Baselines.** Full GCN, full GAT, full GraphSAGE, random pruning, and DropEdge.
Our UGS version is left out because one run takes about ten minutes. It keeps its fixed settings and this is stated.

**Tuning.** 40 random configurations per baseline over depth, width, dropout, residual connections, learning rate, and weight decay,
under the cost ceiling of the search. They are the first 40 draws of the revision study's own generator (tuning seed 5001).
Each trial trains for at most 60 epochs with patience 15, as each search candidate did.
The best validation accuracy wins; ties go to the lower validation loss. Test labels are not read.

**Final runs.** Seeds 3101 to 3115, the seeds of the main study, at most 200 epochs with patience 50. One test read per run.
Pruned graphs keep 70% of the edges. Raw Flickr features, as in the corrected main study.

**Analysis.** Our repaired joint search at 70% (main study, 15 seeds) against each tuned baseline:
paired two-sided Wilcoxon test (Pratt), Holm correction over the five comparisons, p < 0.05.
Every comparison is reported. No score is shown until all 75 final runs exist. Run times are not reported.

**Limits.** One pruned graph per method is used for tuning. 40 trials are few.
The baselines also tune learning rate and weight decay, which the search keeps fixed.
