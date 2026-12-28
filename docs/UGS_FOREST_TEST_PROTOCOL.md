# Trained forest against official UGS: rules fixed before any run

Written 28 December 2026. Script: `scripts/ugs_forest_test.py`. Status: prepared, not started.

**Question.** At a matched number of kept edges, is the trained forest more accurate than official UGS?

**Data and budget.** Cora 50%, CiteSeer 65%, PubMed 50% of the edges for the forest: the levels of the first forest test.
UGS removes 5% per round, so it runs 13, 8, and 13 rounds (about 51.3%, 66.3%, and 51.3%). It therefore keeps slightly more edges than the forest.
Self-loops in the official CiteSeer file are not counted as edges.

**Methods.**
- *Forest:* the trained forest with the GCN settings of the first forest test (width 512), unchanged.
- *UGS, edges only:* the official training loops and pruning rules (commit 4f1b08b, edge-list port, README settings, width 512), without weight pruning.
- *UGS, official:* the same with the official 20% weight pruning per round.
- *UGS edges, our GCN:* the edges kept by the edges-only run, in the same GCN and training procedure as the forest.
  This isolates which edges are kept. One-directional edges are used as UGS leaves them.

**Runs.** 15 paired seeds, 6101-6115, not used before. Validation nodes choose the epoch. The test labels are read once per final model.

**Statistics.** Paired two-sided Wilcoxon test (Pratt), one Holm family of all 9 comparisons, p < 0.05, mean difference with a 95% bootstrap interval.
All 9 are reported whatever the outcome. "Not significant" is a tie. No score is shown before all runs exist.
A dataset that is unfinished at the deadline is named as unfinished; the family then holds the finished datasets, in the order Cora, CiteSeer, PubMed.

**Known before.** On development nodes (5 seeds, no test labels) the forest was ahead of edges-only UGS in 5 of 5 runs on Cora and 4 of 5 on CiteSeer.
Test results of the forest (seeds 4101-4115) and of official UGS at about 70% of the edges (seeds 5101-5115) had been seen.

**Limits.** The GCN of the forest was tuned on validation accuracy; UGS uses its authors' settings. The fourth method addresses this.
Both methods use training labels. The forest trains one extra model; UGS trains two models per round.
