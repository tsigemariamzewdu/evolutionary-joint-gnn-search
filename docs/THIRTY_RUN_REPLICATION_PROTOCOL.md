# Thirty-run replication on one computer: rules fixed before its test scores exist

Written 26 December 2026.

**Why.** The course guideline asks for 30 independent runs, and the pre-submission review asks for one
hardware platform. The original study has 15 runs, with the citation graphs on a second computer.

**What.** Every cell of the original study, unchanged except for the seeds: six baselines, all search
conditions, both retention levels, and the Flickr 20% conditions. Code: commit `0f25c0f` (raw Flickr
features). The only change is the seed list, now 3101-3130, and the checks in the code that enforce it.

- Cora, CiteSeer, PubMed: all 30 seeds are run again on the Apple M4 Pro.
- Flickr: seeds 3116-3130 are added to the 15 runs already made on the same computer with the same commit.

**Analysis.** All 30 seeds, with the original tests: paired two-sided Wilcoxon (Pratt zeros), Holm within
the original families, p < 0.05, rank-biserial effect size. The number of runs is fixed at 30 and will not
be changed after looking at results. No interim test score is analysed. If every cell is complete,
the 30-run results become the main results of the paper, whether they are better or worse for our method,
and the paper says that the first 15-run results had been seen. A dataset with unfinished
cells keeps its 15-run results, and the paper says so. Nothing is mixed within a dataset, except the two
Flickr halves described above.

**Limits.** Seeds 3101-3115 are not new evidence. The tasks share the processor, so their recorded times are
not used.
