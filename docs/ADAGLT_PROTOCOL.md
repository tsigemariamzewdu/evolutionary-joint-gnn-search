# Official AdaGLT: rules fixed before any of its test scores

Written 27 December 2026. It answers part of experiment 1 of the pre-submission review.

**Weaker than the other studies in one way.** These rules were written after the Cora test scores of our own
search in the revision study had been seen (see `REVISION_STUDY_DEVIATIONS.md`). No AdaGLT test score had been seen.

- Code: the authors' repository, commit 9c6d74e, files unmodified. `scripts/run_official_adaglt.py` supplies a CPU
  replacement for one function of the `torch_scatter` library.
- Settings: the authors' README commands for the two-layer GCN on Cora and CiteSeer, with one change. The target
  edge sparsity is 30% (their tolerance is 2 points), because the other methods keep about 70% of the edges. We did
  not tune anything else.
- Seeds 5101-5115, paired with the primary repaired joint search of the revision study.
- While masks are learned, the test labels are hidden. In the final training the test score is kept only at the
  best validation epoch.
- Order: Cora, then CiteSeer. A dataset is analysed only when all 15 runs exist. If a seed finds no mask within
  the tolerance, it is not replaced; the dataset is reported as not comparable.
- Test: paired two-sided Wilcoxon (Pratt), p < 0.05, Holm over the finished datasets. This is separate from the
  family of the revision study. The result is reported whether we win or lose.

**Not like for like.** AdaGLT uses width 512, above the cost ceiling of our search. It counts self-loops in its
sparsity, prunes each direction of an edge separately, and learns a different mask for every layer. In a practice
run on Cora (seed 9901, no test data), each layer kept about 65% of the directed edges without self-loops, but the two
layers together still used 91% of the undirected edges. We therefore report these shares with the result.
No public code was found for GASSIP.
