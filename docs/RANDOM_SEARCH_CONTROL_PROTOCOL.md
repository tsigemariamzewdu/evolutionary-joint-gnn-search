# Random-search control: rules fixed before any of its runs

Written 26 December 2026. Question: does evolution find better models than random search with
the same number of tries? At this point the Cora runs of the revision study had finished, but
none of its scores, on validation or test data, had been read.

## Method

- `scripts/revision_study.py` is used unchanged. The control calls the same repaired joint search
  with the population size set to the full budget of 300. Every candidate is then a fresh random
  draw, and there is no selection, crossover, or mutation.
- Everything else is the same: 70% of edges, protected cosine forest, architecture space, cost
  ceiling, training, final fit, selection rules, and seeds 5101-5115.
- With the same seed, both searches start with the same 10 candidates.
- Cora, CiteSeer, PubMed, in this order. The test set is read once per frozen final model.

## Comparisons (evolution minus random search)

One Holm family of two per dataset, paired two-sided Wilcoxon (Pratt zeros), p < 0.05:

1. Test accuracy of the model chosen by the primary rule (accuracy first).
2. Validation hypervolume after 300 candidates, for error and protocol MACs. MACs are divided by
   the cost ceiling, and the reference point is (1, 1).

Described without a significance claim: test accuracy under the other three rules, the best validation
accuracy, and the mean curves of best validation accuracy and hypervolume against candidates tried.

## Reporting

Every comparison of a finished dataset is reported, whatever the result. "Not significant" is a
tie. A dataset is analysed only when both searches have all 15 seeds. Unfinished datasets are
named, and none of their scores are quoted.
