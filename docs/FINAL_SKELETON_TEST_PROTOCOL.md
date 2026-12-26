# Final test of the teacher forest: locked rules

**Status: PREPARED, NOT APPROVED, NOT RUN.** Written 26 December 2026, before
any test score of these methods was computed. `scripts/final_skeleton_test.py`
refuses to run until an approval that matches this exact file is recorded.

## Question

At the same number of kept edges and with the same tuned GCN, is a protected
spanning forest chosen by a trained model more accurate than other ways of
permanently removing edges?

## Method tested

**Teacher forest.** A GCN is trained on the full graph with training labels, and
its epoch is chosen on validation nodes. Each edge is scored by the probability
that both ends belong to the same class. The maximum-score spanning forest is
protected, and the remaining edge budget is filled by the same score. A new GCN
is then trained on the sparse graph. No component can be split.

This is not the evolutionary search. A win would support a different way of
choosing the protected forest. It would not show that evolution helps.

## Fixed design

| Item | Value |
|---|---|
| Datasets and kept edges | Cora 50%, CiteSeer 65%, PubMed 50% (the lowest level tested in development for each) |
| Comparators | Random removal; degree-based sampling (similar to DSpar, not its official code); random forest + random fill; the paper's cosine forest + cosine fill |
| Context, not tested | Full graph |
| Model | GCN, 2 layers, width 512; settings chosen earlier on full-graph validation accuracy and shared by every method |
| Runs | 15 paired seeds, 4101-4115, never used before |
| Test access | Once per run, after training is over |
| Statistics | Paired two-sided Wilcoxon (Pratt zeros), one Holm family of all 12 comparisons, p < 0.05; mean difference with a 95% bootstrap interval; rank-biserial |

PubMed is included although the method did not clearly win there in development.

## Reporting rules

- All 12 comparisons are reported, whatever the result.
- "Not significant" is a tie.
- No run, seed, dataset, or comparator is dropped or repeated for its result.
- Scores are not read before all 270 runs are finished.
- If the runs are not finished in time for the submission, the test is left out
  completely and nothing from it is quoted.

## Known limits, to be stated with the result

- **Official UGS is not in this test.** One run takes 65 to 78 minutes, so it
  could not be repeated in time. No claim about UGS may be made from this test.
  In development (5 seeds, no test data) the teacher forest beat edges-only
  official UGS in 5 of 5 runs on Cora and 4 of 5 on CiteSeer.
- The method was chosen after development runs on labelled nodes of these same
  three graphs that belong to no public split. Test scores of other methods on
  the same test nodes had been seen in the earlier study.
- The method uses training labels and trains one extra model. The other
  rules do not.
- The comparators use fixed rules. The full graph may still be more accurate.

## Run

```
scripts/final_skeleton_test.py --run       # after approval; resumes if interrupted
scripts/final_skeleton_test.py --analyze   # only when all 270 runs exist
```
