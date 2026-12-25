# Flickr preprocessing audit (validation only)

**Date:** 25 December 2026. **Code:** commit `140489e`, branch `journal-revision`.
**Status:** complete, awaiting review. No full experiment has been started.

## Conclusion

Row normalization caused the failure. With raw published features, full GCN and
the repository's UGS both beat the majority-class baseline on all three
development seeds. With row normalization, UGS predicts a single class for all
22,312 validation nodes on every seed.

All 240 frozen Flickr outcomes used row normalization and must be rerun.

## Test isolation

Test labels were overwritten with -1 and the test mask was removed before any
model was built. Every record reports `test_metric_evaluations: 0`. No test
metric was computed in this audit. Earlier test access, before this audit, is
disclosed in section 2 of `JOURNAL_REVISION_PROTOCOL.md`.

## Feature statistics

| Input | Mean row L1 | Mean row L2 | Standard deviation | Maximum |
|---|---:|---:|---:|---:|
| Raw | 431.01 | 37.163 | 1.6933 | 1827.0 |
| Row-normalized | 1.00 | 0.089 | 0.0038 | 0.79 |

## Results

Seeds 11, 22, 33. Settings from `configs/evaluation/baselines.yaml` (width 64,
learning rate 0.01, at most 200 epochs). UGS keeps 70% of edges. Validation
majority-class accuracy is 42.39%.

| Method | Features | Seed 11 | Seed 22 | Seed 33 | Mean ± SD | Macro-F1 | Classes predicted | Most common prediction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full GCN | Raw | 51.34 | 51.22 | 50.82 | **51.13 ± 0.27** | 0.191 | 3 of 7 | 65-68% |
| Full GCN | Row-normalized | 46.15 | 45.80 | 46.24 | 46.06 ± 0.23 | 0.132 | 2 of 7 | 89-90% |
| UGS (repository) | Raw | 48.44 | 46.28 | 47.41 | **47.38 ± 1.08** | 0.161 | 4-7 of 7 | 65-66% |
| UGS (repository) | Row-normalized | 42.39 | 42.39 | 42.39 | 42.39 ± 0.00 | 0.085 | **1 of 7** | 100% |

These reproduce the single-seed pilot (GCN about 51.0%, UGS about 47.3%).

## Weaknesses that remain with raw features

1. **GCN is still under-trained.** The best epochs were 189, 196, and 200 of 200.
   It predicts only 3 of 7 classes and macro-F1 is low. The epoch limit, learning
   rate, and width must be part of baseline tuning.
2. **The repository UGS is still numerically unstable.** Mask training hit a
   non-finite validation loss in round 1 for seeds 11 and 22, and continued from
   the last valid checkpoint. Under row normalization this happened in all 21
   rounds. The edge mask has no lower bound, so node degrees can become invalid.
3. **This is not official UGS.** These UGS numbers show that the preprocessing
   mattered. They are not a valid comparator for manuscript claims.
4. **UGS also prunes weights.** Seven rounds at 20% leave about 21% of weights,
   while the other sparse methods remove edges only. A fair edge-budget
   comparison needs an edge-only UGS variant as well.

## Records

`results/journal_revision/flickr_preprocessing_audit/`: one JSON per run with
training curves, prediction histograms, per-class F1 and recall, feature
statistics, raw-file checksums, configuration hash, environment, and commit. The
folder is excluded from Git, so it must be sent separately.

Reproduce one run:

```bash
.venv/bin/python -m joint_gnn_search.experiments.flickr_preprocessing_audit --method ugs --preprocessing raw --seed 11
```
