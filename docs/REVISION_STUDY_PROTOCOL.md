# Revision study: rules fixed before any of its test scores exist

Written 26 December 2026. It answers items 3, 5, and 7 of the "must fix" list and
experiments 1, 2, 3, and 5 of the pre-submission review, for the citation graphs.
Follows the team's revision plan (staged budget, accuracy-constrained selection, fair
tuning). It does not replace or change the frozen submission or the locked test in
`FINAL_SKELETON_TEST_PROTOCOL.md`.

## Shared conditions

- Cora, CiteSeer, PubMed; public splits; one machine (Apple M4 Pro, CPU).
- 15 paired seeds, 5101-5115, never used before. Tuning seed 5001.
- 70% of edges kept, unless stated.
- One cost ceiling for every method: the protocol MACs of a two-layer, width-64 GCN.
- Search and tuning trials train for at most 60 epochs (patience 15); final models for
  at most 200 (patience 50). Checkpoints are chosen on validation loss.
- Every choice uses training and validation labels. The test set is read once per
  frozen final model. No score is printed while runs are unfinished.

## A. Tuned baselines

Full GCN, GAT, GraphSAGE; and with a GCN: random pruning, DropEdge, degree-based
sampling (similar to DSpar, not its official code), effective-resistance sampling, random
forest with random fill, cosine forest with cosine fill.

Each baseline gets 300 validation trials: depth 2-4, width, dropout, residual, learning
rate {0.005, 0.01, 0.02, 0.05}, and weight decay {0, 5e-4, 5e-3}, drawn once with seed 5001.
The best validation accuracy (then lowest loss) is frozen and trained on all 15 seeds.

## B. Search with 300 evaluations

The frozen NSGA-II search is unchanged except for its budget, 300 instead of 40. The
learning rate and weight decay stay at the frozen values, so the baselines have more
freedom than our method. Controls: graph-only and architecture-only search, 300 each.

From one repaired joint search, four rules each choose one model:

1. **Accuracy first (primary):** among candidates within 0.5 points of the best validation
   accuracy, the one with the fewest total MACs. (Team revision plan, work package D.)
2. **Knee point:** on the validation Pareto front, scaled to its own range.
3. The original compromise score after 300 evaluations.
4. The original compromise score after the first 40, which is the old budget.

The controls use rule 1.

## C. Protected forests

Maximum cosine, minimum cosine, random, edge betweenness (1,000 sampled sources), and
maximum effective resistance. Random fill; the tuned GCN of the random-forest baseline;
70% kept and the lowest level used in development (50%, 65%, 50%).

## D. Official UGS

The authors' code, files unmodified, their default Cora and CiteSeer settings, run for
seven rounds (about 69.7% of edges). Seeds 5101-5115. The code scores its test slot every
epoch; that slot is empty until the last round, and only the value at the best validation
epoch is kept. PubMed is not run: the code is too slow there. The official defaults are not tuned
by us, and it uses width 512, outside the shared cost ceiling.

## Statistics

Paired two-sided Wilcoxon (Pratt zeros), Holm, p < 0.05, 95% bootstrap interval,
rank-biserial. One family per dataset for A, B, and D: the primary rule against the nine
tuned baselines, graph-only search, architecture-only search, and official UGS where run. One
family per dataset and retention for C: cosine against the other four forests. Rules 2-4 are
reported as means with the same intervals, without significance claims.

## Reporting

- Every declared comparison of a finished dataset is reported, whatever the result.
- "Not significant" is a tie.
- Datasets are analysed whole. A dataset that does not finish is named as unfinished and none
  of its test scores are quoted. The order is Cora, CiteSeer, PubMed.
- If official UGS is unfinished on a dataset, that comparison is named as unfinished.
- The earlier 15-seed, 40-evaluation results stay in the paper as the original study.

## Known limits

- Cora, CiteSeer, and PubMed test scores of related methods had been seen in earlier studies.
- Flickr is not in this study: it would take several days on this machine.
- No heterophilous or larger graph is included.
- GASSIP, AdaGLT, and the official DSpar code are not run.
- One tuning seed. Total MACs exclude attention scores.
