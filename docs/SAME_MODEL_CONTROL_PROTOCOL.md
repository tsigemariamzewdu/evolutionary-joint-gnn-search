# Same-model control: rules fixed before any of its runs

Written 27 December 2026. In the main study the repaired joint search is less accurate than random
pruning on all four datasets. The two differ in two ways: the edges, and the model (a small searched
model against a fixed width-64 GCN). Question: with the same model, are the searched edges better or
worse than random edges?

## Method

- For every saved repaired-joint run at 70% retention, take its selected architecture and train it from
  scratch on random edges: the same random edges, by seed, as the random-pruning baseline.
- Same number of edges, final training settings, seed, threads, and code as the saved run.
- Nothing is searched or tuned. The architecture was selected for the searched edges, which favours them.
- Datasets: Cora, CiteSeer (30 seeds), Flickr (15 seeds, corrected features), and PubMed once its 30
  repaired-joint runs exist. All saved runs used are from the same Apple M4 Pro.
- Before the runs, one saved run per dataset is refitted on its own edges, and only its validation
  accuracy is compared with the saved value. The test set is not read in that check.
- The test set is read once per new model. No score is printed until a dataset is complete.

## Comparison

One per dataset: saved repaired-joint test accuracy minus the new model's, paired by seed. Two-sided
Wilcoxon (Pratt zeros). Bonferroni over four datasets: a difference is claimed only if 4p < 0.05, so each
dataset can be analysed when it finishes. Every finished dataset is reported, whatever the result.
"Not significant" is a tie, not proof of equality.

## Known limits

- The repaired-joint, random-pruning, and graph-only scores were known before this was written, and the
  question came from them. This is an explanatory follow-up, not part of the main comparison, and it does
  not change the main win, tie, and loss counts.
- The already-known mirror comparison (graph-only search against random pruning, both with the fixed GCN)
  is reported beside it and labelled as chosen after its results were known.
