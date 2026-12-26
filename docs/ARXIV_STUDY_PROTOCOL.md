# ogbn-arxiv: rules fixed before any of its runs

Written 27 December 2026, before the data file had finished downloading. It answers experiment 4 of the
pre-submission review (a larger graph). Question: does the trained protected forest still help on a graph
with 169,343 nodes and about 1.16 million undirected edges?

## Method

- Official OGB raw files and official time split. Edges are made undirected and unique; no feature change.
- One model for every rule: the authors' DSpar configuration for this dataset (three-layer GCN, width 128,
  batch normalization, dropout 0.5, learning rate 0.01, gradient clipping 0.5, 500 epochs). Nothing is
  tuned by us. Every fifth epoch is a checkpoint; the best validation accuracy is kept.
- 15 new paired seeds, 7101-7115. Kept edges: 20% first (a spanning forest needs just under 15%), then 70%.
- Rules, as in `BACKBONE_STUDY_PROTOCOL.md`: full graph (reference), **trained forest with trained fill**,
  random forest with random fill, cosine forest with cosine fill, random, DSpar. For each seed, one
  teacher serves both levels. Every pruned graph of a level has the same number of edges.
- The test set is read once per frozen final model. No score is printed while runs are unfinished.
- Apple M4 Pro GPU (MPS). The propagation was checked against the CPU sparse product.

## Statistics and reporting

One Holm family of four per level: trained forest against the four other pruning rules. Paired two-sided
Wilcoxon (Pratt zeros), p < 0.05. The full graph is a mean without a claim. A level is analysed only when all
its runs exist; every comparison of a finished level is reported, whatever the result. An
unfinished level is named, and none of its scores are quoted.

## Known limits

- The evolutionary search is not run here: it would need thousands of trainings on this graph.
- Exact effective resistance and betweenness are not computed at this size.
- GPU runs with the same seed can differ slightly. Other jobs run at the same time, so no times are reported.
