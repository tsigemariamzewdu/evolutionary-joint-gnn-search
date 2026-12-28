# Confirmation protocol

Fixed on 28 December 2026, before any test score of this study was computed.

## Question

Does the learned-ranked graph at 90% retention, with an architecture chosen by search, match or beat
well-tuned full-graph GCNs, and what does it cost?

## Fixed settings

- Graphs: Cora, CiteSeer, PubMed (public splits, 30 paired seeds 10101-10130) and Flickr (official split,
  raw features, 15 paired seeds 10101-10115). Seeds 9101-9103 and 9201 were used for development only.
- Settings files: `configs/extension/confirm30_v1.yaml` and `configs/extension/confirm15_flickr_v1.yaml`.
  They keep the development pilot's search (20 unique candidates, population 5, 60-epoch candidate fits,
  patience 15). Citation final and teacher fits: up to 100 epochs, patience 15. Flickr: up to 200, patience 50.
- One processor core, one thread, CPU, 32-bit floats, for every method.
- Differences from the pilot: one thread instead of four; baseline tuning keeps the most accurate setting
  instead of the cheapest within 0.5 points, which favours the baselines; the rules cover three more graphs.

## Compared models (`scripts/confirmation_transfer.py`)

| Name | Graph | Model |
|---|---|---|
| ranked90 (main) | learned forest plus best-ranked edges, 90% | searched on the ranked 70% graph, then fixed |
| nsga90 (second) | same 90% graph | from the NSGA-II joint search at 70%, then fixed |
| full_w16, full_w24 | all edges | two-layer GCN, width 16 or 24 |
| full_w24_kd | all edges | width 24 with distillation, temperature 2, weight 0.25 |
| full_tuned | all edges | best of 20 validation trials spread over widths 8-64 |
| ranked90_kd, nsga90_kd | 90% graph | the two methods with distillation |
| random90_same_model | random 90% of edges | same model as ranked90 |
| cosine90_same_model | cosine forest, 90% | same model as ranked90 |
| full_same_model | all edges | same model as ranked90 |
| ranked90_tuned_gcn | 90% graph | same model as full_tuned |

The searches, tuned GAT, GraphSAGE, random pruning, DropEdge, local nonnegative UGS, local DSpar and the
component studies run at 70% with `scripts/run_extension.py` and its declared comparison families.
Local UGS and DSpar are our implementations, not the authors' code.

## Test labels

Every choice uses training and validation labels. Each final model is saved with its choice first and reads
the test labels once. These public test sets were already used in our earlier studies, so new seeds repeat
the training randomness; they are not unseen data.

## Statistics

Paired two-sided Wilcoxon signed-rank test, Pratt zeros, Holm correction, adjusted p < 0.05. Separate
families for each graph and each outcome (accuracy, operator MACs, latency):

1. Main: ranked90 against full_tuned, full_w24_kd, full_w24, full_w16.
2. Second: nsga90 against the same four.
3. Graph controls: ranked90 against random90_same_model, cosine90_same_model, full_same_model.
4. Distillation: ranked90_kd-ranked90, nsga90_kd-nsga90, full_w24_kd-full_w24.
5. Same GCN: ranked90_tuned_gcn against full_tuned.

If full_tuned equals another reference model on a graph, the duplicate is dropped from the family.
Non-inferiority: ranked90 against full_tuned, margin 1.0 accuracy point (about one between-seed standard
deviation in the pilot), one-sided Wilcoxon on the difference plus 1.0, Holm over the graphs.
A nonsignificant difference is reported as a tie, not as equality.

## Order, stopping and reporting

Main comparison on Cora, CiteSeer, PubMed; citation baselines; Flickr; component studies. The order does not
depend on scores. A family is analysed only when all its seeds exist. Every comparison is reported, wins and
losses alike; unfinished parts are named as unfinished. Latency is measured afterwards on the saved models
with nothing else running: 50 warm-up and 5 blocks of 100 passes in random order (Flickr: 10 and 5 of 10).
