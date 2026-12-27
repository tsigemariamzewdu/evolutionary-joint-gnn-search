# Official UGS on PubMed with an edge-list adjacency

Fixed on 27 December 2026, before any test label was read by this script. Script: `scripts/run_ugs_sparse_port.py`.

**Why.** The official code stores a value for every node pair. That is too slow for PubMed and needs about 30 GB per matrix on Flickr.
The port keeps the official training loops and pruning rules (commit 4f1b08b, files unmodified) and stores only existing edge directions.

**Equivalence, checked on Cora before this study** (`scripts/check_ugs_sparse_port.py`).
One forward and backward pass in double precision, with random masks, agrees with the official model to a relative difference below 1e-15
for the output, the edge-mask gradient, and the weight gradients. A two-round run with seed 5101 chose the same epochs,
the same validation accuracy, and the same predicted-class histogram as the stored official run. The kept edges differed by 0.01 points
(ties and rounding in single precision). No test labels were used.

**PubMed.** Official README settings: width 512, learning rate 0.01, weight decay 5e-4, s1 = 1e-6, s2 = 1e-3, 200 + 200 epochs per round,
20% of the weights and 5% of the edges pruned per round. Seven rounds, as on Cora and CiteSeer (about 69.7% of the edges).
Seeds 5101 to 5115. The test slot is filled in the last round only; the test accuracy at the best validation epoch is used.

**Known before.** All PubMed results of the revision study, including our method's test accuracy.

**Analysis.** Our 300-evaluation search (accuracy-first, revision study) against official UGS on test accuracy: paired two-sided Wilcoxon (Pratt).
This is one added comparison. It is reported with its own p value and also with Holm correction as a twelfth member of the PubMed family;
the corrected value decides the outcome. No score is shown until all 15 runs exist.

**Flickr.** There is no official Flickr command. If time allows, a few runs with the PubMed settings are reported descriptively, without a test.

**Flickr, added before the first Flickr run.** One run takes about four hours on the CPU, so Flickr uses the Apple GPU (`scripts/run_ugs_sparse_port_gpu.py`).
With dropout off, the GPU and CPU versions agree on Flickr to single precision. With dropout on, the GPU draws other random numbers.
Raw Flickr features, PubMed settings, seven rounds, seeds 5101, 5102, ... in this order. Every run finished by 20:30 on 27 December is reported.
Reported without a test: test accuracy, and the share of the most frequent predicted class on validation nodes (a collapsed model has 100%).
