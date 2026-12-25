# Official UGS reproduction on Cora

**Date:** 25 December 2026. **Status:** the official code runs and trains
normally. **The published accuracy is not yet reproduced**, because that needs a
test evaluation, which this audit does not allow.

## Source and compatibility changes

- Repository: https://github.com/VITA-Group/Unified-LTH-GNN (MIT licence)
- Commit: `4f1b08ba6c5c5c9ffbb977cc085d72a6fe1eb7ac`; official files modified: 0
- Command reproduced: the README's Cora GCN command (width 512, learning rate
  0.008, weight decay 8e-5, 200 epochs, `s1 = s2 = 1e-2`, 5% of edges and 20% of
  weights pruned per round, official seed 2377, 20 rounds completed)
- Separate environment: Python 3.14.6, PyTorch 2.15.0, CPU. The authors list
  Python 3.6, PyTorch 1.4 or later, and CUDA 10.1.

`scripts/run_official_ugs_cora.py` is a **compatibility port**:

1. `.cuda()` calls do nothing, so the code runs on CPU.
2. One moved SciPy module is aliased.
3. Test labels are overwritten and the test index is empty. The official code
   scores the test set every epoch; those scores are NaN here.
4. The official round loop is repeated in the wrapper to save JSON results.

The training, masking, pruning, and rewinding code is the authors' own. The
bundled Cora files match all eight checksums in this repository's Cora contract.

## Validation accuracy

| Round | Edges kept % | Weights kept % | Seed 2377 | Seed 11 | Seed 22 | Mean ± SD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 95.0 | 79.9 | 81.0 | 81.2 | 80.6 | 80.9 ± 0.3 |
| 2 | 90.2 | 63.6 | 79.8 | 80.6 | 80.2 | 80.2 ± 0.4 |
| 3 | 85.7 | 50.9 | 80.6 | 80.6 | 81.2 | 80.8 ± 0.3 |
| 4 | 81.4 | 40.7 | 80.6 | 80.2 | 80.2 | 80.3 ± 0.2 |
| 5 | 77.3 | 32.5 | 79.8 | 80.4 | 80.4 | 80.2 ± 0.3 |
| 6 | 73.5 | 25.7 | 78.4 | 79.4 | 79.6 | 79.1 ± 0.6 |
| 7 | 69.8 | 20.4 | 77.6 | 78.4 | 79.4 | 78.5 ± 0.9 |
| 8 | 66.3 | 16.2 | 77.0 | 77.4 | 78.0 | 77.5 ± 0.5 |
| 9 | 62.9 | 12.9 | 77.2 | 76.4 | 77.4 | 77.0 ± 0.5 |
| 10 | 59.8 | 10.2 | 77.0 | - | - | - |
| 11 | 56.6 | 8.0 | 77.6 | - | - | - |
| 12 | 53.7 | 6.4 | 76.6 | - | - | - |
| 13 | 50.9 | 5.1 | 76.2 | - | - | - |
| 14 | 48.4 | 4.1 | 74.8 | - | - | - |
| 15 | 45.8 | 3.3 | 74.0 | - | - | - |
| 16 | 43.3 | 2.6 | 72.6 | - | - | - |
| 17 | 41.1 | 2.1 | 70.4 | - | - | - |
| 18 | 39.1 | 1.7 | 70.2 | - | - | - |
| 19 | 37.1 | 1.3 | 69.8 | - | - | - |
| 20 | 35.2 | 1.1 | 68.8 | - | - | - |

Seeds 11 and 22 were run for 9 rounds. No collapse: every class is predicted at
least 14 times in every round, and macro-F1 never falls below 0.681.

These are the best validation scores over 200 epochs, so they are optimistic.

## Comparison with the paper

Table 2 of the paper (https://arxiv.org/abs/2102.06790) lists GCN on Cora:

| Edges removed % | Weights removed % | Paper |
|---:|---:|---:|
| 18.55 | 59.04 | 80.80 |
| 22.62 | 67.23 | 80.30 |
| 36.98 | 86.58 | 79.30 |
| 55.99 | 97.19 | 75.30 |

These match rounds 4, 5, 9, and 16. The paper appears to report test accuracy at
the best validation epoch, from one run. That was read from an HTML copy and
should be confirmed in the PDF. Validation and test numbers must not be compared
directly, so agreement is not claimed.

## Comparison with our UGS

At about 70% of edges, official UGS reaches 78.5% mean validation accuracy (3 seeds).
The frozen custom UGS averaged 75.5% (15 seeds). The seeds and checkpoint rules
differ, so this is indicative, but it supports the reviewer's concern that our
UGS was too weak. Known differences: width 512 against 64, checkpoint by
validation accuracy against validation loss, and learning rate and weight decay.

## Blocker for Flickr

The official citation-graph code stores the graph as a dense node-by-node
matrix. One copy needs 0.03 GB on Cora, 1.45 GB on PubMed, and 29.7 GB on Flickr,
and training needs several. **It cannot run on Flickr on the 48 GB Mac.** The
official ogbn-arxiv code uses edge lists, but with a different 28-layer model.

Proposal: write a sparse port of the official Cora algorithm, prove it matches
the dense code on Cora, then use it on PubMed and Flickr, labelled as a port.

## Decisions needed

1. May the final Cora models be evaluated on the test set once, only to compare
   with Table 2? The Cora test set has already been used in the frozen study.
2. Is the sparse port acceptable for PubMed and Flickr?
3. Should UGS be reported both with weight pruning and edge-only?
