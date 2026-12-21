# Statistical Appendix — Complete Paired Analysis

Generated from the strict complete analysis at `results/phase2_revision_analysis/20261220T115912Z`. The analysis combines 330 proposed-method locked outcomes with 540 frozen strong-baseline outcomes. Every cell has 15 paired seeds (3101--3115). Positive outcomes favor the repaired joint method. Tests are two-sided paired Wilcoxon signed-rank tests with Pratt zero handling; strong-baseline families contain six Holm-corrected tests per dataset and retention, and component families contain three.

## A1. Proposed method and component summaries

::: {.long-table}

| Dataset | Condition | Guidance | Retention | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Dirichlet energy | Isolated nodes |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Cora | architecture only | GA | full | 78.973 ± 2.456 | 1.711 ± 0.322 | 5.360 ± 7.344 | 0.119 ± 0.037 | 0.00 |
| Cora | sparsification only | GA | 70% | 77.227 ± 0.532 | 22.657 ± 0.000 | 0.717 ± 0.000 | 0.127 ± 0.003 | 0.00 |
| Cora | joint without repair | GA | 70% | 76.367 ± 1.323 | 1.655 ± 0.312 | 3.753 ± 5.087 | 0.127 ± 0.052 | 217.13 |
| Cora | full repaired joint | GA | 70% | 76.233 ± 1.462 | 1.605 ± 0.265 | 3.057 ± 4.776 | 0.138 ± 0.032 | 0.00 |
| Cora | full repaired joint | GA | 90% | 78.033 ± 2.102 | 1.641 ± 0.271 | 2.126 ± 4.730 | 0.096 ± 0.040 | 0.00 |
| CiteSeer | architecture only | GA | full | 67.787 ± 3.579 | 2.096 ± 0.423 | 11.499 ± 16.403 | 0.055 ± 0.021 | 48.00 |
| CiteSeer | sparsification only | GA | 70% | 70.967 ± 0.594 | 27.663 ± 0.000 | 0.679 ± 0.000 | 0.075 ± 0.003 | 48.00 |
| CiteSeer | joint without repair | GA | 70% | 66.233 ± 2.741 | 1.926 ± 0.318 | 3.368 ± 8.277 | 0.080 ± 0.018 | 536.27 |
| CiteSeer | full repaired joint | GA | 70% | 67.873 ± 1.927 | 1.926 ± 0.318 | 9.622 ± 11.893 | 0.058 ± 0.030 | 48.00 |
| CiteSeer | full repaired joint | GA | 90% | 69.040 ± 1.777 | 1.957 ± 0.323 | 12.346 ± 15.303 | 0.045 ± 0.024 | 48.00 |
| PubMed | architecture only | GA | full | 77.253 ± 0.823 | 11.897 ± 1.486 | 14.188 ± 19.809 | 0.075 ± 0.031 | 0.00 |
| PubMed | sparsification only | GA | 70% | 78.160 ± 0.490 | 165.493 ± 0.000 | 5.479 ± 0.000 | 0.110 ± 0.006 | 0.00 |
| PubMed | joint without repair | GA | 70% | 76.413 ± 1.557 | 12.566 ± 2.538 | 3.983 ± 7.572 | 0.069 ± 0.025 | 3,099.40 |
| PubMed | full repaired joint | GA | 70% | 76.727 ± 1.303 | 12.566 ± 2.538 | 14.168 ± 15.259 | 0.066 ± 0.017 | 0.00 |
| PubMed | full repaired joint | GA | 90% | 77.447 ± 0.831 | 12.888 ± 2.603 | 8.141 ± 13.429 | 0.062 ± 0.026 | 0.00 |
| Flickr | architecture only | GA | full | 47.023 ± 2.620 | 72.111 ± 19.003 | 204.999 ± 219.463 | 0.108 ± 0.121 | 0.00 |
| Flickr | sparsification only | GA | 70% | 44.361 ± 0.191 | 771.445 ± 0.000 | 51.055 ± 0.000 | 0.149 ± 0.012 | 0.00 |
| Flickr | joint without repair | GA | 70% | 45.498 ± 2.841 | 65.069 ± 17.212 | 183.683 ± 159.047 | 0.089 ± 0.097 | 103.80 |
| Flickr | full repaired joint | GA | 70% | 45.247 ± 2.245 | 61.351 ± 11.546 | 182.244 ± 155.222 | 0.074 ± 0.073 | 0.00 |
| Flickr | full repaired joint | GA | 90% | 45.431 ± 2.952 | 66.473 ± 17.409 | 157.601 ± 188.911 | 0.083 ± 0.099 | 0.00 |
| Flickr | full repaired joint | GA | 20% | 44.851 ± 1.466 | 53.433 ± 10.056 | 58.529 ± 43.167 | 0.059 ± 0.028 | 0.00 |
| Flickr | full repaired joint | GA+ACO | 20% | 45.324 ± 1.512 | 55.052 ± 11.117 | 53.466 ± 43.528 | 0.064 ± 0.040 | 0.00 |

:::

The fixed-GCN sparsification-only rows have zero cost SD because both architecture and retained edge count are deterministic. Nonzero SD in searched conditions reflects different selected architectures across seeds.

## A2. All strong-baseline paired tests

::: {.long-table}

| Dataset | Retention | Comparator | Raw $p$ | Holm $p$ | Median $\Delta$ (pp) | Rank-biserial | +/=/- |
|---|---:|---|---:|---:|---:|---:|:---:|
| Cora | 70% | Full GCN | 0.000651666 | 0.00260010 | −4.400 | −1.000 | − |
| Cora | 70% | Full GAT | 0.000183105 | 0.000915527 | −2.000 | −0.967 | − |
| Cora | 70% | Full GraphSAGE | 0.000061035 | 0.000366211 | −3.700 | −1.000 | − |
| Cora | 70% | Random pruning | 0.00132308 | 0.00264615 | −1.800 | −0.962 | − |
| Cora | 70% | DropEdge | 0.000650024 | 0.00260010 | −4.700 | −1.000 | − |
| Cora | 70% | UGS | 0.977317 | 0.977317 | 0.000 | 0.010 | = |
| Cora | 90% | Full GCN | 0.000803313 | 0.00326655 | −2.500 | −0.983 | − |
| Cora | 90% | Full GAT | 0.733220 | 0.733220 | +0.700 | −0.100 | = |
| Cora | 90% | Full GraphSAGE | 0.00146328 | 0.00438983 | −1.200 | −0.933 | − |
| Cora | 90% | Random pruning | 0.000653311 | 0.00326655 | −1.900 | −1.000 | − |
| Cora | 90% | DropEdge | 0.000061035 | 0.000366211 | −3.300 | −1.000 | − |
| Cora | 90% | UGS | 0.00412051 | 0.00824102 | −1.400 | −0.842 | − |
| CiteSeer | 70% | Full GCN | 0.000061035 | 0.000366211 | −3.100 | −1.000 | − |
| CiteSeer | 70% | Full GAT | 0.0647481 | 0.0647481 | −2.100 | −0.581 | = |
| CiteSeer | 70% | Full GraphSAGE | 0.000801354 | 0.00261324 | −3.500 | −0.983 | − |
| CiteSeer | 70% | Random pruning | 0.0114567 | 0.0229135 | −1.200 | −0.771 | − |
| CiteSeer | 70% | DropEdge | 0.000653311 | 0.00261324 | −3.800 | −1.000 | − |
| CiteSeer | 70% | UGS | 0.000305176 | 0.00152588 | +2.900 | +0.950 | + |
| CiteSeer | 90% | Full GCN | 0.000183105 | 0.00109863 | −2.400 | −0.967 | − |
| CiteSeer | 90% | Full GAT | 0.569983 | 1.000000 | −0.700 | −0.167 | = |
| CiteSeer | 90% | Full GraphSAGE | 0.00260556 | 0.0104223 | −1.600 | −0.883 | − |
| CiteSeer | 90% | Random pruning | 0.00284874 | 0.0104223 | −1.300 | −0.905 | − |
| CiteSeer | 90% | DropEdge | 0.000975481 | 0.00487741 | −2.400 | −0.967 | − |
| CiteSeer | 90% | UGS | 0.532047 | 1.000000 | +0.700 | +0.183 | = |
| PubMed | 70% | Full GCN | 0.000653311 | 0.00391000 | −2.500 | −1.000 | − |
| PubMed | 70% | Full GAT | 0.00236236 | 0.00944946 | −1.100 | −0.892 | − |
| PubMed | 70% | Full GraphSAGE | 0.513316 | 1.000000 | +0.100 | +0.200 | = |
| PubMed | 70% | Random pruning | 0.00894351 | 0.0268305 | −1.500 | −0.767 | − |
| PubMed | 70% | DropEdge | 0.000651666 | 0.00391000 | −2.400 | −1.000 | − |
| PubMed | 70% | UGS | 0.569827 | 1.000000 | −0.500 | −0.167 | = |
| PubMed | 90% | Full GCN | 0.000651666 | 0.00325012 | −2.100 | −1.000 | − |
| PubMed | 90% | Full GAT | 0.0690879 | 0.0690879 | −0.600 | −0.533 | = |
| PubMed | 90% | Full GraphSAGE | 0.0331480 | 0.0662959 | +0.500 | +0.625 | = |
| PubMed | 90% | Random pruning | 0.000061035 | 0.000366211 | −1.300 | −1.000 | − |
| PubMed | 90% | DropEdge | 0.000650024 | 0.00325012 | −1.900 | −1.000 | − |
| PubMed | 90% | UGS | 0.00108656 | 0.00325968 | −2.100 | −0.958 | − |
| Flickr | 70% | Full GCN | 0.678772 | 1.000000 | −1.183 | −0.133 | = |
| Flickr | 70% | Full GAT | 0.389404 | 1.000000 | −1.277 | −0.267 | = |
| Flickr | 70% | Full GraphSAGE | 0.00410545 | 0.0205272 | −3.545 | −0.886 | − |
| Flickr | 70% | Random pruning | 0.524475 | 1.000000 | −0.264 | +0.200 | = |
| Flickr | 70% | DropEdge | 0.359131 | 1.000000 | −0.394 | +0.283 | = |
| Flickr | 70% | UGS | 0.000722919 | 0.00433751 | +1.967 | +1.000 | + |
| Flickr | 90% | Full GCN | 0.846924 | 1.000000 | −0.430 | −0.067 | = |
| Flickr | 90% | Full GAT | 0.670066 | 1.000000 | −1.587 | −0.125 | = |
| Flickr | 90% | Full GraphSAGE | 0.0102539 | 0.0615234 | −3.052 | −0.733 | = |
| Flickr | 90% | Random pruning | 0.934082 | 1.000000 | −0.426 | −0.033 | = |
| Flickr | 90% | DropEdge | 0.846924 | 1.000000 | −0.309 | −0.067 | = |
| Flickr | 90% | UGS | 0.151428 | 0.757141 | +0.524 | +0.433 | = |

:::

## A3. Strong-baseline Win/Tie/Loss

| Comparator | Win | Tie | Loss |
|---|---:|---:|---:|
| DropEdge | 0 | 2 | 6 |
| Full GAT | 0 | 6 | 2 |
| Full GCN | 0 | 2 | 6 |
| Full GraphSAGE | 0 | 3 | 5 |
| Random pruning | 0 | 2 | 6 |
| UGS | 2 | 4 | 2 |
| **All comparators** | **2** | **19** | **27** |

## A4. Component-ablation paired tests

| Dataset | Comparator | Raw $p$ | Holm $p$ | Median $\Delta$ (pp) | Rank-biserial | +/=/- |
|---|---|---:|---:|---:|---:|:---:|
| Cora | Architecture only | 0.00758605 | 0.0227582 | −3.000 | −0.783 | − |
| Cora | Sparsification only | 0.0212770 | 0.0425540 | −1.000 | −0.675 | − |
| Cora | Joint without repair | 0.733012 | 0.733012 | −0.400 | −0.100 | = |
| CiteSeer | Architecture only | 0.934082 | 0.934082 | −1.500 | −0.033 | = |
| CiteSeer | Sparsification only | 0.000653311 | 0.00195993 | −2.800 | −1.000 | − |
| CiteSeer | Joint without repair | 0.106995 | 0.213989 | +1.600 | +0.483 | = |
| PubMed | Architecture only | 0.476665 | 0.953331 | 0.000 | −0.253 | = |
| PubMed | Sparsification only | 0.00120081 | 0.00360242 | −1.300 | −0.950 | − |
| PubMed | Joint without repair | 0.609163 | 0.953331 | −0.400 | +0.150 | = |
| Flickr | Architecture only | 0.0479126 | 0.143738 | −1.524 | −0.583 | = |
| Flickr | Sparsification only | 0.252380 | 0.504761 | −0.264 | +0.350 | = |
| Flickr | Joint without repair | 0.890381 | 0.890381 | +0.305 | −0.050 | = |

Component W/T/L: versus architecture-only 0/3/1, versus sparsification-only 0/1/3, and versus joint-without-repair 0/4/0.

## A5. Flickr ACO ablation at 80% sparsity

| Proposed | Comparator | Pairs | Raw/Holm $p$ | Median $\Delta$ (pp) | Rank-biserial | +/=/- |
|---|---|---:|---:|---:|---:|:---:|
| GA+ACO | Standard GA | 15 | 0.276855 | +1.331 | +0.333 | = |

## A6. Feasibility and completeness

| Dataset | Minimum retention imposed by forest | Maximum feasible sparsity | Input isolates |
|---|---:|---:|---:|
| Cora | 49.83% | 50.17% | 0 |
| CiteSeer | 63.47% | 36.53% | 48 |
| PubMed | 44.48% | 55.52% | 0 |
| Flickr | 19.84% | 80.16% | 0 |

- Proposed-method cells: **22/22 complete**.
- Proposed-method seed-level outcomes: **330/330**.
- Unchanged baseline cells: **36/36 complete**.
- Unchanged baseline outcomes: **540/540**.
- Combined locked outcomes analyzed: **870**.
- ACO and GA high-sparsity pairs: **15/15**.
- Analysis status: **complete**; no incomplete family was used for a claim.

## A7. Unchanged strong-baseline efficiency and representation summaries

These frozen baseline records are the same 540 outcomes used by the main
comparison. Retention and message-passing MACs are shown as train/inference;
DropEdge trains on sampled edges and evaluates on the full graph. Values are
means over 15 seeds, with sample SD shown for accuracy and Dirichlet energy.
The audit convention is defined in Table 2 of the main paper. These baseline
architectures and edge counts are fixed within each cell, so the listed
train/inference message counts are deterministic and have zero seedwise SD.

The Flickr UGS 70% cell has exactly 42.343% test accuracy, macro-F1 0.08499, and 42.385% validation accuracy in all 15 seeds despite 15 distinct retained-graph hashes. This is consistent with majority-class prediction collapse, although prediction distributions were not stored. Its significant comparison must therefore be interpreted as evidence against this local UGS configuration, not a general UGS superiority claim.

::: {.long-table}

| Dataset | Method | Budget | Accuracy (%) | Edge retention train/infer (%) | MP MACs train/infer | Dirichlet energy |
|---|---|---:|---:|---:|---:|---:|
| Cora | Full GCN | full | 81.140 ± 0.311 | 100.00/100.00 | 941,744/941,744 | 0.099 ± 0.002 |
| Cora | Full GAT | full | 78.267 ± 1.296 | 100.00/100.00 | 941,744/941,744 | 0.124 ± 0.023 |
| Cora | Full GraphSAGE | full | 80.100 ± 0.497 | 100.00/100.00 | 15,802,332/15,802,332 | 0.120 ± 0.004 |
| Cora | Random pruning | 70% | 78.093 ± 0.679 | 70.01/70.01 | 716,958/716,958 | 0.122 ± 0.003 |
| Cora | DropEdge | 70% | 81.313 ± 0.391 | 70.01/100.00 | 716,958/941,744 | 0.099 ± 0.002 |
| Cora | UGS | 70% | 76.240 ± 0.817 | 70.01/70.01 | 716,958/716,958 | 0.129 ± 0.005 |
| Cora | Random pruning | 90% | 80.307 ± 0.697 | 90.00/90.00 | 866,768/866,768 | 0.105 ± 0.003 |
| Cora | DropEdge | 90% | 81.307 ± 0.522 | 90.00/100.00 | 866,768/941,744 | 0.098 ± 0.002 |
| Cora | UGS | 90% | 79.773 ± 0.358 | 90.00/90.00 | 866,768/866,768 | 0.108 ± 0.002 |
| CiteSeer | Full GCN | full | 71.720 ± 0.288 | 100.00/100.00 | 870,170/870,170 | 0.060 ± 0.002 |
| CiteSeer | Full GAT | full | 69.607 ± 1.671 | 100.00/100.00 | 870,170/870,170 | 0.054 ± 0.009 |
| CiteSeer | Full GraphSAGE | full | 71.147 ± 0.698 | 100.00/100.00 | 34,294,768/34,294,768 | 0.071 ± 0.002 |
| CiteSeer | Random pruning | 70% | 69.527 ± 0.570 | 69.99/69.99 | 678,930/678,930 | 0.078 ± 0.003 |
| CiteSeer | DropEdge | 70% | 71.487 ± 0.422 | 69.99/100.00 | 678,930/870,170 | 0.059 ± 0.003 |
| CiteSeer | UGS | 70% | 64.613 ± 2.179 | 69.99/69.99 | 678,930/678,930 | 0.095 ± 0.017 |
| CiteSeer | Random pruning | 90% | 70.840 ± 0.741 | 90.00/90.00 | 806,470/806,470 | 0.066 ± 0.002 |
| CiteSeer | DropEdge | 90% | 71.833 ± 0.410 | 90.00/100.00 | 806,470/870,170 | 0.060 ± 0.003 |
| CiteSeer | UGS | 90% | 68.853 ± 0.858 | 90.00/90.00 | 806,470/806,470 | 0.072 ± 0.008 |
| PubMed | Full GCN | full | 79.360 ± 0.346 | 100.00/100.00 | 7,260,455/7,260,455 | 0.110 ± 0.004 |
| PubMed | Full GAT | full | 78.020 ± 0.717 | 100.00/100.00 | 7,260,455/7,260,455 | 0.041 ± 0.010 |
| PubMed | Full GraphSAGE | full | 76.760 ± 0.466 | 100.00/100.00 | 49,997,472/49,997,472 | 0.056 ± 0.003 |
| PubMed | Random pruning | 70% | 77.927 ± 0.531 | 70.00/70.00 | 5,478,657/5,478,657 | 0.099 ± 0.005 |
| PubMed | DropEdge | 70% | 79.173 ± 0.410 | 70.00/100.00 | 5,478,657/7,260,455 | 0.110 ± 0.004 |
| PubMed | UGS | 70% | 76.840 ± 1.570 | 70.00/70.00 | 5,478,657/5,478,657 | 0.113 ± 0.007 |
| PubMed | Random pruning | 90% | 78.747 ± 0.449 | 90.00/90.00 | 6,666,567/6,666,567 | 0.106 ± 0.004 |
| PubMed | DropEdge | 90% | 79.367 ± 0.294 | 90.00/100.00 | 6,666,567/7,260,455 | 0.110 ± 0.005 |
| PubMed | UGS | 90% | 79.187 ± 0.971 | 90.00/90.00 | 6,666,567/6,666,567 | 0.107 ± 0.006 |
| Flickr | Full GCN | full | 45.551 ± 0.976 | 100.00/100.00 | 70,219,426/70,219,426 | 0.189 ± 0.017 |
| Flickr | Full GAT | full | 45.773 ± 0.331 | 100.00/100.00 | 70,219,426/70,219,426 | 0.075 ± 0.018 |
| Flickr | Full GraphSAGE | full | 47.716 ± 0.292 | 100.00/100.00 | 507,462,384/507,462,384 | 0.026 ± 0.004 |
| Flickr | Random pruning | 70% | 44.751 ± 0.665 | 70.00/70.00 | 51,054,680/51,054,680 | 0.140 ± 0.015 |
| Flickr | DropEdge | 70% | 44.671 ± 0.631 | 70.00/100.00 | 51,054,680/70,219,426 | 0.145 ± 0.015 |
| Flickr | UGS | 70% | 42.343 ± 0.000 | 70.00/70.00 | 51,054,680/51,054,680 | 0.019 ± 0.015 |
| Flickr | Random pruning | 90% | 45.368 ± 0.763 | 90.00/90.00 | 63,831,130/63,831,130 | 0.173 ± 0.012 |
| Flickr | DropEdge | 90% | 45.271 ± 0.979 | 90.00/100.00 | 63,831,130/70,219,426 | 0.171 ± 0.020 |
| Flickr | UGS | 90% | 43.934 ± 0.960 | 90.00/90.00 | 63,831,130/63,831,130 | 0.076 ± 0.018 |

:::
