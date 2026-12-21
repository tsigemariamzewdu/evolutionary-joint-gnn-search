# Phase 2 Revision-Guide Results

Generated only from completed D-022 locked-test cells. Positive outcomes favor the method named as proposed; all tests are paired, two-sided Wilcoxon tests with Pratt zero handling.

## Revised method and component outcomes

| Dataset | Condition | Guidance | Retention | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Isolated nodes |
|---|---|---|---:|---:|---:|---:|---:|
| CiteSeer | architecture_only | ga | 70% | 67.787 ± 3.579 | 2.096 ± 0.423 | 11.499 ± 16.403 | 48.00 |
| CiteSeer | full_repaired_joint | ga | 70% | 67.873 ± 1.927 | 1.926 ± 0.318 | 9.622 ± 11.893 | 48.00 |
| CiteSeer | full_repaired_joint | ga | 90% | 69.040 ± 1.777 | 1.957 ± 0.323 | 12.346 ± 15.303 | 48.00 |
| CiteSeer | joint_without_repair | ga | 70% | 66.233 ± 2.741 | 1.926 ± 0.318 | 3.368 ± 8.277 | 536.27 |
| CiteSeer | sparsification_only | ga | 70% | 70.967 ± 0.594 | 27.663 ± 0.000 | 0.679 ± 0.000 | 48.00 |
| Cora | architecture_only | ga | 70% | 78.973 ± 2.456 | 1.711 ± 0.322 | 5.360 ± 7.344 | 0.00 |
| Cora | full_repaired_joint | ga | 70% | 76.233 ± 1.462 | 1.605 ± 0.265 | 3.057 ± 4.776 | 0.00 |
| Cora | full_repaired_joint | ga | 90% | 78.033 ± 2.102 | 1.641 ± 0.271 | 2.126 ± 4.730 | 0.00 |
| Cora | joint_without_repair | ga | 70% | 76.367 ± 1.323 | 1.655 ± 0.312 | 3.753 ± 5.087 | 217.13 |
| Cora | sparsification_only | ga | 70% | 77.227 ± 0.532 | 22.657 ± 0.000 | 0.717 ± 0.000 | 0.00 |
| Flickr | architecture_only | ga | 70% | 47.023 ± 2.620 | 72.111 ± 19.003 | 204.999 ± 219.463 | 0.00 |
| Flickr | full_repaired_joint | aco | 20% | 45.324 ± 1.512 | 55.052 ± 11.117 | 53.466 ± 43.528 | 0.00 |
| Flickr | full_repaired_joint | ga | 20% | 44.851 ± 1.466 | 53.433 ± 10.056 | 58.529 ± 43.167 | 0.00 |
| Flickr | full_repaired_joint | ga | 70% | 45.247 ± 2.245 | 61.351 ± 11.546 | 182.244 ± 155.222 | 0.00 |
| Flickr | full_repaired_joint | ga | 90% | 45.431 ± 2.952 | 66.473 ± 17.409 | 157.601 ± 188.911 | 0.00 |
| Flickr | joint_without_repair | ga | 70% | 45.498 ± 2.841 | 65.069 ± 17.212 | 183.683 ± 159.047 | 103.80 |
| Flickr | sparsification_only | ga | 70% | 44.361 ± 0.191 | 771.445 ± 0.000 | 51.055 ± 0.000 | 0.00 |
| PubMed | architecture_only | ga | 70% | 77.253 ± 0.823 | 11.897 ± 1.486 | 14.188 ± 19.809 | 0.00 |
| PubMed | full_repaired_joint | ga | 70% | 76.727 ± 1.303 | 12.566 ± 2.538 | 14.168 ± 15.259 | 0.00 |
| PubMed | full_repaired_joint | ga | 90% | 77.447 ± 0.831 | 12.888 ± 2.603 | 8.141 ± 13.429 | 0.00 |
| PubMed | joint_without_repair | ga | 70% | 76.413 ± 1.557 | 12.566 ± 2.538 | 3.983 ± 7.572 | 3099.40 |
| PubMed | sparsification_only | ga | 70% | 78.160 ± 0.490 | 165.493 ± 0.000 | 5.479 ± 0.000 | 0.00 |

## Revised method versus six strong baselines

| Dataset | Retention | Comparator | p | Holm p | Median delta (pp) | Rank-biserial | +/=/- |
|---|---:|---|---:|---:|---:|---:|:---:|
| Cora | 70% | full_gcn | 0.000651666 | 0.0026001 | -4.400 | -1.000 | - |
| Cora | 70% | full_gat | 0.000183105 | 0.000915527 | -2.000 | -0.967 | - |
| Cora | 70% | full_sage | 6.10352e-05 | 0.000366211 | -3.700 | -1.000 | - |
| Cora | 70% | random_pruning | 0.00132308 | 0.00264615 | -1.800 | -0.962 | - |
| Cora | 70% | dropedge | 0.000650024 | 0.0026001 | -4.700 | -1.000 | - |
| Cora | 70% | ugs | 0.977317 | 0.977317 | 0.000 | 0.010 | = |
| Cora | 90% | full_gcn | 0.000803313 | 0.00326655 | -2.500 | -0.983 | - |
| Cora | 90% | full_gat | 0.73322 | 0.73322 | 0.700 | -0.100 | = |
| Cora | 90% | full_sage | 0.00146328 | 0.00438983 | -1.200 | -0.933 | - |
| Cora | 90% | random_pruning | 0.000653311 | 0.00326655 | -1.900 | -1.000 | - |
| Cora | 90% | dropedge | 6.10352e-05 | 0.000366211 | -3.300 | -1.000 | - |
| Cora | 90% | ugs | 0.00412051 | 0.00824102 | -1.400 | -0.842 | - |
| CiteSeer | 70% | full_gcn | 6.10352e-05 | 0.000366211 | -3.100 | -1.000 | - |
| CiteSeer | 70% | full_gat | 0.0647481 | 0.0647481 | -2.100 | -0.581 | = |
| CiteSeer | 70% | full_sage | 0.000801354 | 0.00261324 | -3.500 | -0.983 | - |
| CiteSeer | 70% | random_pruning | 0.0114567 | 0.0229135 | -1.200 | -0.771 | - |
| CiteSeer | 70% | dropedge | 0.000653311 | 0.00261324 | -3.800 | -1.000 | - |
| CiteSeer | 70% | ugs | 0.000305176 | 0.00152588 | 2.900 | 0.950 | + |
| CiteSeer | 90% | full_gcn | 0.000183105 | 0.00109863 | -2.400 | -0.967 | - |
| CiteSeer | 90% | full_gat | 0.569983 | 1 | -0.700 | -0.167 | = |
| CiteSeer | 90% | full_sage | 0.00260556 | 0.0104223 | -1.600 | -0.883 | - |
| CiteSeer | 90% | random_pruning | 0.00284874 | 0.0104223 | -1.300 | -0.905 | - |
| CiteSeer | 90% | dropedge | 0.000975481 | 0.00487741 | -2.400 | -0.967 | - |
| CiteSeer | 90% | ugs | 0.532047 | 1 | 0.700 | 0.183 | = |
| PubMed | 70% | full_gcn | 0.000653311 | 0.00391 | -2.500 | -1.000 | - |
| PubMed | 70% | full_gat | 0.00236236 | 0.00944946 | -1.100 | -0.892 | - |
| PubMed | 70% | full_sage | 0.513316 | 1 | 0.100 | 0.200 | = |
| PubMed | 70% | random_pruning | 0.00894351 | 0.0268305 | -1.500 | -0.767 | - |
| PubMed | 70% | dropedge | 0.000651666 | 0.00391 | -2.400 | -1.000 | - |
| PubMed | 70% | ugs | 0.569827 | 1 | -0.500 | -0.167 | = |
| PubMed | 90% | full_gcn | 0.000651666 | 0.00325012 | -2.100 | -1.000 | - |
| PubMed | 90% | full_gat | 0.0690879 | 0.0690879 | -0.600 | -0.533 | = |
| PubMed | 90% | full_sage | 0.033148 | 0.0662959 | 0.500 | 0.625 | = |
| PubMed | 90% | random_pruning | 6.10352e-05 | 0.000366211 | -1.300 | -1.000 | - |
| PubMed | 90% | dropedge | 0.000650024 | 0.00325012 | -1.900 | -1.000 | - |
| PubMed | 90% | ugs | 0.00108656 | 0.00325968 | -2.100 | -0.958 | - |
| Flickr | 70% | full_gcn | 0.678772 | 1 | -1.183 | -0.133 | = |
| Flickr | 70% | full_gat | 0.389404 | 1 | -1.277 | -0.267 | = |
| Flickr | 70% | full_sage | 0.00410545 | 0.0205272 | -3.545 | -0.886 | - |
| Flickr | 70% | random_pruning | 0.524475 | 1 | -0.264 | 0.200 | = |
| Flickr | 70% | dropedge | 0.359131 | 1 | -0.394 | 0.283 | = |
| Flickr | 70% | ugs | 0.000722919 | 0.00433751 | 1.967 | 1.000 | + |
| Flickr | 90% | full_gcn | 0.846924 | 1 | -0.430 | -0.067 | = |
| Flickr | 90% | full_gat | 0.670066 | 1 | -1.587 | -0.125 | = |
| Flickr | 90% | full_sage | 0.0102539 | 0.0615234 | -3.052 | -0.733 | = |
| Flickr | 90% | random_pruning | 0.934082 | 1 | -0.426 | -0.033 | = |
| Flickr | 90% | dropedge | 0.846924 | 1 | -0.309 | -0.067 | = |
| Flickr | 90% | ugs | 0.151428 | 0.757141 | 0.524 | 0.433 | = |

## Revised component ablation

| Dataset | Retention | Comparator | p | Holm p | Median delta (pp) | Rank-biserial | +/=/- |
|---|---:|---|---:|---:|---:|---:|:---:|
| Cora | 70% | architecture_only | 0.00758605 | 0.0227582 | -3.000 | -0.783 | - |
| Cora | 70% | sparsification_only | 0.021277 | 0.042554 | -1.000 | -0.675 | - |
| Cora | 70% | joint_without_repair | 0.733012 | 0.733012 | -0.400 | -0.100 | = |
| CiteSeer | 70% | architecture_only | 0.934082 | 0.934082 | -1.500 | -0.033 | = |
| CiteSeer | 70% | sparsification_only | 0.000653311 | 0.00195993 | -2.800 | -1.000 | - |
| CiteSeer | 70% | joint_without_repair | 0.106995 | 0.213989 | 1.600 | 0.483 | = |
| PubMed | 70% | architecture_only | 0.476665 | 0.953331 | 0.000 | -0.253 | = |
| PubMed | 70% | sparsification_only | 0.00120081 | 0.00360242 | -1.300 | -0.950 | - |
| PubMed | 70% | joint_without_repair | 0.609163 | 0.953331 | -0.400 | 0.150 | = |
| Flickr | 70% | architecture_only | 0.0479126 | 0.143738 | -1.524 | -0.583 | = |
| Flickr | 70% | sparsification_only | 0.25238 | 0.504761 | -0.264 | 0.350 | = |
| Flickr | 70% | joint_without_repair | 0.890381 | 0.890381 | 0.305 | -0.050 | = |

## Flickr 80%-sparsity ACO ablation

| Dataset | Retention | Comparator | p | Holm p | Median delta (pp) | Rank-biserial | +/=/- |
|---|---:|---|---:|---:|---:|---:|:---:|
| Flickr | 20% | ga | 0.276855 | 0.276855 | 1.331 | 0.333 | = |

## Feasibility boundary

The cosine maximum spanning forest limits maximum sparsity to 50.17% on Cora, 36.53% on CiteSeer, 55.52% on PubMed, and 80.16% on Flickr. The requested 90% sparsity is infeasible on all four datasets without dropping protected observed edges or inventing new edges.

## Completeness

Complete revision cells: 22/22.
