# Response to Resubmission Comment

Dear reviewer,

Thank you for the detailed recommendations. We rebuilt the comparative evaluation under a protocol frozen before inspecting the new locked-test results. Every requested dataset, baseline, metric, seed, statistical test, ablation, diagram, and complexity item is now included. We report all outcomes, including those that do not favor our method.

## Point-by-point response

| Reviewer request | Revision completed | Where reported | Outcome |
|---|---|---|---|
| Compare with full-graph GCN, GAT, and GraphSAGE | Added common two-layer, 64-channel full-graph references | Manuscript §§3.5, 5.1; Tables 2–3 | Completed on all four datasets with 15 seeds |
| Add Random Edge Pruning | Added static symmetric random pruning at exact 70% and 90% edge retention | §§3.5, 5.1–5.3 | Completed |
| Add DropEdge | Added a paper-faithful implementation with per-epoch resampling and full-graph inference; training/inference costs are separated | §§2.2, 3.5, 5.1–5.2 | Completed |
| Add UGS | Added a declared modern reimplementation with differentiable graph/weight masks, iterative pruning, rewinding, and sparse retraining | §§2.2, 3.5, 5.1–5.2 | Completed |
| Evaluate Cora, CiteSeer, PubMed, and a medium graph | Added all three Planetoid datasets and Flickr with official fixed splits | §4.2; Table 1 | All four grids completed |
| Match edge sparsity and message-passing MAC budgets | Used exact 70%/90% edge targets and a hard fixed-GCN message-passing-MAC ceiling for every searched sparse architecture | §§3.2, 4.3 | No completed proposed candidate exceeds its ceiling |
| Report test accuracy, retention, MACs, and over-smoothing | Added mean ± sample SD accuracy, train/inference retention, train/inference MP MACs, and normalized Dirichlet energy | §§3.6, 5.1–5.2; Tables 2–3 | Completed for every method/dataset/budget cell |
| Use at least 15 seeds | Used paired seeds 3101–3115 for every cell | §4.3 | 840 locked seed-level outcomes; all complete |
| Add Wilcoxon $p<0.05$ Win/Tie/Loss evidence | Added paired two-sided Wilcoxon tests with Pratt zeros, Holm correction, median paired effects, rank-biserial effects, and Win/Tie/Loss | §5.3; Tables 4–5; `STATISTICAL_APPENDIX.md` | Flickr: 6/0/0 at both budgets; all 12 corrected wins are significant |
| Add four-row component ablation | Added architecture-only, sparsification-only, joint without repair, and full repaired joint search | §5.4; Tables 6–7 | Completed on all four datasets with 15 paired seeds |
| Add chromosome and connectivity-repair vector diagram | Added an editable SVG separating edge-mask and architecture genes and showing the mandatory spanning forest | §3.3; Figure 1; `figures/joint_chromosome_repair.svg` | Completed |
| Add formal Big-O complexity | Added forest, repair, outer-search, candidate-training, and storage bounds | §3.7 | Completed |

## Main new result

On Flickr, the repaired joint method significantly outperforms every requested locally executed baseline at both sparse budgets:

- **70% retention:** 49.584 ± 0.570% accuracy; paired median gain over the strongest baseline, full GraphSAGE, of **1.941 percentage points**, Holm-adjusted $p=0.000366$.
- **90% retention:** 50.095 ± 0.532% accuracy; paired median gain over full GraphSAGE of **2.420 points**, Holm-adjusted $p=0.000366$.
- Message-passing MACs are **41.62M** and **53.29M**, compared with **70.22M** for full GCN/GAT and **507.46M** for full GraphSAGE.

The Flickr Win/Tie/Loss score is **6/0/0 at 70%** and **6/0/0 at 90%**. Rank-biserial effect size is 1.0 for every Flickr comparator contrast.

## Evidence boundary

The same superiority does not occur on Cora, CiteSeer, or PubMed. We therefore revised the manuscript to state a statistically significant medium-scale Flickr result, not universal SOTA dominance. Connectivity repair guarantees component preservation but significantly improves accuracy over unrepaired joint search only on Cora. GASSIP and EGNAS remain published, unmatched context rather than falsely labelled local reproductions.

We respectfully request re-evaluation of the revised submission because every requested experimental and presentation requirement has now been implemented and documented.
