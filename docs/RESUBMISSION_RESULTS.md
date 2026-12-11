# Completed Resubmission Results

## Audit boundary

- Analysis date: 2026-12-11.
- Frozen decision: D-020, with D-021's approved UGS numerical guard.
- Paired seeds: 3101–3115.
- Completeness: 36/36 baseline cells and 20/20 ablation cells.
- Final outcomes: 840/840 locked seed-level results.
- Dataset grids: Cora 210/210, CiteSeer 210/210, PubMed 210/210, Flickr 210/210.
- Analysis artifact: `results/resubmission_analysis/20261211T182059Z`.
- `analysis.json` SHA-256: `40043d8969f239c0b3104a44c10a09b5eb4e866813a2174c0219181d97d22ff7`.
- generated `tables.md` SHA-256: `ba3c17da388b1eb6a9d8c3cbfcca392d535c1844abcf0d9ad26cc15f45c4ed0f`.
- imported Flickr archive SHA-256: `81eb9598af49dfc053c19b3ef4925dbb763996cba0e917f5d4268a6b2e43fe3c`.

The complete analysis ran without `--allow-incomplete`. Smoke directories were excluded because their manifests do not use `locked_test_once`. Every included record contains exactly one locked test evaluation.

## Primary result

The repaired joint method is statistically superior to all six requested baselines on Flickr at both budgets.

| Budget | Repaired accuracy | Strongest baseline | Baseline accuracy | Paired median gain | Holm $p$ | MP MACs, repaired/baseline |
|---:|---:|---|---:|---:|---:|---:|
| 70% | 49.584 ± 0.570% | Full GraphSAGE | 47.716 ± 0.292% | +1.941 pp | 0.000366 | 41.624M / 507.462M |
| 90% | 50.095 ± 0.532% | Full GraphSAGE | 47.716 ± 0.292% | +2.420 pp | 0.000366 | 53.286M / 507.462M |

All twelve Flickr baseline contrasts have positive rank-biserial effect 1.0 and survive Holm correction. Flickr Win/Tie/Loss is 6/0/0 at each budget.

## Negative transfer boundary

The repaired method does not establish accuracy superiority on the citation graphs.

| Dataset | 70% W/T/L | 90% W/T/L |
|---|---:|---:|
| Cora | 0/1/5 | 0/2/4 |
| CiteSeer | 0/1/5 | 0/0/6 |
| PubMed | 0/2/4 | 0/1/5 |
| Flickr | 6/0/0 | 6/0/0 |

Across all 48 strong-baseline contrasts the aggregate is 12 wins, 7 ties, and 29 losses. The defensible claim is medium-scale Flickr superiority under the frozen local protocol, not universal SOTA dominance.

## Component ablation

At the 70% target, full repair versus joint search without repair is significant only on Cora (median +0.500 pp, Holm $p=0.046649$). CiteSeer (+3.100 pp, $p=0.070679$) and PubMed (+2.100 pp, $p=0.088338$) are positive but nonsignificant; Flickr is a tie (−0.031 pp, $p=0.460211$).

On Flickr, repaired joint search significantly exceeds fixed-GCN sparsification-only search by a paired median 5.365 pp (Holm $p=0.000183$), but full-graph architecture-only search remains 0.766 pp higher in the paired median (Holm $p=0.004028$). Thus joint adaptation supplies the sparse advantage, while repair supplies a graph-validity guarantee rather than a universal predictive gain.

## Representation and cost interpretation

Flickr repaired models have the largest descriptive normalized Dirichlet energy among the requested baselines at both budgets: 0.257 ± 0.106 at 70% and 0.226 ± 0.121 at 90%. This is consistent with greater local representation diversity but is not a causal result and was not included in the accuracy Wilcoxon family.

DropEdge uses sparse graphs only during training and the full graph during validation/test, so its train and inference edge/MAC columns must remain separate. Message-passing MACs are a propagation proxy, not measured wall time, memory traffic, energy, or carbon.

## Manuscript mapping

- Authoritative editable report: `paper/FINAL_MANUSCRIPT.md`.
- Full generated tables and tests: `paper/STATISTICAL_APPENDIX.md`.
- Point-by-point reviewer response: `paper/RESUBMISSION_RESPONSE.md`.
- Editable vector diagram: `paper/figures/joint_chromosome_repair.svg`.
