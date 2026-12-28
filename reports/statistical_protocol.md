# Statistical protocol

## What is paired

Every test row uses the same frozen run configuration and group of tier, dataset, target retention and stage. A pair needs the same outer seed, dataset fingerprint, split fingerprint and feature preprocessing. The record and test-boundary hashes must verify. Pilot rows are validation-only. The historical audit never imports an outcome into extension statistics. New seeds give repeated model fits on public or official test splits that the team has already seen in prior studies. Report the study as a predeclared, seed-level confirmation on those splits. Generalization to unseen datasets, splits or datasets outside the experiment requires separate evidence. [Job identity](../src/joint_gnn_search/experiments/extension_protocol.py#L117) · [Record validation](../src/joint_gnn_search/experiments/extension_records.py#L116) · [Pairing](../src/joint_gnn_search/experiments/extension_analysis.py#L131)

## Predeclared families

Each family is corrected separately within each dataset, target retention, tier and metric. Accuracy in percentage points and `operator_v1` MAC savings are distinct outcome families. Which method pair is active is set by the predeclared run configuration, before scores. For compactness, **L** is `learned_forest_joint_nsga2`, **C** is `cosine_joint_operator`, and **R** is `learned_ranked_forest`.

| Family ID | Directed pairs | Active in full Cora locked schedule |
|---|---|---|
| `joint_vs_baselines` | L versus each of `tuned_gcn`, `tuned_gat`, `tuned_sage`, `random_pruning`, `dropedge` | All five |
| `cosine_joint_vs_baselines` | C versus the same five | All five |
| `local_ugs` | L versus `ugs_local_nonnegative_v1` | One, subject to diagnostic eligibility |
| `local_dspar` | L versus `dspar_exact_budget_local` | One |
| `forest_vs_heuristics` | R versus each of `random_fixed`, `cosine_ranked`, `cosine_ranked_forest`, `learned_ranked`, `dspar_exact_budget_local` | Cosine ranked forest and local DSpar |
| `scoring` | L versus C; `learned_joint_protocol` versus `cosine_joint_protocol` | L versus C |
| `evolution_vs_random` | L versus `learned_joint_random`; C versus `cosine_joint_random` | L versus learned random |
| `optional_edge_search` | L versus `learned_fixed_graph_architecture`; L versus R; C versus `graph_only`; C versus `architecture_only` | All four |
| `repair` | C versus `joint_without_repair` | One |
| `objective` | L versus `learned_joint_protocol`; C versus `cosine_joint_protocol` | Validation sensitivity only in the default matrix |

The full Cora schedule therefore declares **21 pairs per metric**, or up to **42 corrected results** if all pairs are complete and diagnostics permit. Core Plans A and B declare **15 pairs per metric**, or up to **30 corrected results per complete dataset**. Under the standard full schedule, the nonnegative local UGS family stays separate from both simple-baseline families. The UGS-free view omits that comparator entirely without reducing any other family's comparison count. Tier 4 has its own forest comparisons and no joint search. [Exact comparison mapping](../src/joint_gnn_search/experiments/extension_protocol.py#L70)

## Inference and uncertainty

- Two-sided Wilcoxon signed-rank with SciPy's method selection and Pratt handling of zeros. An all-zero paired difference returns (p=1). Tied absolute differences use standard rank handling. The signed matched-pairs rank-biserial effect uses the nonzero paired differences. For accuracy, positive means the proposed method is more accurate. For MACs, positive means it uses fewer theoretical MACs.
- Holm adjust (p) within each declared family. Win or loss requires adjusted (p<0.05) and the corresponding signed effect. An equals sign means a nonsignificant difference in that family. It does not establish equivalence or noninferiority.
- Report (n), seed-level means and sample SD, median difference, rank-biserial effect size, and a deterministic 5,000-resample paired percentile bootstrap interval for the mean difference. That interval is descriptive and has no Holm adjustment. Show accuracy and resource differences separately. An accuracy win with higher cost and a cost win with lower accuracy are trade-offs. An observed Pareto point or dominance fraction is descriptive unless supported by a clearly specified separate inferential claim.
- A family requires every declared pair for every hypothesis within that family and at least 15 pairs per comparison. Missing and failed jobs remain visible. A UGS method group with any verified single-class seed is withheld from the principal frontier. Its statistical family is withheld, with the underlying seed and diagnostic retained. No user-level dataset, method or seed filters are allowed for standard analysis on a frozen manifest. The fixed-method UGS-free profile has a named exclusion ledger and keeps all other completed and failed dispositions. [Tests and completeness rules](../src/joint_gnn_search/experiments/extension_analysis.py#L131) · [Statistical implementation](../src/joint_gnn_search/metrics/statistics.py#L26)

## Seed and access schedules

Tier 1 validation uses 8101–8103. Tier 2 and 5 validation use 8111–8113. The matched-runtime pilot uses validation seeds 8111–8112. Locked Cora and the optional plans use the inclusive range 8201–8230 for 30, or 8201–8215 for a separately declared 15-seed plan. The 20%-retention medium-scale tier uses 8301–8315. The five shared tuning sweeps use 8100 with index-derived fit seeds. Within a search seed, candidate training uses the outer seed plus 100,000 plus the unique candidate index, modulo (2^{32}). The teacher and final retrain use the outer seed. New result directories bind the chosen config to its recorded source, environment and device. [Seed manifests](../configs/extension/journal_v1.yaml) · [Search and retraining](../src/joint_gnn_search/experiments/extension_fit.py#L350)

Running both scopes before deciding would expose outcomes twice and compromise the pre-run choice. Choose once from machine availability, validation-only wall time and failure diagnostics. Continue that chosen scope; if it remains incomplete, report it as incomplete. An interrupted 30-seed family cannot be relabeled as a completed 15-seed family. [Runtime-only choice procedure](prioritized_execution_plans.md)
