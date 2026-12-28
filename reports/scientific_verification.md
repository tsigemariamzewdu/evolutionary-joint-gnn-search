# Scientific verification before the Mac run

**Decision.** A healthy, tuned simple baseline and a transparent accuracy–MAC trade-off are the two primary checks. Use the [prioritized execution plans](prioritized_execution_plans.md) to select the scope before opening any extension test scores. Corrected UGS is a separately labeled comparator with its own diagnostic requirements. [Baseline comparison details](baseline_comparison_details.md)

## The exact 873-entry default matrix

| Tier | Dataset(s) | Design | Entries | Executable |
|---|---|---|---:|---:|
| 1 | Cora, CiteSeer, PubMed, Flickr | 4 × 12 method labels × 3 validation seeds. One label per dataset refers to upstream UGS evidence. | 144 | 132 |
| 2 | Cora, CiteSeer, PubMed | 3 × 7 methods × 3 validation seeds at 70%, 20 candidates per search or tuning job. | 63 | 63 |
| 3 | Cora | 16 × 30 locked seeds at a 70% budget, 40 candidates per search or tuning sweep. | 480 | 480 |
| 4 | Flickr and ogbn-arxiv | 2 × 5 × 15 locked entries at 20%. The 75 arXiv entries refer to its separate historical study. | 150 | 75 |
| 5 | Cora | 12 × 3 validation-only sensitivity entries at 70%, 40 evaluations where applicable. | 36 | 36 |
| **Total** | | | **873** | **786** |

Tier 1 seeds are 8101–8103, Tier 2 and 5 seeds 8111–8113, Tier 3 seeds 8201–8230, and Tier 4 seeds 8301–8315. The full 15-seed Cora alternative uses 8201–8215. Exact method-by-seed records are in [the matrix](experiment_matrix.csv). [Default YAML](../configs/extension/journal_v1.yaml) · [Full 15-seed YAML](../configs/extension/journal_minimum_v1.yaml) · [Planning rules](../src/joint_gnn_search/experiments/extension_protocol.py#L195)

## Exact Cora locked method matrix

Every row runs on **Cora public split** with **15 / 30 evaluation seeds**, at a common **70% budget** of **3,695 of 5,278 unique undirected edges**. Full inference uses 5,278 edges. The objective/cap field **Op** denotes the operator-aware MAC estimate, with the common ceiling from a two-layer width-64 GCN at 3,695 edges. Historical reuse is **context only for every row**. No frozen score supplies an extension seed outcome.

**Grammar** means 2–4 message-passing layers, each independently GCN/GAT/SAGE, width 16/32/64, dropout 0/0.3/0.5, and a residual gene at depth ≥3. There are 2,025 encodings before filtering by the cost ceiling. **Tuned GCN/GAT/SAGE** use homogeneous layers from that grammar and sample learning rate {0.005, 0.01, 0.02} and weight decay {0.0005, 0.005}. **Fixed GCN** is two layers, width 64, dropout 0.5. For all rows the final fit has **200 epochs max / 50 patience**, selecting a checkpoint by validation loss. Candidates and UGS discovery rounds have **60 max / 15 patience**. A cache-miss teacher has **200 max / 50 patience**. [Architecture grammar](../src/joint_gnn_search/models/architecture.py#L100) · [Training and tuning](../src/joint_gnn_search/experiments/extension_fit.py#L165)

| Method identifier | Inference / training retention | GNN or search space | Population / generations | Candidate or discovery fits | Teacher | Objective | GNN fits 15 / 30 |
|---|---|---|---|---|---|---|---:|
| `tuned_gcn` | 100 / 100% | Tuned GCN | None | 40 once per dataset | — | Validation accuracy under Op cap | 55 / 70 |
| `tuned_gat` | 100 / 100% | Tuned GAT | None | 40 once per dataset | — | Validation accuracy under Op cap | 55 / 70 |
| `tuned_sage` | 100 / 100% | Tuned SAGE | None | 40 once per dataset | — | Validation accuracy under Op cap | 55 / 70 |
| `random_pruning` | 70 / 70% | Tuned GCN, exact uniform graph per seed | None | 40 once per dataset | — | Validation accuracy under Op cap | 55 / 70 |
| `dropedge` | 100 / 70% | Tuned GCN, epoch-wise edge resampling | None | 40 once per dataset | — | Validation accuracy under full-inference Op cap | 55 / 70 |
| `ugs_local_nonnegative_v1` | 70 / 70% final | Fixed GCN plus edge/weight mask discovery | None | 7 rewind-and-mask training rounds per seed, larger graphs within rounds | — | Exact edge target, local mask objective, Op reported | 120 / 240 |
| `dspar_exact_budget_local` | 70 / 70% | Fixed weighted GCN | None | 0 | — | Exact edge target, Op reported | 15 / 30 |
| `cosine_ranked_forest` | 70 / 70% | Fixed GCN, cosine forest and ranked optional edges | None | 0 | — | Exact edge target, Op reported | 15 / 30 |
| `learned_ranked_forest` | 70 / 70% | Fixed GCN, learned forest and ranked optional edges | None | 0 | Shared | Exact edge target, Op reported | 15 / 30 |
| `cosine_joint_operator` | 70 / 70% | Grammar plus cosine forest and optional-mask search | 10 / steady-state | 40 per seed | — | Validation error and Op | 615 / 1,230 |
| `learned_forest_joint_nsga2` | 70 / 70% | Grammar plus learned forest and optional-mask search | 10 / steady-state | 40 per seed | Shared | Validation error and Op | 615 / 1,230 |
| `learned_joint_random` | 70 / 70% | Same grammar/graph space, random proposals | 10 kept internally / no parent selection | 40 per seed | Shared | Validation error and Op at final selection | 615 / 1,230 |
| `learned_fixed_graph_architecture` | 70 / 70% | Grammar with frozen learned ranked graph | 10 / steady-state | 40 per seed | Shared | Validation error and Op | 615 / 1,230 |
| `graph_only` | 70 / 70% | Fixed GCN, cosine forest and optional-mask search | 10 / steady-state | 40 per seed | — | Validation error and Op | 615 / 1,230 |
| `architecture_only` | 100 / 100% | Grammar on full graph | 10 / steady-state | 40 per seed | — | Validation error and Op | 615 / 1,230 |
| `joint_without_repair` | 70 / 70% | Grammar plus mask search, exact size with no protected forest | 10 / steady-state | 40 per seed | — | Validation error and Op | 615 / 1,230 |
| Shared teacher burden | 100 / 100% | Fixed GCN teacher | None | Once per dataset and seed | Four method consumers | Validation-loss checkpoint | 15 / 30 |

A steady-state search has **no fixed generation count**. Ten distinct candidates fill the initial population. Thirty further distinct evaluations each update it. A duplicate proposal consumes no fit and every fifth proposal attempt switches to a random draw. Diversity windows are telemetry, not generations. The random control follows the same exact unique-evaluation stopping rule. [Search loop](../src/joint_gnn_search/experiments/extension_search.py#L176)

| Cold-start workload | 15 seeds | 30 seeds |
|---|---:|---:|
| Seven search methods × 40 unique candidate fits × seeds | 4,200 | 8,400 |
| Five tuning sweeps × 40 fits | 200 | 200 |
| Local UGS mask optimization, seven rounds per seed | 105 | 210 |
| Final GNN fits | 240 | 480 |
| Shared full-graph teacher fits | 15 | 30 |
| **Total training operations** | **4,760** | **9,320** |
| **Upper bound on training epochs** | **321,300** | **630,600** |

Counts assume complete jobs, one execution of each cached tuning sweep and teacher, and no failed retries. An operation is a training invocation or mask-training round. Its wall time varies with graph, operator, width, and early stopping. A UGS discovery round and a short candidate fit count as separate operations. [Mask rewind and rounds](../src/joint_gnn_search/training/ugs.py#L215)

## How the key comparisons stay interpretable

The [controlled-comparison CSV](controlled_comparisons.csv) records A–E. A versus B changes the edge-scoring source and therefore the fixed forest and rank-driven repair, while matching the budget, architecture grammar, objective, training schedule, split, and final selector. B versus D changes only the proposal policy conditional on that common feasible space. B versus C holds teacher, forest and grammar fixed, and tests access to optional-edge evolution versus one ranked graph. C’s candidate population competes on one graph, so its trajectory is expected to differ. B versus E is an end-to-end benchmark. E uses the full graph, homogeneous GCN architectures, a 40-fit tuning sweep shared across seeds, and a validation-accuracy selector with cost/validation-loss tie breakers. B searches per seed, so equal candidate counts do not imply equal total computation.

The teacher uses training labels for updates and validation labels only for checkpoint selection. All-node features and original topology are available transductively. Edge scores are the dot product of the two endpoint class-probability vectors. The fitting interface receives only train/validation supervision. The test-target accessor is invoked after final retraining and the recorded test-boundary marker, solely for the selected model. Test accuracy cannot influence masks, tuning, checkpoint choice or Pareto candidate selection in the extension. [Teacher cache and supervision](../src/joint_gnn_search/experiments/extension_fit.py#L189) · [Final test boundary](../src/joint_gnn_search/experiments/extension_fit.py#L434)

## Pareto outputs

- `*_validation_fronts.{pdf,svg,csv}` shows candidate clouds for the lowest available archived search seed in a stratum. Crosses mark candidates on the optimizer’s validation front. All archived seeds remain in `validation_candidates.csv`. The plot x-axis is operator MACs, so a proxy-objective front is identified by its selection definition in the CSV. Tuned baselines enter the final cross-method plot via their chosen models.
- `*_pareto.{pdf,svg,csv}` shows individual seed outcomes faintly and all complete method means. Diamonds denote nondominated means and circles denote dominated means. In full Cora and Plans A–C this includes tuned GCN, GAT and GraphSAGE, random pruning, DropEdge, cosine evolutionary search, learned ranked forest, learned equal-budget random search and learned evolution. The full matrix also contains local DSpar and diagnostic-gated local UGS. The historical proxy-based search appears in a separate validation sensitivity tier. Labels must indicate that the locked cosine joint variant uses the new operator objective. Dominated valid proposed solutions remain visible. A partially filled frontier describes available methods only.
- `*_hypervolume` and `*_best_accuracy` show validation trajectories versus unique candidate evaluations. Mean and sample SD are computed across available seeds for each method, evaluation count and objective definition. Hypervolume minimizes `(1 − validation accuracy, candidate cost / ceiling)` with reference `(1, 1.05)`. The ceiling is fixed within the dataset and cost definition. Do not compare absolute hypervolume across objective definitions or incomplete cohorts as if their units were interchangeable. Final-model Pareto points are descriptive and use locked test accuracy only within locked strata. Dedicated retention, connectivity, paired-difference, accuracy-distribution, and compute-tradeoff figures have matching CSV data.
- `pareto_dominance.csv` lists matched-seed denominators and directional dominance frequencies. See paired bootstrap intervals in the statistics report for uncertainty on mean differences. Each Pareto point compares accuracy and cost without collapsing them to one win score. [Point construction](../src/joint_gnn_search/experiments/extension_analysis.py#L209) · [Figure generation](../src/joint_gnn_search/experiments/extension_figures.py#L13)
