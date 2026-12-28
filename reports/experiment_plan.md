# Experiment plan

The goal is to determine whether the learned forest and joint evolution each improve the accuracy–compute trade-off against healthy, tuned alternatives. Select a locked schedule before opening results and use the Mac for all observations within a reported comparison. The fresh training seeds reuse known public splits, so this is a controlled replication on those splits.

| Tier | Scope | Planned entries | Training boundary |
|---|---|---:|---|
| 0 | Environment, historical inventory, feasibility, manifests | 0 | Read-only audit of existing records |
| 1 | Fixed/tuned GCN, GAT and GraphSAGE, random pruning, DropEdge, local UGS variants, local DSpar, upstream UGS references | 144 | 132 executable validation-only jobs across four datasets, 12 reference placeholders |
| 2 | Tuned GCN, cosine and learned ranking, cosine and learned evolution, equal-budget random search and fixed learned graph | 63 | Validation-only, Cora first, then CiteSeer and PubMed |
| 3 | Cora locked baseline, scoring, evolutionary and component comparisons at 70% with 40 unique candidate evaluations per search | 480 | 30 paired fresh seeds. Predeclared 15-seed schedule is an alternative with 240 jobs |
| 4 | Aggressive 20% retention on Flickr and ogbn-arxiv | 150 | 75 executable Flickr jobs, 75 arXiv placeholders for the separate historical protocol |
| 5 | Selection, cost definition and ranking/search sensitivity | 36 | Cora validation-only |

The first two-day priority is the Cora Tier 1 and Tier 2 validation pilot, a targeted raw-Flickr UGS check, and the Cora locked comparison under the longest feasible predeclared seed schedule. Cora Tier 2 has 21 jobs and 12 candidate-search jobs at 20 evaluations. Use pilot timing and available time to choose the 15- or 30-seed locked schedule **before opening any extension test result**. A partially completed 30-seed family remains incomplete. A 15-seed result is eligible under the earlier minimum when all 15 seed pairs are present, and must be labeled below the 30-run target. Medium-scale results and extra sensitivity are useful when time allows.

## Feasibility and model budgets

Each graph stores simple undirected input edges after dropping explicit input self-loops. At retention `r`, the kept count is `round_half_up(r × M)`. In a graph with `N` vertices and `C` components a protected maximum spanning forest contains `N - C` edges. Every graph containing it and using only original edges has exactly the original component partition. Thus the minimum retention is `(N-C)/M`; original isolated vertices remain isolated. A 20% protected experiment is feasible on Flickr because its floor is about 19.84%. The full feasibility grid is exported for 100%, 90%, 70%, 50%, 30%, 20% and 10%; arXiv requires verification from its own graph preparation.

| Graph | Nodes | Input undirected edges | Forest edges | Minimum retention |
|---|---:|---:|---:|---:|
| Cora | 2,708 | 5,278 | 2,630 | 49.83% |
| CiteSeer | 3,327 | 4,552 | 2,889 | 63.47% |
| PubMed | 19,717 | 44,324 | 19,716 | 44.48% |
| Flickr | 89,250 | 449,878 | 89,249 | 19.84% |
| ogbn-arxiv | 169,343 | Historical protocol | Verify on Mac | Verify on Mac |

For the main search, the ceiling equals the operator estimate for a two-layer width-64 GCN at the common retention target. `ceiling_scale` permits independently frozen cost-ceiling sensitivities. The `protocol_v1` alternatives use the instructor’s `L(N d_h² + M' d_h)` expression and its corresponding GCN ceiling. Both costs are stored per candidate and per selected model. Pareto plots use `operator_v1` consistently.

Let `a,b` be a layer’s input and output widths and `D=2M'` the directed message count. GCN counts `Nab+(D+N)b`, GraphSAGE counts `2Nab+Da`, and GAT counts `Nab+(D+N)b+2Nb`. GAT’s total width `b` sums the heads, and the two endpoint dot products account for the last term. GraphSAGE’s aggregation precedes its separate self and neighbor projections. Bias, normalization, averaging division, softmax, activations, residual additions, masking overhead and indexing are outside this estimator. Residual additions are tabulated independently. The calculation is a theoretical inference proxy. UGS runs with dense masked weights, so zero weights earn no dense-kernel MAC savings. Synchronized timing separately measures the implemented forward path.

## Search and controls

- The teacher is a full-graph width-64 GCN fit with train labels and a validation-loss checkpoint. Student scores use the dot product of the two endpoint probability vectors for observed edges only. Cosine uses zero for zero-norm endpoints and min–max normalization with zero for a constant score vector. Ties use canonical edge order. Teacher fitting is shared across compatible seed/method jobs.
- Kruskal sorts edges by score with canonical ties. Repair adds high-scoring missing optional edges or removes low-scoring selected optional edges until the exact budget holds. Every protected edge is decoded automatically. Initial rank-based and random feasible candidates are followed by steady-state NSGA-II. A periodic random proposal supports exploration. Duplicate encodings get no additional fit. The random-search control uses the same decoding, grammar, budgets, fit schedules, cost and final selector.
- Candidate fitness is validation error and MACs. Select the least expensive nondominated candidate within 0.005 validation accuracy of the feasible front’s best accuracy. Ties prefer higher accuracy and then a fixed encoding digest. Historical equal-weight compromise remains a separate control.
- Tuned GCN/GAT/GraphSAGE, random pruning and DropEdge use a validation grid of feasible architectures and optimizer settings at the declared search budget. A single tuning seed per method/settings is reused across outer evaluation seeds. The same number of candidate evaluations is available for tuning and search, with different amortized effort because evolution runs per seed. Fixed GCN, rank-based pruning, DSpar and UGS use explicitly different selection procedures and are labeled accordingly.
- The candidate-edge sensitivity is `O(M ℓ)` scoring for feature/probability width `ℓ`, `O(M log M)` sorting and `O(M α(N))` Kruskal union-find. Decoding and exact repair are linear in optional chromosome length. Existing pairwise NSGA-II sorting is quadratic in the population size for a fixed number of objectives. Candidate fitting is timed separately from search, teacher fitting and graph construction.

## Statistical comparisons

Pair only identical dataset fingerprints, splits, retention targets, configurations, and seed IDs. Two-sided Wilcoxon with Pratt zero handling. Holm correction is applied to the predefined methods present in the frozen config within each tier/dataset/retention/family/metric. Equal differences use `p=1`. Accuracy effects are percentage points; operator-MAC effects use positive savings as the favorable direction. Report sample SD, median paired difference, rank-biserial effect size and deterministic paired percentile bootstrap intervals for mean differences. The bootstrap interval is descriptive and is not Holm-adjusted. `=` means no significant difference under this test. Descriptive Pareto fronts never constitute a statistical equivalence claim.

Candidate fronts and search curves use validation scores only. Hypervolume compares error and cost divided by the frozen ceiling, with fixed minimum-oriented reference `(1, 1.05)` shared within a cost definition; the 5% margin encloses the feasible cost boundary. Test figures use one preselected final model per seed. Method-mean and seed-level points are separate. Report dominant seed fractions and the comparator coverage.

## How to interpret each possible outcome

- Learned ranked forest versus a matched cosine forest estimates the effect of task-aware scores at fixed model and edge count.
- Learned versus cosine evolution holds objective, budget and selector fixed and tests the value of scoring within the search.
- Learned evolution versus learned random search tests the value of NSGA-II proposal selection at equal unique fits. Learned evolution versus learned ranking tests added graph–architecture optimization at higher training cost.
- A tuned simple model that attains higher accuracy with lower operator cost dominates the corresponding joint model on those observations. Quantify and report it.
- An accuracy/compute trade-off, structural guarantee or training cost finding receives its own statement. Run independent matching before claiming a measured latency or memory benefit.
