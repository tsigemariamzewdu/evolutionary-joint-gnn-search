---
title: "Evolutionary Joint Search of Sparse Graphs and GNN Architectures"
author: "Tsigemariam Zewdu; Nebiyou Chaine; Dagim Abate; Firaol Ayana; Yetmegeta Ewunetu"
date: "20 December 2026"
---

**Group 16 — School of Information Technology and Engineering, Addis Ababa University, Addis Ababa, Ethiopia**

### Group 16: Member Roster and Contribution Matrix

| Member | Student ID | Full-paper contribution |
|---|---|---|
| Tsigemariam Zewdu | UGR/6174/15 | Research conceptualization and coordination; joint graph–GNN search methodology; algorithm integration; experimental evaluation; manuscript drafting and final revisions |
| Nebiyou Chaine | UGR/1398/15 | Literature screening and technical extraction; benchmark and baseline analysis; experimental methodology documentation; review of comparative results |
| Dagim Abate | UGR/9640/15 | Evolutionary optimization literature synthesis; theoretical and algorithmic analysis; interpretation of optimization trade-offs; methodology and discussion contributions |
| Firaol Ayana | UGR/5016/15 | PRISMA review methodology and flow diagram; research figures and visual reporting; experimental-results presentation; manuscript organization |
| Yetmegeta Ewunetu | UGR/1582/15 | Research-gap identification; comparative analysis; interpretation of experimental results and limitations; manuscript editing and quality review |

## Abstract

Graph neural networks (GNNs) support learning on relational data, but their accuracy and computational demand depend jointly on the observed graph and the message-passing architecture. Resource-aware joint design is difficult because unconstrained edge evolution can fragment the graph, isolate vertices, and make edge sparsity a poor proxy for actual model cost. Existing full-graph architectures and sparsification methods generally optimize only one design axis or do not combine an observed-edge connectivity invariant with an explicit architecture-sensitive compute objective. We introduce **Cosine-Backbone Pareto Evolution**, a discrete joint search that protects a label-free cosine-similarity maximum spanning forest, evolves symmetric edge masks and GCN/GAT/GraphSAGE architecture genes, and applies NSGA-II to validation error and a prescribed analytical multiply-accumulate objective. Across Cora, CiteSeer, PubMed, and Flickr with 15 paired seeds, the method significantly exceeded the local UGS implementation at 70% retention on CiteSeer and Flickr, produced an overall 2/19/27 Win/Tie/Loss record across 48 corrected comparisons, prevented every additional isolated vertex, and showed a positive but nonsignificant ACO trend at 80% Flickr sparsity. These findings establish a reproducible connectivity- and resource-aware formulation with dataset-specific local UGS gains and a transparent accuracy--efficiency boundary rather than a universal state-of-the-art claim.

**Keywords:** graph neural networks; graph sparsification; evolutionary search; neural architecture search; maximum spanning forest; NSGA-II; ant colony optimization

## 1. Introduction

Graph neural networks propagate and transform information along an observed graph. Their behavior is therefore controlled by two coupled design objects: the input edges that determine where messages travel and the neural architecture that determines how those messages are aggregated. The full observed graph may contain redundant or noisy edges, while aggressive pruning may isolate vertices or split components. Architecture search alone cannot adapt the communication structure, and graph sparsification with a fixed GNN cannot exploit graph--architecture interactions.

Existing work already covers both sides of this problem. GCN, GraphSAGE, and GAT are strong full-graph architectures [1--3]. DropEdge removes edges during training [13], UGS learns graph and weight masks [14], and GASSIP combines differentiable graph sparsification with architecture and parameter search [6]. Evolutionary GNN architecture search is also established [7,8].

These strands leave a specific operational gap. Full-graph architectures do not adapt the observed communication structure [1--3]; DropEdge and UGS sparsify without searching the GNN operator grammar used here [13,14]; and GASSIP's differentiable supernet follows a different search and resource protocol [6]. None of these results establishes the particular combination studied in this paper: discrete derivative-free graph--architecture search, an observed-edge component invariant, an architecture-sensitive MAC objective, and a locked test boundary under one controlled local protocol.

Our formulation ranks observed edges only by endpoint-feature cosine similarity, protects a maximum spanning forest, and optimizes validation error jointly with a prescribed analytical MAC objective. The single-tree identity $|E_{MST}|=|V|-1$ is generalized to a forest of $|V|-c$ edges for an input with $c$ connected components. This distinction is necessary because CiteSeer has 48 isolated input vertices and no observed-edge tree can attach them without violating $E'\subseteq E$.

The study asks four questions:

- **RQ1:** Does the repaired joint method improve test accuracy over six strong local baselines at 70% and 90% edge retention?
- **RQ2:** What prescribed analytical-MAC, operator-aware message-passing, representation-diversity, and connectivity trade-offs accompany its accuracy?
- **RQ3:** What is contributed by architecture search, graph-only sparsification, joint search, and connectivity repair?
- **RQ4:** At the feasible high-sparsity boundary, does cosine-guided ant colony optimization (ACO) improve the repaired genetic algorithm (GA)?

The contributions are:

1. a joint vector chromosome separating observed-edge genes from GNN architecture genes;
2. a cosine-only maximum spanning forest with a formal component-preservation and no-new-isolates guarantee;
3. two-objective NSGA-II selection over validation error and a reproducible prescribed analytical MAC objective;
4. a four-dataset comparison with six strong baselines, four component conditions, 15 paired seeds, and Wilcoxon/Holm analysis; and
5. a matched GA-versus-GA+ACO ablation at 80% Flickr sparsity, reported regardless of direction or significance.

The central conclusion is deliberately bounded. The method records significant wins over the local UGS implementation on CiteSeer and Flickr, but it does not outperform the complete baseline set broadly. Connectivity repair is strongly validated as a structural constraint; ACO shows a positive numerical trend but no statistically significant accuracy benefit.

The remainder of the paper is organized as follows: Section 2 synthesizes related work, Section 3 formalizes the proposed method, Section 4 defines the experimental design, Section 5 reports the results, Sections 6--7 discuss their interpretation and validity, and Section 8 concludes with future directions.

## 2. Related Work and Comparative Gap

### 2.1 GNN architectures and architecture search

GCN applies normalized graph convolution [1], GraphSAGE learns neighborhood aggregation with a separate root transformation [2], and GAT assigns learned attention to neighbor messages [3]. Evolutionary systems such as EGNAS and BRKGA-GNN search discrete architecture or hyperparameter spaces [7,8]. These systems can vary operators, widths, depths, and residual connections, but architecture-only search retains the input graph.

### 2.2 Graph sparsification and representation collapse

Random pruning is an essential control because it separates the consequence of using fewer edges from the value of an informed optimizer. DropEdge samples a reduced graph during training and uses the full graph for evaluation [13]. UGS learns differentiable graph and weight masks, prunes them iteratively, rewinds base weights, and retrains [14]. These methods have different deployment semantics: static pruning produces a sparse inference graph, whereas DropEdge's test graph is full.

Over-smoothing makes neighboring node representations increasingly similar. Accuracy is not a direct collapse measure, so this study also reports normalized Dirichlet energy on the original graph. Higher energy indicates greater local representation diversity under this specific metric; it is not automatically evidence of better calibration, robustness, or causality.

### 2.3 Joint optimization and nature-inspired guidance

GASSIP is direct differentiable prior art for graph sparsification, operation search, and network pruning [6]. G-RNA links graph masks to robust architecture search [9], while LRGNN studies depth and skip connectivity [10]. Their existence rules out a credible first-of-kind claim. Our focus is a discrete, auditable alternative with an explicit observed-edge connectivity invariant and locked local comparisons.

ACO maintains pheromone values that bias future combinatorial proposals toward components associated with high-quality solutions [16]. Here pheromones act only on non-backbone edge genes and are reinforced only from validation-derived Pareto survivors. ACO never accesses test outcomes and never overrides the protected forest.

### 2.4 Comparative positioning

**Table 1. Comparative positioning of the evaluated and contextual methods.**

| Method | Optimizes input edges | Optimizes architecture | Explicit component guarantee | Prescribed analytical-MAC objective | Role in this study |
|---|:---:|:---:|:---:|:---:|---|
| Full GCN/GAT/GraphSAGE | No | No | Uses input graph | No | Local contextual baselines |
| Random pruning | Random only | No | No | No | Local sparse baseline |
| DropEdge [13] | Random training samples | No | No | No | Local training-time baseline |
| UGS [14] | Yes | Weight sparsity, not operator NAS | No | No | Local strong sparsification baseline |
| GASSIP [6] | Yes | Yes | Not matched here | Different protocol | Published, unmatched context |
| EGNAS [7] | No | Yes | Not applicable | Different protocol | Published, unmatched context |
| Proposed cosine-Pareto GA/ACO | Yes | Yes | Yes, for original components | Yes | Fully evaluated local method |

GASSIP and EGNAS are not included in local significance tests because their search spaces, software, weight sharing, resource budgets, and test-access rules are not matched. Published numbers are shown only as contextual evidence.

## 3. Proposed Solution

### 3.1 Problem and information boundary

Let $G=(V,E,X,Y)$ be an attributed undirected graph with $n=|V|$ vertices, $m=|E|$ unique observed non-self-loop edges, and $c$ connected components, counting isolated vertices. Each undirected edge is stored once as the canonical pair $(\min(u,v),\max(u,v))$. A candidate is

$$
C=(M,O),
$$

where $M\in\{0,1\}^m$ is an observed-edge mask and $O$ is a legal GNN architecture. Decoding a retained pair restores both directed message entries. Model weights use training labels; validation labels select checkpoints, Pareto survivors, compromises, and therefore the ACO pheromone reinforcement derived from those survivors. The fixed cosine forest and repair heuristic use no labels. Test labels and metrics remain unavailable until a seed-specific winner is frozen and retrained, and test outcomes never affect a mask, architecture, or pheromone.

### 3.2 Cosine maximum spanning forest and guarantee

For every observed edge $e=(u,v)$, compute endpoint-feature cosine similarity

$$
s_e=(x_u^{T}x_v)/[(x_u^{T}x_u)^{1/2}(x_v^{T}x_v)^{1/2}]
$$

with a deterministic zero-vector convention. Kruskal's algorithm processes edges by decreasing $s_e$, breaking ties by canonical endpoints, to construct the cosine maximum spanning forest $F_{cos}$. It contains $n-c$ edges. For a binary vector $z$ over the non-forest edges,

$$
E'(z)=F_{cos}\cup\{e\in E\setminus F_{cos}:z_e=1\}, \qquad |E'(z)|=\operatorname{round}(\rho m). \qquad (1)
$$

The target retention $\rho$ is feasible exactly when

$$
n-c\leq \operatorname{round}(\rho m)\leq m. \qquad (2)
$$

**Proposition 1 (component preservation).** If (2) holds, every connected component of $G$ containing at least one edge remains connected in $G'=(V,E')$, and no vertex that was non-isolated in $G$ becomes isolated in $G'$.

**Proof.** Kruskal constructs a spanning tree inside each nontrivial original component, and every forest edge belongs to $E'$. Hence every pair of vertices originally connected within that component remains connected by forest edges. Every originally non-isolated vertex belongs to a nontrivial component and is incident to at least one edge of its spanning tree. Adding optional observed edges cannot remove this property. Original isolated vertices remain isolated because no new edge outside $E$ is invented. $\square$

![](figures/joint_chromosome_repair.svg)

**Figure 1.** Joint edge-mask and architecture chromosome with cosine-only maximum-spanning-forest repair. Green backbone edges cannot be removed; optional observed edges are adjusted to the exact feasible budget.

### 3.3 Architecture chromosome

The chromosome is

$$
[M\mid d,o_1,o_2,o_3,o_4,w,p,r],
$$

where $d$ is depth, $o_i$ are message-passing operators, $w$ is hidden width, $p$ is dropout, and $r$ controls residual connections. The base grammar contains 2,025 legal GCN, mean-GraphSAGE, and four-head GAT combinations with depth 2--4, width 16/32/64, dropout 0/0.3/0.5, and valid equal-width residuals. Enforcing the prescribed analytical-MAC ceiling leaves 1,377 admissible architectures.

### 3.4 Prescribed analytical MAC objective and NSGA-II selection

For depth $L$, representative hidden width $d_h$, and retained edge count $|E'|$, the frozen protocol cost is

$$
\operatorname{MAC}_{protocol}(E',L,d_h)
=L\left(nd_h^2+|E'|d_h\right). \qquad (3)
$$

Search minimizes two objectives:

$$
f_1(C)=1-\operatorname{Accuracy}_{val}(C),\qquad
f_2(C)=\operatorname{MAC}_{protocol}(C). \qquad (4)
$$

NSGA-II nondominated rank and crowding distance control tournament and environmental selection [4]. After 40 unique candidates, the selected Pareto member minimizes the frozen compromise

$$
S(C)=(1/2)f_1(C)+(1/2)f_2(C)/B_{GCN}. \qquad (5)
$$

where $B_{GCN}$ is the protocol-MAC value of the two-layer, 64-channel fixed GCN at that edge budget. Equation (3) is evaluated exactly under this declared abstraction, but it is not an exact layer-by-layer operation count for the heterogeneous search space. It assumes one representative hidden width and omits input/output feature dimensions, GAT attention and head operations, GraphSAGE's separate root/neighbor transforms, directed-message duplication, and self-loop accounting. Architecture-specific propagation MACs are therefore retained as a separate operator-aware audit metric and are never relabelled as Equation (3).

The equal coefficients in (5) define a strong resource preference rather than a neutral balance. For example, at Cora's 70% retention budget, two-layer width-16 and width-32 candidates have normalized protocol costs of 0.0664 and 0.2552; width 32 must therefore improve validation accuracy by more than 18.88 percentage points to obtain a lower compromise score. This preference was frozen before test evaluation and is analyzed rather than changed after observing outcomes.

### 3.5 Operator-aware audit message MACs

The separate audit metric follows the implemented PyG propagation structure. Let $\widetilde{m}=2|E'|$ be the number of stored directed entries obtained by decoding each retained undirected edge in both directions, and let $d_\ell$ and $d_{\ell+1}$ be a layer's input and output widths. The reported audit message-passing count is summed over layers: GCN and GAT contribute $(\widetilde{m}+n)d_{\ell+1}$, while mean-GraphSAGE contributes $\widetilde{m}d_\ell$. This is an aggregation-focused audit, not a total operator FLOP count.

::: {.table-block}

**Table 2. Reproducible operator-aware audit convention.**

| Counting decision | Implemented convention |
|---|---|
| Edge representation | Every retained undirected non-self-loop edge contributes two directed stored entries. |
| Self-loops | One model-added self-loop per node is included for GCN and GAT; GraphSAGE uses its separate root path and adds no message self-loop. |
| GCN | Counts propagation of each output channel over every directed edge and model-added self-loop. |
| GraphSAGE | Counts mean aggregation of each input channel over directed neighbor entries. Root and neighbor linear projections are excluded from Audit MP MACs. |
| GAT | Uses the same aggregation count as GCN at equal widths. Attention-score computation, softmax, and the multiplicative head factor are excluded. |
| Feature transformations | Input, hidden, output, root, and neighbor dense projections are excluded from Audit MP MACs and retained separately as `dense_transformation_macs`. Activations and normalization are also excluded. |

:::

Consequently, full GCN and full GAT can have identical audit message counts even though their actual operator costs differ. The stored records also contain dense-transformation and combined audit fields, but all paper columns labelled “Audit MP MACs” use only the message-passing definition above. This convention is kept separate from the prescribed objective in (3).

### 3.6 GA and ACO-guided variation

The GA uses population 10, tournament size three, crossover probability 0.8, architecture mutation probability 0.2, and graph-bit mutation probability 0.01. Candidate weights train for at most 60 epochs with patience 15. Winners retrain from scratch for at most 200 epochs with patience 50 before one locked test evaluation.

For the optional high-sparsity hybrid, each non-backbone edge $e$ has pheromone $\tau_e$ and nonnegative cosine heuristic $\eta_e$. Its proposal weight is

$$
w_e=\tau_e^{\alpha}(\max(s_e,0)+\epsilon)^{\beta}. \qquad (6)
$$

with $\alpha=1$ and $\beta=2$. Pheromones evaporate by 0.2 per generation, are reinforced from validation-derived nondominated survivors, and are clipped to $[0.05,10]$. Guided swaps resample 10% of selected non-forest edges. Both the standard GA and GA+ACO preserve exactly the same forest, architecture space, 40-candidate budget, seeds, and training protocol.

![](figures/search_pipeline.svg)

**Figure 2.** Leakage-controlled search pipeline. Test outcomes are unavailable to search, Pareto selection, compromise selection, and ACO pheromones.

### 3.7 Algorithm

**Algorithm 1: Cosine-forest Pareto joint search**

1. Canonicalize $E$ into unique undirected observed edges and verify dataset checksums and split masks.
2. Compute label-free cosine scores and the deterministic maximum spanning forest $F_{cos}$.
3. Set $k=\operatorname{round}(\rho m)$; stop with a mathematical infeasibility result if $k<|F_{cos}|$.
4. Initialize 10 unique joint chromosomes. Every repaired mask contains $F_{cos}$ and exactly $k$ edges.
5. Train candidate weights using training labels; compute validation accuracy and (3); never read test metrics.
6. Rank candidates using NSGA-II on (4). Select parents by nondominated rank and crowding distance.
7. Apply graph and architecture crossover/mutation. If ACO is active, bias non-forest initialization/swaps with (6) and update pheromones from the validation Pareto front.
8. Repair every graph to contain $F_{cos}$ and exactly $k$ edges; reject duplicate chromosomes.
9. Repeat Steps 5--8 until exactly 40 unique candidates have been evaluated.
10. Freeze the Pareto member minimizing (5), retrain it from scratch, hash the pre-test record, and evaluate the test split exactly once.

### 3.8 Complexity

Let $P$ be population size, $B$ the unique-candidate budget, and $T_{train}$ one candidate-training cost. Cosine scoring is $O(md_x)$ for feature dimension $d_x$; sorting and Kruskal repair cost $O(m\log m+m\alpha(n))$, where $\alpha$ is the inverse Ackermann function. With cached forest membership and edge order, each subsequent exact-budget repair is $O(m)$. Nondominated sorting is $O(B^2)$ for two objectives in this implementation. The total cost is

$$
O\!\left(md_x+m\log m+m\alpha(n)+B(T_{train}+m)+B^2\right). \qquad (7)
$$

For a representative GCN-like candidate trained for $T$ epochs,

$$
T_{train}=O\!\left(T(|E'|d_h+nd_h^2)\right).
$$

The direct masks, cached graph structures, and population require $O(Pm+n+m)$ **search-overhead memory**. ACO adds $O(m)$ pheromone storage and $O(m)$ proposal work per guided update. This bound does not include candidate GNN training. Let $m_d=2|E'|$ be the stored directed-edge count, $Q$ the trainable-parameter count, $d_h$ the maximum layer width, and $H$ the maximum GAT head count. A conservative candidate-training bound is

$$
O(nd_x+m_d+Q+L(nd_h+(m_d+n)d_h+H(m_d+n)))
$$

The terms cover node features and the edge index; parameters, gradients, and Adam state (all constant multiples of $Q$); saved node activations; message/aggregation buffers; and GAT attention coefficients. Exact PyG allocation depends on the operator kernel and autograd, so this is an asymptotic upper bound rather than a peak-memory measurement. The implementation trains one candidate at a time; running $q$ candidates concurrently can multiply the candidate-training portion by up to $q$. These bounds describe computational growth and do not by themselves establish hardware latency, energy savings, or web-scale feasibility.

## 4. Experimental Design

### 4.1 Datasets and feasibility boundary

**Table 3. Dataset contracts and forest-preserving sparsity limits.**

| Dataset | Nodes | Features | Classes | Unique undirected edges | Train/Val/Test | Input isolates | Minimum retention | Maximum sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 5,278 | 140/500/1,000 | 0 | 49.83% | 50.17% |
| CiteSeer | 3,327 | 3,703 | 6 | 4,552 | 120/500/1,000 | 48 | 63.47% | 36.53% |
| PubMed | 19,717 | 500 | 3 | 44,324 | 60/500/1,000 | 0 | 44.48% | 55.52% |
| Flickr | 89,250 | 500 | 7 | 449,878 | 44,625/22,312/22,313 | 0 | 19.84% | 80.16% |

Cora, CiteSeer, and PubMed use PyG Planetoid public splits [5,12]. Flickr uses the fixed GraphSAINT/PyG artifact and official split [15]. Equation (2) makes 80% sparsity feasible only on Flickr among these datasets. Ninety-percent sparsity is infeasible on all four without dropping protected observed edges or inventing new edges; it is therefore reported as a boundary, not fabricated as an experiment. The 90% conditions elsewhere in the paper mean **90% retention** (10% sparsity).

### 4.2 Baselines and component conditions

The six local baselines are full-graph GCN, GAT, and GraphSAGE; static random pruning; canonical DropEdge; and a declared modern UGS reimplementation. DropEdge uses sparse training graphs but the full graph for validation/test inference. UGS learns graph and weight masks through iterative pruning and rewinding. Full models are contextual references rather than edge-budget-matched sparse methods.

The four component conditions at 70% target are: (a) architecture-only search on the full graph, (b) cosine-forest graph sparsification with a fixed GCN, (c) joint Pareto search without repair, and (d) full cosine-forest-repaired joint Pareto search. The repaired method is also evaluated at 90% retention. Flickr adds standard GA and GA+ACO at 20% retention (80% sparsity).

### 4.3 Frozen runs, metrics, and statistics

The experimental design answers RQ1 through the six-baseline comparison, RQ2 through the resource, Dirichlet-energy, and connectivity measures, RQ3 through the four component conditions, and RQ4 through the matched GA/ACO contrast. Seeds 3101--3115 are paired across search conditions. Each search evaluates exactly 40 unique candidates; candidate training uses at most 60 epochs/patience 15 and final training uses at most 200 epochs/patience 50. The search grid contains 22 cells and 330 locked seed-level outcomes. It is analyzed with 36 baseline cells (540 outcomes), for 870 final outcomes and 13,200 candidate fits in the proposed-method grid. Every final record contains one locked test evaluation.

Primary predictive performance is node-classification test accuracy; Macro-F1 is retained in the artifacts. We report actual unique-edge retention, the prescribed protocol-MAC value from (3), architecture-specific message-passing MACs, isolated nodes, connected components, and normalized Dirichlet energy

$$
DE=(1/|E|)\sum_{(u,v)\in E}(\hat{h}_u-\hat{h}_v)^{T}(\hat{h}_u-\hat{h}_v). \qquad (8)
$$

where final hidden states are row-normalized and $E$ is always the original input graph.

Values are mean $\pm$ sample standard deviation over 15 seeds. Accuracy comparisons use two-sided paired Wilcoxon signed-rank tests with Pratt zero handling [17]. Holm correction [18] controls six comparator tests within each dataset/retention family and three component tests within each dataset. “+” denotes a significant proposed-method win, “−” a significant loss, and “=” a nonsignificant result; “=” is not an equivalence claim. The single predeclared ACO contrast is tested at $\alpha=0.05$ and reported with rank-biserial effect size.

Citation-graph runs used four CPU threads on x86-64 Linux/WSL2. All Flickr records used the same Apple M4 Pro host, macOS/Python environment, Torch 2.15.0, PyG 2.8.1, dataset hashes, and official split. No cross-hardware runtime ranking is made.

## 5. Results

### 5.1 Component outcomes

**Table 4. Test accuracy (%) for the component conditions; mean $\pm$ sample SD over 15 seeds. Architecture-only uses the full graph despite being grouped with the 70% ablation.**

| Dataset | Architecture only, full | Graph only, 70% | Joint no repair, 70% | Repaired joint, 70% | Repaired joint, 90% |
|---|---:|---:|---:|---:|---:|
| Cora | **78.973 ± 2.456** | 77.227 ± 0.532 | 76.367 ± 1.323 | 76.233 ± 1.462 | 78.033 ± 2.102 |
| CiteSeer | 67.787 ± 3.579 | **70.967 ± 0.594** | 66.233 ± 2.741 | 67.873 ± 1.927 | 69.040 ± 1.777 |
| PubMed | 77.253 ± 0.823 | **78.160 ± 0.490** | 76.413 ± 1.557 | 76.727 ± 1.303 | 77.447 ± 0.831 |
| Flickr | **47.023 ± 2.620** | 44.361 ± 0.191 | 45.498 ± 2.841 | 45.247 ± 2.245 | 45.431 ± 2.952 |

Joint repair is not the most accurate component condition. Graph-only search is strongest on CiteSeer and PubMed, while full-graph architecture search is strongest on Cora and Flickr. The purpose of repair is visible structurally: the unrepaired condition creates many new isolated vertices, whereas repaired search never increases the input isolate count.

**Table 5. Structural preservation at 70% retention. Component counts are exact in every repaired seed.**

| Dataset | Input isolates | Unrepaired joint isolates | Repaired joint isolates | Additional isolates prevented | Original components | Repaired components |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 0 | 217.13 | 0 | 217.13 | 78 | 78 |
| CiteSeer | 48 | 536.27 | 48 | 488.27 | 438 | 438 |
| PubMed | 0 | 3,099.40 | 0 | 3,099.40 | 1 | 1 |
| Flickr | 0 | 103.80 | 0 | 103.80 | 1 | 1 |

The strict artifact validator checks both the no-new-isolates condition and equality of original and repaired component counts for every protected-backbone record. Because every retained edge belongs to the original graph, equality rules out an unnoticed split without permitting components to merge.

### 5.2 Protocol-MAC, operator-aware cost, and representation outcomes

**Table 6. Proposed-method resource and representation outcomes. All values are mean $\pm$ sample SD over 15 seeds; MAC values are millions.**

| Dataset | Retention | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Dirichlet energy | Isolates |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 70% | 76.233 ± 1.462 | 1.605 ± 0.265 | 3.057 ± 4.776 | 0.138 ± 0.032 | 0 |
| Cora | 90% | 78.033 ± 2.102 | 1.641 ± 0.271 | 2.126 ± 4.730 | 0.096 ± 0.040 | 0 |
| CiteSeer | 70% | 67.873 ± 1.927 | 1.926 ± 0.318 | 9.622 ± 11.893 | 0.058 ± 0.030 | 48 |
| CiteSeer | 90% | 69.040 ± 1.777 | 1.957 ± 0.323 | 12.346 ± 15.303 | 0.045 ± 0.024 | 48 |
| PubMed | 70% | 76.727 ± 1.303 | 12.566 ± 2.538 | 14.168 ± 15.259 | 0.066 ± 0.017 | 0 |
| PubMed | 90% | 77.447 ± 0.831 | 12.888 ± 2.603 | 8.141 ± 13.429 | 0.062 ± 0.026 | 0 |
| Flickr | 70% | 45.247 ± 2.245 | 61.351 ± 11.546 | 182.244 ± 155.222 | 0.074 ± 0.073 | 0 |
| Flickr | 90% | 45.431 ± 2.952 | 66.473 ± 17.409 | 157.601 ± 188.911 | 0.083 ± 0.099 | 0 |

::: {.table-block}

**Table 7. Direct graph-only versus repaired-joint comparison at 70% retention. MAC values are mean $\pm$ sample SD in millions; both repaired conditions introduce zero additional isolates.**

| Dataset | Condition | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Retention | Additional isolates |
|---|---|---:|---:|---:|---:|---:|
| Cora | Graph only, fixed GCN | 77.227 ± 0.532 | 22.657 ± 0.000 | 0.717 ± 0.000 | 70.01% | 0 |
| Cora | Repaired joint | 76.233 ± 1.462 | 1.605 ± 0.265 | 3.057 ± 4.776 | 70.01% | 0 |
| CiteSeer | Graph only, fixed GCN | 70.967 ± 0.594 | 27.663 ± 0.000 | 0.679 ± 0.000 | 69.99% | 0 |
| CiteSeer | Repaired joint | 67.873 ± 1.927 | 1.926 ± 0.318 | 9.622 ± 11.893 | 69.99% | 0 |
| PubMed | Graph only, fixed GCN | 78.160 ± 0.490 | 165.493 ± 0.000 | 5.479 ± 0.000 | 70.00% | 0 |
| PubMed | Repaired joint | 76.727 ± 1.303 | 12.566 ± 2.538 | 14.168 ± 15.259 | 70.00% | 0 |
| Flickr | Graph only, fixed GCN | 44.361 ± 0.191 | 771.445 ± 0.000 | 51.055 ± 0.000 | 70.00% | 0 |
| Flickr | Repaired joint | 45.247 ± 2.245 | 61.351 ± 11.546 | 182.244 ± 155.222 | 70.00% | 0 |

:::

Table 7 exposes the accounting distinction directly. Joint search selects much lower protocol-MAC values because it consistently chooses narrow architectures, yet its heterogeneous operator sequences have higher operator-aware message-passing MACs than the fixed graph-only GCN. On Cora, CiteSeer, and PubMed, graph-only search is both more accurate and cheaper under the audit metric; on Flickr, the repaired-joint mean is 0.886 points higher but nonsignificant and uses more audit message MACs. The fixed-GCN graph-only rows have zero cost SD because architecture and retained edge count are deterministic; searched architectures vary across seeds, so their cost uncertainty is nonzero. The joint method is therefore not presented as uniformly Pareto-superior to the simpler component.

**Table 8. Selected repaired-joint architecture patterns at 70% retention. Protocol/reference is the mean ratio used in Equation (5).**

| Dataset | Width 16 | Depth 2 / 3 | Most frequent operator sequence | Frequency | Mean protocol/reference |
|---|---:|---:|---|---:|---:|
| Cora | 15/15 | 13 / 2 | GAT--GAT and SAGE--SAGE | 4 each | 7.08% |
| CiteSeer | 15/15 | 13 / 2 | Five depth-2 sequences tied | 2 each | 6.96% |
| PubMed | 15/15 | 11 / 4 | SAGE--SAGE | 3 | 7.59% |
| Flickr | 15/15 | 12 / 3 | SAGE--GCN | 4 | 7.95% |

All 60 selected architectures use width 16, empirically confirming the strong compact-model preference implied by (5). The selection rule is retained because changing it after locked outcomes would define a new protocol and require a complete rerun.

The protocol objective and audit message count need not rank architectures identically because (3) deliberately abstracts away operator-specific propagation. Both are therefore retained. Dirichlet energy varies substantially across searched architectures and does not track accuracy monotonically. Complete train/inference retention, audit message MACs, and Dirichlet-energy summaries for every baseline are provided in Section A7 of the statistical appendix.

![](figures/search_convergence.svg)

**Figure 3.** Validation-only search discovery curves for repaired joint GA at 70% retention. Each point is the mean best validation accuracy observed so far, and shading is $\pm$ one sample SD over 15 seeds. These monotone best-so-far curves show continued candidate discovery through the 40-evaluation budget; they are not test curves or proof of convergence to a global optimum.

### 5.3 Accuracy against the six strong baselines

::: {.table-block}

**Table 9. Test accuracy (%) at 70% retention; mean $\pm$ sample SD over 15 paired seeds. Full models use 100% edges.**

| Dataset | Full GCN | Full GAT | Full SAGE | Random | DropEdge | UGS | Repaired joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 81.140 ± 0.311 | 78.267 ± 1.296 | 80.100 ± 0.497 | 78.093 ± 0.679 | 81.313 ± 0.391 | 76.240 ± 0.817 | 76.233 ± 1.462 |
| CiteSeer | 71.720 ± 0.288 | 69.607 ± 1.671 | 71.147 ± 0.698 | 69.527 ± 0.570 | 71.487 ± 0.422 | 64.613 ± 2.179 | 67.873 ± 1.927 |
| PubMed | 79.360 ± 0.346 | 78.020 ± 0.717 | 76.760 ± 0.466 | 77.927 ± 0.531 | 79.173 ± 0.410 | 76.840 ± 1.570 | 76.727 ± 1.303 |
| Flickr | 45.551 ± 0.976 | 45.773 ± 0.331 | **47.716 ± 0.292** | 44.751 ± 0.665 | 44.671 ± 0.631 | 42.343 ± 0.000 | 45.247 ± 2.245 |

:::

The proposed method has two statistically significant wins, both against the local UGS implementation at 70% retention.

::: {.table-block}

**Table 10. Significant proposed-method wins after within-family Holm correction.**

| Dataset | Retention | Comparator | Raw $p$ | Holm $p$ | Median $\Delta$ (pp) | Rank-biserial | Outcome |
|---|---:|---|---:|---:|---:|---:|:---:|
| CiteSeer | 70% | UGS | 0.000305 | 0.001526 | +2.900 | 0.950 | + |
| Flickr | 70% | UGS | 0.000723 | 0.004338 | +1.967 | 1.000 | + |

:::

All 15 Flickr UGS seeds produced exactly 42.343% test accuracy, macro-F1 0.08499, and 42.385% validation accuracy despite 15 distinct retained-graph hashes. This pattern is consistent with majority-class prediction collapse, although per-class prediction distributions were not retained and the mechanism cannot be proved retrospectively. The significant Flickr contrast must therefore be read as a result against this declared local UGS configuration, not evidence of general superiority over UGS. The CiteSeer contrast is a separate local result and does not show the same zero-variance pattern.

::: {.table-block}

**Table 11. Win/Tie/Loss across the six baselines after within-family Holm correction.**

| Dataset | Retention | Win | Tie | Loss |
|---|---:|---:|---:|---:|
| Cora | 70% | 0 | 1 | 5 |
| Cora | 90% | 0 | 1 | 5 |
| CiteSeer | 70% | 1 | 1 | 4 |
| CiteSeer | 90% | 0 | 2 | 4 |
| PubMed | 70% | 0 | 2 | 4 |
| PubMed | 90% | 0 | 2 | 4 |
| Flickr | 70% | 1 | 4 | 1 |
| Flickr | 90% | 0 | 6 | 0 |
| **Total** | — | **2** | **19** | **27** |

:::

![](figures/strong_baseline_wtl.svg)

**Figure 4.** Win/Tie/Loss outcomes by comparator after within-family Holm correction. The only significant wins are the two local UGS comparisons reported in Table 10.

Against UGS alone, the eight dataset/retention contrasts yield 2 wins, 4 ties, and 2 losses. Against full GCN, GAT, GraphSAGE, random pruning, and DropEdge, no contrast is a significant win after correction. Thus the evidence supports dataset-specific gains over the evaluated local UGS implementation, not general UGS or SOTA superiority.

### 5.4 Component ablation

::: {.table-block}

**Table 12. Full repaired joint search minus each component comparator at 70% retention. $\Delta$ is paired median accuracy difference in percentage points.**

| Dataset | Comparator | Holm $p$ | Median $\Delta$ | Outcome |
|---|---|---:|---:|:---:|
| Cora | Architecture only | 0.022758 | −3.000 | − |
| Cora | Sparsification only | 0.042554 | −1.000 | − |
| Cora | Joint without repair | 0.733012 | −0.400 | = |
| CiteSeer | Architecture only | 0.934082 | −1.500 | = |
| CiteSeer | Sparsification only | 0.001960 | −2.800 | − |
| CiteSeer | Joint without repair | 0.213989 | +1.600 | = |
| PubMed | Architecture only | 0.953331 | 0.000 | = |
| PubMed | Sparsification only | 0.003602 | −1.300 | − |
| PubMed | Joint without repair | 0.953331 | −0.400 | = |
| Flickr | Architecture only | 0.143738 | −1.524 | = |
| Flickr | Sparsification only | 0.504761 | −0.264 | = |
| Flickr | Joint without repair | 0.890381 | +0.305 | = |

:::

No accuracy contrast shows a significant benefit from repair over unrepaired joint search. Repair is therefore supported as a graph-validity operator, not as a universal accuracy-improvement mechanism. The repaired method also does not significantly beat architecture-only or graph-only search in this ablation.

### 5.5 ACO at the feasible 80% sparsity boundary

::: {.table-block}

**Table 13. Matched GA and GA+ACO outcomes at 80% Flickr sparsity.**

| Method | Retention | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Dirichlet energy | Isolates |
|---|---:|---:|---:|---:|---:|---:|
| Standard repaired GA | 20% | 44.851 ± 1.466 | 53.433 ± 10.056 | 58.529 ± 43.167 | 0.059 ± 0.028 | 0 |
| Repaired GA+ACO | 20% | **45.324 ± 1.512** | 55.052 ± 11.117 | **53.466 ± 43.528** | 0.064 ± 0.040 | 0 |

:::

ACO raises mean accuracy by 0.472 percentage points and the paired median by 1.331 points, but the Wilcoxon result is not significant ($p=0.276855$, rank-biserial $=0.333$). It must therefore be reported as a tie. Relative to the full-graph architecture-only condition, GA+ACO reduces mean audit message-passing MACs from 204.999M to 53.466M (73.9%) while lowering mean accuracy from 47.023% to 45.324% (1.699 points). This is a measured resource--accuracy trade-off, not evidence that ACO improves the GA.

This experiment lies extremely close to the structural feasibility limit. At 20% retention, Flickr keeps 89,976 edges: 89,249 protected forest edges and only 727 optional edges. The compulsory backbone therefore occupies 99.19% of the retained graph, leaving just 0.81% for GA or ACO to choose. The ablation satisfies the requested 80% sparsity test, but it offers only a narrow test of ACO's edge-selection capacity and cannot support a broad conclusion about hybridization away from this boundary.

### 5.6 Published GASSIP and EGNAS context

::: {.table-block}

**Table 14. Published unmatched context and the local proposed-method result.**

| Method | Cora | CiteSeer | PubMed | Status here |
|---|---:|---:|---:|---|
| GASSIP [6] | 83.20 ± 0.42 | 71.41 ± 0.57 | 79.50 ± 0.30 | Published values; not reproduced |
| EGNAS-10 [7] | 83.80 | 73.90 | 79.50 | Published values; not reproduced |
| Proposed repaired joint, 70% | 76.23 ± 1.46 | 67.87 ± 1.93 | 76.73 ± 1.30 | Local 15-seed result |

:::

This is not a leaderboard. GASSIP uses a differentiable weight-sharing supernet and EGNAS searches architecture/hyperparameters rather than input edges. Controlled claims against either require matched data, spaces, budgets, selection rules, and test boundaries.

### 5.7 Answers to the research questions

- **RQ1:** The method significantly improves accuracy only against the local UGS implementation on CiteSeer and Flickr at 70% retention. The Flickr comparator shows a zero-variance collapse pattern, and the overall 2/19/27 W/T/L result rejects a broad superiority claim.
- **RQ2:** The prescribed analytical-MAC objective is enforced and repair prevents every additional isolate. The protocol objective strongly favors compact architectures and can disagree with operator-aware audit MACs; accuracy and Dirichlet energy do not improve consistently.
- **RQ3:** Neither full joint search nor connectivity repair produces a significant accuracy advantage over its component controls. Repair's consistent contribution is structural validity.
- **RQ4:** ACO has a positive sample mean and median on Flickr, but $p=0.2769$; it does not significantly improve the matched GA.

## 6. Discussion

### 6.1 What is positive

Two positive findings emerge under the declared local protocol. First, the proposed joint search beats the local UGS implementation on CiteSeer and Flickr at 70% retention, with large rank-biserial effects; the Flickr comparison is qualified by the local UGS collapse pattern described in Section 5.3. Second, the forest guarantee is observed on every dataset: unrepaired search creates hundreds to thousands of isolates, while repaired search creates none beyond those already present in the input. This structural result is deterministic rather than a statistical-significance result and is independent of whether accuracy improves.

Flickr at 90% retention ties all six baselines after correction. This indicates competitive accuracy under that family, but a nonsignificant comparison is not proof of equivalence. At 20% retention, the method demonstrates that 80% observed-edge sparsity and zero new isolates can coexist, with a large audit-MAC reduction.

### 6.2 What is negative or inconclusive

The method does not establish broad SOTA superiority. It records 27 significant losses, largely on citation graphs, and no significant wins over full GCN, GAT, GraphSAGE, random pruning, or DropEdge. Graph-only search is significantly more accurate on Cora, CiteSeer, and PubMed in the component family. Under the operator-aware audit, graph-only search is also cheaper than repaired joint search on those three datasets even though the protocol objective reports the reverse ordering. The frozen compromise score selects width 16 in all 60 analyzed repaired-joint outcomes, so compact-model preference is a material part of the negative result. The 40-candidate budget may also be too small for the high-dimensional direct mask, but changing either rule after seeing results would define a new experiment rather than a reinterpretation.

ACO is also inconclusive. Its mean and median are higher than GA, but the paired variation is too large to reject the null under the frozen 15-seed protocol. The hybrid pathway was implemented and tested under matched conditions, but the evidence does not show that it improves the GA.

### 6.3 Mathematical feasibility matters

A protected observed-edge tree cannot exist across disconnected components or attach originally isolated vertices. The maximum spanning forest is the exact generalization. It proves preservation of every original nontrivial component while respecting $E'\subseteq E$. It also imposes a lower retention bound: 90% sparsity is impossible on every approved dataset, and even 80% is feasible only on Flickr. Reporting this boundary is stronger and more reproducible than silently weakening the guarantee. Connectivity follows from protecting any spanning forest; the present experiment does not isolate the incremental value of cosine ranking against a random or alternative protected forest.

### 6.4 Practical interpretation

The experiments separate three claims that are often conflated. Edge retention
describes graph sparsity, Equation (3) describes an architecture-sensitive
analytical compute objective, and audit message-passing MACs describe the
selected operator's propagation cost. None alone proves faster wall-clock
execution. Likewise, the forest proves structural validity but not higher
accuracy, while ACO changes proposal probabilities without guaranteeing a
better optimum. At 80% Flickr sparsity, GA+ACO has lower mean audited
message-passing MACs than the full-graph architecture-only condition (53.466M
versus 204.999M); Table 7 shows that repaired joint search is not cheaper than
graph-only search under the audit convention at 70% retention. Keeping the
comparator explicit prevents a local resource trade-off from becoming a general
efficiency claim.

## 7. Threats to Validity

**Internal validity.** Candidate count and information access are frozen, but architecture-dependent early stopping yields unequal epochs and wall time. The direct mask has $O(m)$ genes and 40 candidates explore only a small portion of the joint space. DropEdge and UGS are modern local implementations of their defining mechanics rather than executions of original legacy environments.

**Statistical conclusion validity.** Fifteen paired seeds and Holm correction control the declared families, but power remains limited for heterogeneous search outcomes, especially the single ACO contrast. Nonsignificant outcomes are ties, not equivalence. The study does not use post-hoc seeds or exclusions.

**Construct validity.** Equation (3) is the prescribed protocol proxy, computed exactly under its declared abstraction rather than an exact operator-level count. Architecture-specific audit message MACs can rank models differently, as Table 7 demonstrates. Neither quantity measures memory movement, wall-clock latency, energy, or carbon. Dirichlet energy measures one form of local representation diversity and is not a causal over-smoothing diagnosis. Any spanning forest provides the connectivity theorem; without a cosine-versus-alternative-forest ablation, an accuracy benefit cannot be attributed specifically to cosine similarity.

**External validity.** Flickr is medium-scale, not web-scale. All tasks are transductive node classification on undirected attributed graphs. Results may differ for heterophilous, temporal, directed, inductive, edge-attributed, or graph-level problems. The ACO result comes from one feasible high-sparsity dataset.

**Hardware validity.** Citation graphs ran on x86-64 Linux/WSL2 and Flickr on Apple Silicon. Every within-Flickr pair used the same host, software, files, and split, but cross-dataset timing comparisons are invalid.

**Comparative validity.** Full models do not share the sparse edge budget; they are contextual accuracy references. GASSIP and EGNAS are published unmatched context. “Strong baseline” and “SOTA” refer only to the six locally executed methods under the frozen local protocol.

## 8. Conclusion

This paper presents a cosine-backbone, protocol-MAC Pareto formulation for evolutionary joint search of sparse observed graphs and GNN architectures. Across four datasets, 15 paired seeds, and six strong local baselines, the method significantly beats the evaluated UGS implementation on CiteSeer and Flickr at 70% retention, with the Flickr result qualified by a zero-variance local UGS collapse pattern. It also provides a formal and empirical guarantee that sparsification creates no additional isolated vertices. These are bounded positive results.

The broader evidence is mixed: the overall W/T/L result is 2/19/27, component search is often stronger, and ACO does not significantly improve GA at Flickr's narrow 80% sparsity boundary. The final claim is therefore not universal SOTA accuracy. It is that discrete joint search can produce dataset-specific local gains under an explicit resource objective while a protected observed-edge forest makes graph validity mathematically auditable. Three concrete future directions are to scale the search with compact mask generators and larger predeclared budgets, measure latency/memory/energy on a single controlled hardware platform, and evaluate alternative protected-forest rankings and heterophilous or inductive graphs against a matched differentiable joint-search comparator.

## Artifact Availability

The public repository is <https://github.com/tsigemariamzewdu/evolutionary-joint-gnn-search>. It contains source code, frozen YAML configurations, tests, dataset checksum contracts, editable figures, decision/experiment logs, the strict `analysis.json` and `tables.md`, and a compact JSONL export of all 870 locked outcomes. The accompanying `GROUP16_SUPPORTING_RESULTS_2026-12-20.zip` contains the same seed-level evidence, complete 22/22-cell statistical analysis, frozen evaluation configurations, hashes, and export instructions. The experiment implementation is preserved at commit `b1e39023b192d020d40f10d10d69f8f1afc10e4a` and tag `experiment-b1e3902`; the cleaned submission is tagged `v1.0-submission`. Full raw result trees, datasets, and model checkpoints are excluded, and no public result-archive DOI is claimed.

## References

[1] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” *International Conference on Learning Representations*, 2017. <https://arxiv.org/abs/1609.02907>

[2] William L. Hamilton, Rex Ying, and Jure Leskovec. “Inductive Representation Learning on Large Graphs.” *Advances in Neural Information Processing Systems*, 2017. <https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html>

[3] Petar Veličković et al. “Graph Attention Networks.” *International Conference on Learning Representations*, 2018. <https://arxiv.org/abs/1710.10903>

[4] Kalyanmoy Deb, Amrit Pratap, Sameer Agarwal, and T. Meyarivan. “A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II.” *IEEE Transactions on Evolutionary Computation*, 6(2):182--197, 2002. <https://doi.org/10.1109/4235.996017>

[5] Zhilin Yang, William W. Cohen, and Ruslan Salakhutdinov. “Revisiting Semi-Supervised Learning with Graph Embeddings.” *International Conference on Machine Learning*, 2016. <https://proceedings.mlr.press/v48/yanga16.html>

[6] Beini Xie et al. “Towards Lightweight Graph Neural Network Search with Curriculum Graph Sparsification.” *ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 2024. <https://doi.org/10.1145/3637528.3671706>

[7] Younkyung Jwa, Chang Wook Ahn, and Man-Je Kim. “EGNAS: Efficient Graph Neural Architecture Search Through Evolutionary Algorithm.” *Mathematics*, 12(23):3828, 2024. <https://doi.org/10.3390/math12233828>

[8] A. A. Silva, R. M. A. Silva, and P. Oliva. “An Approach Using BRKGA for Optimizing Graph Neural Network Architectures.” *Evolutionary Intelligence*, 19, article 100, 2026. <https://doi.org/10.1007/s12065-026-01208-0>

[9] Beini Xie, Heng Chang, Ziwei Zhang, et al. “Adversarially Robust Neural Architecture Search for Graph Neural Networks.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2023. <https://doi.org/10.1109/CVPR52729.2023.00787>

[10] Lanning Wei, Zhiqiang He, Huan Zhao, and Quanming Yao. “Search to Capture Long-Range Dependency with Stacking GNNs for Graph Classification.” *The Web Conference*, 2023. <https://doi.org/10.1145/3543507.3583486>

[11] Zhen Song et al. “FastGNAS: Accelerating and Scaling Graph Neural Architecture Search on Multi-GPUs via Ring-Based Model Migration.” *Proceedings of the ACM on Management of Data*, 4(3), article 182, 2026. <https://doi.org/10.1145/3802059>

[12] Matthias Fey and Jan E. Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019. <https://arxiv.org/abs/1903.02428>

[13] Yu Rong, Wenbing Huang, Tingyang Xu, and Junzhou Huang. “DropEdge: Towards Deep Graph Convolutional Networks on Node Classification.” *International Conference on Learning Representations*, 2020. <https://openreview.net/forum?id=Hkx1qkrKPr>

[14] Tianlong Chen, Yongduo Sui, Xuxi Chen, Aston Zhang, and Zhangyang Wang. “A Unified Lottery Ticket Hypothesis for Graph Neural Networks.” *International Conference on Machine Learning*, PMLR 139:1695--1706, 2021. <https://proceedings.mlr.press/v139/chen21p.html>

[15] Hanqing Zeng, Hongkuan Zhou, Ajitesh Srivastava, Rajgopal Kannan, and Viktor Prasanna. “GraphSAINT: Graph Sampling Based Inductive Learning Method.” *International Conference on Learning Representations*, 2020. <https://openreview.net/forum?id=BJe8pkHFwS>

[16] Marco Dorigo, Vittorio Maniezzo, and Alberto Colorni. “Ant System: Optimization by a Colony of Cooperating Agents.” *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 26(1):29--41, 1996. <https://doi.org/10.1109/3477.484436>

[17] Frank Wilcoxon. “Individual Comparisons by Ranking Methods.” *Biometrics Bulletin*, 1(6):80--83, 1945. <https://doi.org/10.2307/3001968>

[18] Sture Holm. “A Simple Sequentially Rejective Multiple Test Procedure.” *Scandinavian Journal of Statistics*, 6(2):65--70, 1979.

## Appendix A. Reproduction Commands

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
env -u PYTHONPATH .venv/bin/python -m pytest
```

Run or resume a complete experiment grid:

```bash
env -u PYTHONPATH .venv/bin/run-phase2-revision-grid \
  --dataset Cora \
  --part all
```

Replace `Cora` with `CiteSeer`, `PubMed`, or `Flickr`. Generate the strict final analysis only after all 22 experiment cells validate:

```bash
env -u PYTHONPATH .venv/bin/analyze-phase2-revision
```

## Appendix B. Claim Boundary

The evidence supports the following statement:

> Under the frozen 15-seed local protocol, cosine-forest repaired joint search significantly outperformed the evaluated local UGS configuration on CiteSeer and Flickr at 70% edge retention, preserved every original nontrivial component, and introduced no additional isolated vertices. The Flickr UGS comparison exhibited a zero-variance collapse pattern. At 80% Flickr sparsity, GA+ACO showed a positive but nonsignificant accuracy difference from standard GA.

It does not support universal SOTA superiority, a significant ACO advantage, an accuracy benefit caused by repair, matched superiority over GASSIP/EGNAS, or claims that MAC reductions prove wall-time, memory, energy, carbon, robustness, or web-scale generalization.
