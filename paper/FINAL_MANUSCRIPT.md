---
title: "Resource-Aware Evolutionary Joint Search of Sparse Input Graphs and GNN Architectures"
author: "Tsigemariam Zewdu; Nebiyou Chaine; Dagim Abate; Firaol Ayana; Yetmegeta Ewunetu"
date: ""
---

**Group 16**

## Abstract

Graph neural networks depend jointly on the input graph and the neural architecture, yet searching both can be expensive and can damage connectivity when edge choices are unconstrained. This study asks whether a derivative-free evolutionary search can find useful sparse graph–architecture combinations under explicit predictive and message-cost objectives, and whether it improves on an otherwise identical random search. We represent a candidate as an undirected edge mask plus a valid two-to-four-layer architecture, repair masks to preserve observed-node incidence and retention bounds, and use three-objective Pareto selection over validation loss, retained-edge ratio, and normalized directed messages. The evaluation progresses from Cora controls to an unchanged ten-seed CiteSeer confirmation and a one-search-seed PubMed feasibility transfer, with frozen selections and test labels accessed only during final retraining. On CiteSeer’s predeclared wide-retention condition, evolution improved accuracy by 4.51 percentage points and Macro-F1 by 4.20 points while reducing normalized messages by 0.257 relative to matched random search, whereas PubMed showed smaller conditional final-model gains but random search retained higher Pareto hypervolume on both PubMed constraints. Thus, topology-aware evolution can improve a condition-specific predictive/message trade-off against matched random search, but it does not show general Pareto superiority or outperform a standard full-graph GCN, which defines the main boundary and future research need.

**Keywords:** graph neural networks; evolutionary search; graph sparsification; neural architecture search; multi-objective optimization; reproducibility

## 1. Introduction

Graph neural networks (GNNs) learn node representations by propagating information along edges. Their behavior therefore depends on two design objects: the graph that determines which messages can travel and the architecture that determines how those messages are transformed and aggregated. Standard GNNs such as GCN [1], GraphSAGE [2], and GAT [3] normally treat the observed graph as fixed. In noisy, redundant, or resource-constrained settings, however, retaining every edge may be unnecessary, while an architecture chosen independently of graph sparsity may be poorly matched to the remaining topology.

Graph neural architecture search addresses architectural choice, and graph sparsification addresses topology, but optimizing them independently can miss interactions between them. Recent systems already demonstrate differentiable joint graph and architecture optimization, evolutionary architecture search, robustness-oriented masks, and scalable search infrastructure [6–11]. This literature rules out a credible “first joint search” claim. It instead motivates a controlled question: when graph and architecture decisions are discrete, does an evolutionary optimizer provide a measurable benefit over a matched non-adaptive search after predictive quality, graph retention, and deployment-work proxies are considered together?

The main gap is comparative rather than categorical. Cross-paper accuracy and runtime tables cannot isolate the effect of the search strategy because published methods differ in search spaces, weight sharing, training fidelity, graph treatment, hardware, selection rules, and test access. GASSIP [6], for example, uses a differentiable weight-sharing supernet, whereas EGNAS [7] searches architectures and training hyperparameters without changing the input graph. A defensible evolutionary claim therefore needs a local control that receives the same representation, information, constraints, fidelity, and candidate budget. It also needs negative evidence to remain visible when the optimizer does not win.

This study makes four contributions:

- It specifies a joint discrete chromosome containing a canonical undirected edge mask and one of 2,025 valid heterogeneous GNN architectures.
- It introduces label-free topology priorities, hard retention and incidence repair, and Pareto objectives for validation loss, retained edges, and normalized directed-message cost.
- It evaluates evolution against matched random search through staged Cora controls, an unchanged ten-outer-seed CiteSeer confirmation, and a deadline-scoped PubMed feasibility transfer, while freezing selections before locked test evaluation.
- It reports failure cases, fidelity diagnostics, compute and memory costs, checksums, and an external-baseline audit rather than presenting unmatched literature values as reproduced results.

The remainder of the paper reviews adjacent graph and architecture search, defines the joint representation and leakage-controlled optimization protocol, states the research questions and experimental design, reports both positive and negative results, and closes with explicit validity limits and follow-up experiments. The central claim is deliberately narrow: evolution improved one predeclared CiteSeer predictive/message-cost condition relative to matched random search, but did not establish universal superiority.

## 2. Related Work and Comparative Gap

### 2.1 Graph neural architectures and architecture search

GCN [1], GraphSAGE [2], and GAT [3] provide different propagation rules: normalized convolution, neighborhood aggregation with a separate root transformation, and learned attention, respectively. Neural architecture search over such operations can choose layer types, depth, hidden width, skip connections, and training hyperparameters. Evolutionary approaches include EGNAS [7], BRKGA-GNN [8], and other genetic or hybrid systems. These methods support derivative-free selection of discrete designs, but evolutionary architecture search alone does not optimize the input graph.

Differentiable methods can reduce the cost of comparing architectures by training a supernet and relaxing categorical decisions. LRGNN [10] searches depth and skip connectivity while analyzing representation behavior. Weight sharing can substantially reduce search cost, but it also changes the question: inherited weights and proxy rankings need not agree with from-scratch candidate rankings. Our study uses independent candidate weights so that evolutionary and random search are compared under the same evaluation process; it does not claim that this process is cheaper than a supernet.

### 2.2 Graph structure and joint graph–architecture optimization

Graph sparsification removes or reweights edges to reduce propagation or denoise topology. Simple similarity-based pruning may fragment a graph, especially when it repeatedly favors already well-connected regions. GASSIP [6] directly demonstrates differentiable joint graph sparsification, operation search, and network pruning, so joint graph–architecture optimization is established prior art. G-RNA [9] further illustrates the connection between architecture, graph masking, and robustness. The remaining opportunity is to compare optimization paradigms under matched conditions and to make topology validity an explicit part of discrete variation.

### 2.3 Resource objectives, fidelity, and reproducibility

Reporting a model’s parameter count after search is not the same as resource-aware search. A resource quantity must influence selection or constrain the admissible candidates. Our work places edge retention and directed-message count directly in a three-objective search. FastGNAS [11] emphasizes that search infrastructure and candidate execution are themselves scalability concerns. We consequently separate search cost, final-training cost, and deployment proxies; a reduction in message count is not relabelled as measured energy or latency.

Low-fidelity candidate training introduces another threat. If short training reverses candidate rankings, increasing population size merely evaluates more noisy proxies. We therefore compare validation-loss ranks at 30 and 120 epochs on paired initializations. The diagnostic is reported, not used after the fact to change the completed search.

### 2.4 Property comparison

Table 1 distinguishes the properties needed for the present question. P1 denotes input-graph optimization; P2 architecture optimization; P3 derivative-free evolutionary control of graph or architecture decisions; P4 a resource quantity entering search; and P5 robustness evaluation under perturbed conditions. “Not evaluated” is not evidence that a method cannot support the property. GASSIP and EGNAS entries describe their publications and were not reproduced in this study.

**Table 1. Property-oriented comparison of representative approaches.**

| Method | P1 graph | P2 architecture | P3 evolutionary | P4 resource-aware search | P5 robustness test |
|---|:---:|:---:|:---:|:---:|:---:|
| Fixed full-graph GCN [1] | No | No | No | No | No |
| EGNAS [7] | No | Yes | Yes | No matched graph-resource objective | Not evaluated |
| BRKGA-GNN [8] | No | Yes | Yes | Not established here | Not evaluated |
| G-RNA [9] | No separate input-graph genotype | Yes | No | Not established here | Yes |
| GASSIP [6] | Yes | Yes | No; differentiable | Yes | Not evaluated |
| Proposed method | Yes | Yes | Yes | Yes | Not evaluated |

The proposed method therefore implements P1–P4. P5, a controlled differentiable reproduction, representation-diversity analysis, and evidence on genuinely large graphs remain future work. This boundary is important: multiple citation datasets demonstrate transfer, not robustness or large-scale scalability.

## 3. Method

### 3.1 Problem definition

Let $G=(V,E,X,Y)$ be a transductive node-classification graph with nodes $V$, observed undirected edges $E$, row-normalized features $X$, and labels $Y$. The public split partitions labelled nodes into training, validation, and locked test sets. A candidate is

$$
C=(M,O),
$$

where $M\in\{0,1\}^{|E|}$ is a mask over canonical unique undirected edge pairs and $O$ is a valid neural architecture. Decoding $M$ restores both stored directions of every retained pair. Candidate weights $W_C$ are optimized only with training labels. Validation labels produce the predictive search objective; test labels are unavailable until a compromise has been frozen and retrained from scratch.

### 3.2 Architecture grammar

An architecture has two, three, or four message-passing layers. Each layer uses GCN, mean GraphSAGE, or GAT. A shared hidden width is selected from $\{16,32,64\}$, dropout from $\{0,0.3,0.5\}$, and depth-three or depth-four models may enable equal-width hidden residual connections. Hidden GAT layers use four concatenated heads; output GAT layers use one non-concatenated head. ReLU and the selected dropout follow hidden layers, while the output layer returns class logits.

The fixed-length encoding is

$$
[d,o_1,o_2,o_3,o_4,w,p,r],
$$

with $-1$ padding for unused operator positions. The grammar contains 81 depth-two, 486 depth-three, and 1,458 depth-four designs, for 2,025 legal architectures. Every design completed an actual Cora forward pass, training-loss computation, and backward pass before search began.

In the matched resubmission experiments, the fixed two-layer 64-channel GCN
defines a hard message-passing-MAC ceiling at the applicable edge budget. The
search samples only grammar members at or below this ceiling, and architecture
variation is repaired back into that eligible set. Architecture-only search
uses the analogous full-graph GCN ceiling. The ceiling and eligible-architecture
count are logged for every dataset and condition; full-graph GCN, GAT, and
GraphSAGE are reported as contextual references rather than mislabelled as
sparse-budget-matched models.

### 3.3 Topology-aware graph variation and repair

Naive independent bit mutation can remove all incident edges from low-degree nodes. The revised method assigns every observed edge $(u,v)$ a label-free priority formed from equal-weight normalized components:

$$
q_{uv}=\frac{1}{3}\left(\widetilde{\cos}(X_u,X_v)+
\widetilde{J}(N(u),N(v))+\widetilde{D}(u,v)\right),
$$

where $\widetilde{\cos}$ is normalized endpoint-feature cosine similarity, $\widetilde{J}$ is normalized open-neighborhood Jaccard similarity, and $\widetilde{D}$ is normalized endpoint-degree importance. These quantities may use the full observed feature matrix and topology but never validation or test labels.

Uniform graph crossover is followed by retention-preserving swaps. Mutation chooses from small random pools, preferring removal of a low-priority eligible edge and addition of a high-priority absent edge. For the resubmission study, the full repair strengthens the earlier minimum-incidence rule by computing a deterministic maximum-priority spanning forest with Kruskal's algorithm inside every connected component of the original graph. Forest edges are mandatory. Non-forest edges are then added or removed in deterministic priority order until the integer-rounded target is met. Thus, retained undirected pairs remain complete, every original component remains connected internally, disconnected input components are never artificially joined, and original isolates remain isolates. Because CiteSeer's forest alone requires 63.47% retention, the matched repaired budgets are fixed at 70% and 90%.

![](figures/joint_chromosome_repair.svg)

**Figure 1.** The joint chromosome concatenates a binary mask over canonical undirected input edges with a fixed eight-gene GNN encoding. Variation may yield a disconnected raw mask; repair inserts the maximum-priority spanning forest and adjusts only non-backbone edges to reach the exact budget. Neural architecture genes are not graph edges and are unaffected by connectivity repair.

### 3.4 Multi-objective fitness and compromise selection

The search minimizes

$$
\mathbf{f}(C)=
\left(
L_{\mathrm{val}}(C),
\frac{|E_M|}{|E|},
\frac{m(C)}{m_{\mathrm{GCN,full}}}
\right),
$$

where $L_{\mathrm{val}}$ is validation cross-entropy at the selected candidate checkpoint, $|E_M|/|E|$ is unique-edge retention, and $m(C)$ is a transparent directed-message count determined by the retained graph, layer operators, and GAT heads. The denominator is the full-graph two-layer GCN message count. This proxy represents propagation work; it is not energy, memory, or measured latency.

NSGA-II-style nondominated sorting and crowding select evolutionary parents and survivors [4]. Pareto hypervolume uses the fixed reference point $\mathbf{r}=(2.5,1.0,10.0)$. After a run, one compromise is selected without test information by minimizing

$$
s(C)=\frac{1}{3}\sum_{j=1}^{3}\frac{f_j(C)}{r_j}.
$$

Two graph constraints are retained as a predeclared ablation: **high**, retaining 70–95% of edges, and **wide**, retaining 50–95%. Results from both are reported.

### 3.5 Evolution and matched random control

Evolution uses population 12, crossover probability 0.8, architecture mutation probability 0.2, graph swap fraction 0.005, and deterministic validity repair. Random search samples the same joint representation under the same constraints. Each method receives exactly 60 unique candidates per constraint and outer seed. Both use identical candidate fidelity, initialization derivation, training/validation information, objective definitions, hypervolume reference, and final compromise rule. This matched random control is the causal comparison for the optimizer; external paper numbers are not.

**Algorithm 1. Leakage-controlled joint search.**

```text
Input: canonical graph E, features X, train/validation masks,
       architecture grammar A, retention constraint R, candidate budget B
Precompute label-free edge priorities q
Initialize a unique repaired population of candidates C = (M, O)
while fewer than B unique candidates have been evaluated:
    train each new candidate's weights using training labels only
    compute validation loss, retained-edge ratio, and message cost
    if method is evolution:
        nondominated-sort and crowd the evaluated population
        select, cross, mutate, and repair new joint candidates
    else:
        sample new valid joint candidates from the same representation
construct the Pareto set and compute fixed-reference hypervolume
choose the minimum normalized-reference compromise
freeze the compromise and hash the complete pre-test selection
for each predeclared final initialization seed:
    retrain the frozen candidate from scratch
    evaluate the locked test set exactly once
```

Figure 2 summarizes the information boundary.

![](figures/search_pipeline.svg)

**Figure 2.** Search uses training labels to fit weights and validation labels to rank candidates. Test labels enter only after a compromise and its pre-test hash are frozen.

### 3.6 Complexity

Let $n=|V|$, $m=|E|$, $P$ be the population size, $G$ the number of generations, $T$ the candidate-training epochs, and $d$ a representative hidden width. The direct graph genome requires $O(m)$ bits per candidate and the architecture genome has constant length, so population storage is $O(Pm+n+m)$. Feature-cosine preprocessing costs $O(md_x)$; neighborhood-overlap cost depends on adjacency intersections and is bounded in the implementation by iterating observed endpoint neighborhoods.

Sorting edges and constructing the maximum-priority forest with Kruskal costs $O(m\log m+m\alpha(n))$, where $\alpha$ is the inverse Ackermann function. A repair is $O(m\log m+m\alpha(n))$ if the forest and rankings are rebuilt and $O(m)$ after the invariant forest and both frozen priority orders are cached. Candidate training costs $O(T(|E_M|d+nd^2))$ for a GCN-like layer stack, with the corresponding attention-head factor for GAT. The complete evolutionary run is therefore

$$
O\!\left(m\log m+m\alpha(n)+PG\left[T(|E_M|d+nd^2)+m\right]\right)
$$

with cached rankings, while three-objective nondominated sorting adds $O((PG)^2K)$ in the current all-candidate implementation for $K=3$. Training remains the dominant term. These bounds establish implementation cost; they do not by themselves establish wall-time scalability.

## 4. Experimental Design

### 4.1 Research questions

- **RQ1:** Does naive joint evolution improve the Cora accuracy–sparsity trade-off over joint random, graph-only, architecture-only, and sequential controls?
- **RQ2:** After topology and resource objectives are introduced, does evolution improve Pareto quality or the frozen predictive/message trade-off relative to matched random search across Cora, CiteSeer, and PubMed?
- **RQ3:** How reliable is low-fidelity candidate ranking, and what search, memory, model, message, and latency costs accompany the results?
- **RQ4:** How does the selected method compare with a standard full-graph GCN, and what can legitimately be said about GASSIP and EGNAS?

These questions reflect the experiments actually completed. A matched differentiable implementation, representation-diversity study, and perturbation robustness experiment are not silently treated as answered.

### 4.2 Datasets and splits

We use the checksum-validated PyTorch Geometric Planetoid public splits [5,12]. Features are row-normalized. Edges are canonicalized into unique undirected pairs; stored directions are reconstructed for training.

**Table 2. Dataset contracts.**

| Dataset | Nodes | Features | Classes | Unique undirected edges | Train | Validation | Locked test | Original isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 5,278 | 140 | 500 | 1,000 | 0 |
| CiteSeer | 3,327 | 3,703 | 6 | 4,552 | 120 | 500 | 1,000 | 48 |
| PubMed | 19,717 | 500 | 3 | 44,324 | 60 | 500 | 1,000 | 0 |

The setting is transductive: all-node features and the observed topology may support label-free preprocessing, while only training labels update weights and validation labels select candidates.

### 4.3 Staged controls and budgets

The study was phase-gated so that each component could fail independently before joint claims were made.

**Table 3. Main experimental stages.**

| Stage | Purpose | Candidate/search budget | Outer search seeds | Final evaluation |
|---|---|---:|---:|---:|
| Fixed GCN and reference sparsification | Establish data/training and graph-operation controls | 180 sparse-model fits | 5 model seeds; 5 graph seeds for random | One locked test per fit |
| Architecture-only Cora | Evolution vs random over 2,025 designs | 40 per method/seed | 3 | 3 retrains/winner |
| Graph-only Cora | Direct and compact representations | 40 per representation/method/seed | 3 | 3 retrains/winner |
| Naive joint Cora | Joint and ablation controls | 40 per condition/seed | 3 | 3 retrains/winner |
| Resource-aware Cora | Revised topology-aware Pareto search | 60 per method/constraint/seed | 3 | 3 retrains/compromise |
| Unchanged CiteSeer confirmation | Confirm frozen method | 60 per method/constraint/seed | 10 | 3 retrains/compromise |
| PubMed feasibility | Third-dataset deadline transfer | 60 per method/constraint | 1 | 3 retrains/compromise |

Candidate models in the final resource-aware protocol train for at most 80 epochs with patience 20. Final models train for at most 200 epochs with patience 50. The separate fidelity study trains the same twelve deterministic high-retention candidates for 30 and 120 epochs from paired initial weights.

### 4.4 Metrics and uncertainty

Predictive metrics are accuracy and Macro-F1. Resource outcomes include retained unique-edge ratio, normalized directed messages, trainable parameters, and median inference latency. Search outcomes include fixed-reference Pareto hypervolume, front size, actual epochs, summed training time, end-to-end wall time, peak resident memory, failures, duplicate proposals, and test-access counts.

For repeated search, the statistical unit is the outer seed. Three final retrains are averaged within each outer seed before method differences are summarized. We report sample means, sample standard deviations, paired mean differences, and 95% paired Student-$t$ intervals. These intervals are unadjusted and secondary outcomes are not converted into a universal superiority claim. PubMed has only one outer seed, so its three final initialization seeds quantify conditional training variability, not search uncertainty.

### 4.5 Software and execution environment

Experiments ran CPU-only on x86-64 Linux under WSL2 with Python 3.10.12, PyTorch 2.6.0+cpu, PyTorch Geometric 2.8.1, NumPy 2.2.6, and SciPy 1.15.3. Configurations, seeds, environment versions, Git state, per-candidate records, frozen selections, and checksums are recorded in each artifact. The repository test suite contains 66 passing tests covering data contracts, edge invariants, architecture validity, deterministic search, hypervolume, hard budgets, reporting, and the train/validation/test boundary.

## 5. Results

### 5.1 Foundational Cora controls and the negative naive-joint result (RQ1)

The fixed full-graph two-layer GCN reached 0.8132 ± 0.0061 accuracy and 0.8019 ± 0.0065 Macro-F1 over five seeds. Simple sparsification degraded accuracy even at 90% random retention: the paired change was −0.0112, with 95% interval [−0.0153, −0.0072]. Structural diagnostics explained part of the risk: removing only 10% of edges at random created 56.4 isolated nodes on average, motivating later incidence-preserving repair.

Architecture-only and graph-only searches did not establish an evolutionary advantage with three outer seeds. Architecture evolution reached 0.7966 ± 0.0155 accuracy versus 0.7997 ± 0.0102 for random, a paired difference of −0.0031 [−0.0563, 0.0501]. Direct-mask graph evolution reached 0.7954 ± 0.0124 versus 0.7871 ± 0.0146, a promising +0.0083 mean difference whose interval [−0.0543, 0.0710] crossed zero. Compact graph evolution showed no advantage.

Naive validation-loss-only joint evolution was a clear warning. It selected the sparsest mean graph but lost predictive quality and underperformed architecture-only evolution.

**Table 4. Locked Cora outcomes for the naive joint-search ablation.**

| Condition | Accuracy | Macro-F1 | Retained-edge ratio |
|---|---:|---:|---:|
| Joint evolution | 0.7407 ± 0.0205 | 0.7273 ± 0.0236 | 0.6405 ± 0.0988 |
| Joint random | 0.7486 ± 0.0402 | 0.7403 ± 0.0319 | 0.6764 ± 0.0217 |
| Graph-only evolution | 0.7786 ± 0.0124 | 0.7683 ± 0.0129 | 0.6914 ± 0.0758 |
| Architecture-only evolution | **0.7984 ± 0.0067** | **0.7902 ± 0.0075** | 1.0000 ± 0 |
| Sequential evolution | 0.7513 ± 0.0360 | 0.7433 ± 0.0310 | 0.6953 ± 0.0786 |

Architecture-only minus joint-evolution accuracy was +0.0578, and the corresponding interval excluded zero. The conclusion for RQ1 is negative: with 40 candidates and naive bit variation, joint evolution did not improve the accuracy–sparsity trade-off. This result motivated, but is not erased by, the later topology/resource-aware revision.

### 5.2 Revised Pareto search on Cora (RQ2–RQ3)

The revised Cora experiment evaluated 720 candidates, 24 fidelity fits, and 36 final retrains without failures or search-time test access. Random search had higher observed mean hypervolume under both constraints: 4.1886 versus 3.8790 under high retention and 6.5014 versus 5.6454 under wide retention. The paired evolution-minus-random intervals crossed zero.

Wide evolution nevertheless gave the most encouraging compromise-level outcome: 0.7541 ± 0.0154 accuracy versus 0.7446 ± 0.0203, with lower mean normalized messages and substantially fewer selected parameters. The accuracy difference was +0.0096 [−0.0095, 0.0286], so Cora remained development evidence rather than confirmation. Thirty-versus-120-epoch validation-loss ranks had Spearman ρ = 0.5385, indicating only moderate fidelity.

### 5.3 Unchanged CiteSeer confirmation (RQ2)

The frozen method and all four method hashes were transferred unchanged to CiteSeer. Ten paired outer seeds produced 2,400 unique candidate evaluations and 120 locked final retrains. There were zero search failures and zero search/fidelity test accesses; every candidate retained exactly the original 48 isolates and introduced no new ones.

The primary hypervolume result did not establish evolutionary superiority. Under high retention, evolution minus random was +0.0497 [−0.0405, 0.1398]; under wide retention it was −0.0607 [−0.2168, 0.0953]. Both intervals crossed zero.

The frozen wide-retention compromise did produce a statistically supported secondary trade-off.

**Table 5. CiteSeer locked outcomes; mean ± sample SD over ten outer-seed means.**

| Constraint/method | Accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | 0.6838 ± 0.0281 | 0.6551 ± 0.0253 | 0.8099 ± 0.0207 | 0.7723 ± 0.1910 | 279,728 ± 177,902 |
| High random | 0.6620 ± 0.0364 | 0.6308 ± 0.0331 | 0.8146 ± 0.0183 | 1.0773 ± 0.1962 | 157,031 ± 77,610 |
| Wide evolution | **0.6885 ± 0.0162** | **0.6571 ± 0.0173** | 0.7092 ± 0.0304 | **0.6927 ± 0.1661** | 284,890 ± 139,170 |
| Wide random | 0.6435 ± 0.0467 | 0.6151 ± 0.0430 | 0.7106 ± 0.0320 | 0.9493 ± 0.2307 | 179,270 ± 62,518 |

Wide evolution minus random improved accuracy by +0.0451 [+0.0137, +0.0764], improved Macro-F1 by +0.0420 [+0.0131, +0.0709], and reduced normalized messages by −0.2566 [−0.4385, −0.0748]. Eight of ten outer seeds favored evolution in accuracy, nine of ten in Macro-F1, and nine of ten had lower message cost. Edge retention was essentially unchanged: −0.0014 [−0.0401, +0.0373]. High retention showed a reliable message reduction but predictive intervals crossed zero.

This answers the narrow part of RQ2 positively: under the frozen wide condition, evolution found better final predictive/message compromises than matched random search. It does not answer the primary Pareto question positively, because mean wide hypervolume was lower.

### 5.4 PubMed feasibility transfer (RQ2–RQ3)

PubMed used the same algorithm with one outer seed because of the submission deadline. The run completed 240 search candidates, 24 fidelity fits, and 12 final retrains. Random search again had higher hypervolume in both constraints: 4.0356 versus 3.5912 under high retention and 6.4846 versus 6.1931 under wide retention.

Conditional on that one search seed, evolution’s frozen compromises were more accurate than matched random on all three final initialization seeds in both constraints.

**Table 6. PubMed locked outcomes; mean ± sample SD over three final initializations conditional on one outer seed.**

| Constraint/method | Accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | **0.7733 ± 0.0006** | **0.7673 ± 0.0006** | 0.8025 | **0.6565** | 32,227 |
| High random | 0.7660 ± 0.0035 | 0.7592 ± 0.0049 | 0.7941 | 0.7406 | 32,137 |
| Wide evolution | **0.7677 ± 0.0031** | **0.7631 ± 0.0025** | 0.6681 | **0.6375** | 32,131 |
| Wide random | 0.7513 ± 0.0067 | 0.7457 ± 0.0078 | 0.6343 | 0.8693 | 16,595 |

High evolution gained 0.0073 accuracy and reduced normalized messages by 0.0841; wide evolution gained 0.0163 accuracy and reduced messages by 0.2318. Both evolutionary compromises retained slightly more edges, and wide evolution used 15,536 more parameters. Because the outer search was not repeated, these are feasibility signals, not confidence intervals for the search strategy. Fidelity was weak: ρ = 0.3287, with only one of three high-fidelity top-quartile candidates recovered at low fidelity.

### 5.5 Standard-GCN boundary (RQ4)

The strongest selected search model did not surpass a standard full-graph GCN. On CiteSeer, the ten-seed GCN reached 0.7068 ± 0.0058 accuracy versus 0.6885 ± 0.0162 for wide evolution. Evolution retained about 29% fewer edges and used about 31% fewer normalized messages, but used approximately 225,524 more parameters and measured 85.32 ms slower; its message proxy therefore did not translate to end-to-end latency.

On PubMed, the ten-seed GCN reached 0.7915 ± 0.0044 accuracy and 0.7883 ± 0.0034 Macro-F1 with 8,067 parameters and 11.34 ms median inference. High evolution reached 0.7733 accuracy with 32,227 parameters and 131.73 ms. Evolution reduced edges and message count, but the GCN remained more accurate, smaller, and faster. The claim is therefore evolution versus matched random search—not superiority over standard GNN training.

### 5.6 Published external context, not reproduction (RQ4)

**Table 7. Published accuracy context; protocols are unmatched.**

| Method | Cora | CiteSeer | PubMed | Status in this study |
|---|---:|---:|---:|---|
| GASSIP [6] | 83.20 ± 0.42 | 71.41 ± 0.57 | 79.50 ± 0.30 | Published values only; no authoritative public implementation located |
| EGNAS-10 [7] | 83.80 | 73.90 | 79.50 | Published values only; official legacy stack failed import compatibility audit |
| Full-graph GCN | 81.32 ± 0.61 | 70.68 ± 0.58 | 79.15 ± 0.44 | Executed locally under locked protocols |
| Resource-aware evolution | 75.41 ± 1.54 (wide) | 68.85 ± 1.62 (wide) | 77.33 ± 0.06 (high) | Executed locally; evidence levels differ by dataset |

These numbers must not be read as a leaderboard. GASSIP uses differentiable graph/operation/weight sparsification and a weight-sharing supernet. EGNAS does not optimize the input graph, uses inherited parameter sharing, and its released loop reads test accuracy during training. Their software, budgets, selection rules, hardware, and statistical units are not matched to ours. Neither method was reproduced here.

### 5.7 Cost and fidelity summary (RQ3)

**Table 8. Resource-aware execution cost.**

| Dataset | Search candidates | Final retrains | Fidelity ρ | Summed candidate-training time | End-to-end recorded wall time | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 720 | 36 | 0.5385 | 2,576 s | 51.1 min | 589 MiB |
| CiteSeer | 2,400 | 120 | 0.7692 | 19,108 s | 17 h 11 min | 867 MiB |
| PubMed | 240 | 12 | 0.3287 | 2,276 s | 1 h 13 min | 1.03 GiB |

CiteSeer’s end-to-end time includes substantial process descheduling; summed training time is more informative for compute demand. Candidate count was matched between search strategies, but actual epochs and per-epoch work can differ through early stopping, architecture type, GAT heads, and edge retention. Equal candidates should therefore not be described as equal energy or equal wall-clock compute.

### 5.8 Answers to the research questions

- **RQ1:** No. Naive joint evolution selected sparser Cora graphs but was less accurate than architecture-only evolution and did not beat joint random search.
- **RQ2:** Partly. The revised method did not improve primary mean hypervolume consistently. It did improve the predeclared wide CiteSeer final predictive/message trade-off over matched random search across ten paired outer seeds. PubMed supported the direction conditionally, but one outer seed cannot confirm it.
- **RQ3:** Fidelity is dataset-dependent, from weak on PubMed to reasonably strong in global rank on CiteSeer, while top-quartile recovery remains imperfect. The search is feasible on these citation graphs but incurs meaningful CPU time, memory, parameters, and latency.
- **RQ4:** The standard full-graph GCN remains the stronger accuracy/parameter/latency baseline. GASSIP and EGNAS provide relevant literature context but were not reproduced and cannot support controlled superiority claims.

## 6. Discussion

The experiments show why the optimizer and the representation must be evaluated together. Evolution had little room to help when independent mask mutation routinely damaged topology and a scalar validation-loss objective ignored deployment cost. Topology-aware swaps and hard incidence repair removed one failure mode, while Pareto selection preserved candidates with distinct predictive/resource trade-offs. CiteSeer suggests that adaptive variation can exploit this structured space better than random proposals for the final wide-retention compromise, even when its aggregate front hypervolume is not better.

The mismatch between hypervolume and final accuracy is not a contradiction. Hypervolume rewards coverage across all three objectives, whereas the normalized-reference rule chooses one point. A method can generate a smaller or differently shaped front yet place one candidate near the compromise region. This is precisely why the primary and secondary outcomes must both remain visible. The present result supports one operational decision rule, not general Pareto dominance.

PubMed also reveals a fidelity problem. A 30-epoch proxy preserved rankings poorly, and one outer seed cannot show whether the observed final gains are stable to search randomness. Scaling the candidate count without repairing fidelity could amplify noise rather than evidence. Successive halving, learning-curve extrapolation, or multi-fidelity selection should be evaluated under a frozen protocol before claiming that larger search is better.

Finally, edge/message reductions are not synonymous with deployment efficiency. Selected CiteSeer models used more parameters and higher measured latency despite sending fewer normalized messages. Operator kernels, attention heads, memory access, and framework overhead matter. A future objective should include parameters and a carefully measured hardware-specific latency term, but adding it after observing these tests would define a new experiment rather than rescue the current one.

## 7. Threats to Validity and Limitations

**Internal validity.** Candidate counts are matched, but early stopping and architecture-dependent operations yield unequal actual compute. Evolutionary candidates are correlated through ancestry, and final-model intervals use the outer search seed—not individual candidates—as the unit. Cora has already been used for method development and cannot serve as untouched confirmation. The Pareto reference point and equal-weight compromise score are fixed design choices rather than universally optimal preferences.

**Statistical conclusion validity.** CiteSeer has ten paired outer seeds, but accuracy and Macro-F1 are secondary outcomes and their intervals are unadjusted for multiple reported metrics and constraints. The primary hypervolume intervals cross zero. PubMed’s three retrains share one selected search result and cannot substitute for independent search seeds. Cora’s three-seed intervals are wide.

**Construct validity.** Directed-message count approximates propagation work but is not energy, memory traffic, or latency. Retained edges do not by themselves measure information preservation. Accuracy and Macro-F1 do not measure over-smoothing or representation diversity. The study implements no adversarial perturbation, missing-feature, or distribution-shift condition, so it provides no robustness evidence.

**External validity.** Cora, CiteSeer, and PubMed are small transductive citation benchmarks. PubMed is larger than the other two but does not establish web-scale or inductive scalability. The direct $O(|E|)$ mask is unsuitable for very large graphs without a compact generator, partitioned search, or sampling. Results may change on heterophilous, temporal, directed, attributed-edge, or multi-label graphs.

**Comparative validity.** GASSIP code was not authoritatively located, and EGNAS could not be executed in the validated CPU environment without a separate legacy dependency stack. More importantly, both publications use materially different search and evaluation protocols. Their reported results are contextual, not reproduced baselines.

**Literature-review validity.** The supporting review is PRISMA-informed rather than a complete PRISMA 2020 systematic review. Full three-database deduplication, full-text exclusion accounting, and the original quality instrument are incomplete. Novelty wording is consequently conservative and avoids “first” or state-of-the-art claims.

## 8. Conclusion and Future Work

This study built and audited a discrete resource-aware joint search for input-graph masks and GNN architectures. Naive joint evolution failed on Cora, while a topology-aware Pareto revision produced a reproducible but condition-specific advantage over matched random search on CiteSeer: higher accuracy and Macro-F1 with lower directed-message cost under the frozen wide-retention condition. PubMed supported the same final-model direction conditionally, but random search retained higher hypervolume and the single outer seed prevents confirmation. Across datasets, the standard full-graph GCN remained the strongest practical accuracy/parameter/latency reference.

The next experiments are therefore concrete. First, repeat the unchanged PubMed search over at least five and preferably ten predeclared outer seeds. Second, add parameter and hardware-latency objectives and test whether message reductions become real deployment gains. Third, run a matched differentiable comparator in an isolated, leakage-correct environment, then extend evaluation to representation diversity, controlled perturbations, missing features, heterophilous graphs, and genuinely larger benchmarks. These steps can broaden the claim; the present evidence should remain a narrow positive result with explicit negative boundaries.

## Artifact Availability

The project repository contains source code, frozen YAML configurations, dataset checksum contracts, test suites, decision and experiment logs, phase summaries, exact commands, environment records, and artifact hashes. Generated datasets and result directories are intentionally excluded from version control because the complete result set is large; their reportable paths and SHA-256 checksums are recorded in the documentation. At the time of this manuscript draft, no public archival DOI or release URL has been created. A public repository snapshot and immutable archive must therefore be added before any submission form claims public artifact availability.

## Author Contributions

All authors contributed to the project as Group 16. A venue-specific CRediT contribution statement should be confirmed by the authors before external submission rather than inferred automatically from the repository history.

## References

[1] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” *International Conference on Learning Representations*, 2017. <https://arxiv.org/abs/1609.02907>

[2] William L. Hamilton, Rex Ying, and Jure Leskovec. “Inductive Representation Learning on Large Graphs.” *Advances in Neural Information Processing Systems*, 2017. <https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html>

[3] Petar Veličković et al. “Graph Attention Networks.” *International Conference on Learning Representations*, 2018. <https://arxiv.org/abs/1710.10903>

[4] Kalyanmoy Deb et al. “A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II.” *IEEE Transactions on Evolutionary Computation*, 6(2), 2002. <https://doi.org/10.1109/4235.996017>

[5] Zhilin Yang, William W. Cohen, and Ruslan Salakhutdinov. “Revisiting Semi-Supervised Learning with Graph Embeddings.” *International Conference on Machine Learning*, 2016. <https://proceedings.mlr.press/v48/yanga16.html>

[6] Beini Xie et al. “Towards Lightweight Graph Neural Network Search with Curriculum Graph Sparsification.” *ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 2024. <https://doi.org/10.1145/3637528.3671706>

[7] Younkyung Jwa, Chang Wook Ahn, and Man-Je Kim. “EGNAS: Efficient Graph Neural Architecture Search Through Evolutionary Algorithm.” *Mathematics*, 12(23):3828, 2024. <https://doi.org/10.3390/math12233828>

[8] A. A. Silva, R. M. A. Silva, and P. Oliva. “An Approach Using BRKGA for Optimizing Graph Neural Network Architectures.” *Evolutionary Intelligence*, 19, article 100, 2026. <https://doi.org/10.1007/s12065-026-01208-0>

[9] Beini Xie, Heng Chang, Ziwei Zhang, et al. “Adversarially Robust Neural Architecture Search for Graph Neural Networks.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 8143–8152, 2023. <https://doi.org/10.1109/CVPR52729.2023.00787>

[10] Lanning Wei, Zhiqiang He, Huan Zhao, and Quanming Yao. “Search to Capture Long-Range Dependency with Stacking GNNs for Graph Classification.” *The Web Conference*, 2023. <https://doi.org/10.1145/3543507.3583486>

[11] Zhen Song et al. “FastGNAS: Accelerating and Scaling Graph Neural Architecture Search on Multi-GPUs via Ring-Based Model Migration.” *Proceedings of the ACM on Management of Data*, 4(3), article 182, 2026. <https://doi.org/10.1145/3802059>

[12] Matthias Fey and Jan E. Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019. <https://arxiv.org/abs/1903.02428>

## Appendix A. Exact Reproduction Commands

Create the environment and run the test suite:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
env -u PYTHONPATH .venv/bin/python -m pytest
```

Run the Cora development search:

```bash
env -u PYTHONPATH .venv/bin/run-cora-resource-aware-search \
  --config configs/search/cora_resource_aware_search.yaml
```

Run the unchanged CiteSeer confirmation and post-confirmation GCN context:

```bash
env -u PYTHONPATH .venv/bin/run-citeseer-resource-aware-confirmation \
  --config configs/search/citeseer_resource_aware_confirmation.yaml
env -u PYTHONPATH .venv/bin/run-citeseer-gcn-contextual \
  --config configs/baseline/citeseer_gcn_contextual.yaml
```

Run the PubMed GCN and feasibility search:

```bash
env -u PYTHONPATH .venv/bin/run-pubmed-contextual baseline
env -u PYTHONPATH .venv/bin/run-pubmed-contextual search
```

Smoke variants add `--smoke`. Long search commands support their documented resumable result directory where applicable. Exact seeds and every numerical setting reside in the named YAML files; the commands do not depend on hidden shell state.

## Appendix B. Claim Boundary

The manuscript supports the following sentence:

> Under the predeclared wide-retention CiteSeer protocol, topology-aware Pareto evolution selected compromises with higher final accuracy and Macro-F1 and lower directed-message cost than matched random search across ten paired outer seeds.

It does **not** support any of the following statements:

- evolution generally dominates random search;
- the primary Pareto-hypervolume outcome was positive;
- the method outperforms a standard GCN;
- PubMed independently confirms the search advantage;
- GASSIP or EGNAS was reproduced or beaten under a matched protocol;
- message reduction proves lower latency, memory, energy, or carbon cost; or
- three citation graphs establish robustness or scalability.
