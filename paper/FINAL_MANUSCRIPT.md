---
title: "Connectivity-Repaired Evolutionary Joint Search of Sparse Graphs and GNN Architectures"
author: "Tsigemariam Zewdu; Nebiyou Chaine; Dagim Abate; Firaol Ayana; Yetmegeta Ewunetu"
date: "11 December 2026"
---

**Group 16**

## Abstract

Graph neural network performance and cost depend jointly on the input graph and the message-passing architecture, but discrete edge search can fragment a graph and architecture search alone cannot exploit graph–model interactions. We propose an evolutionary chromosome that combines a symmetric undirected edge mask with a valid GCN/GAT/GraphSAGE architecture, enforces a message-passing-MAC ceiling, and repairs every candidate with a deterministic spanning forest. The method is evaluated against full-graph GCN, GAT, and GraphSAGE, random pruning, canonical DropEdge, and Unified GNN Sparsification (UGS) on Cora, CiteSeer, PubMed, and the medium-scale Flickr graph, using 15 paired seeds at 70% and 90% retention, locked test evaluation, normalized Dirichlet energy, and Holm-corrected Wilcoxon tests. On Flickr, the repaired joint method achieved 49.584 ± 0.570% accuracy at 70% retention and 50.095 ± 0.532% at 90%, significantly exceeding all six requested baselines at both budgets; relative to the strongest baseline, full-graph GraphSAGE, the paired median gains were 1.941 and 2.420 percentage points (Holm-adjusted p = 3.66 × 10⁻⁴ for both). It used 41.62M and 53.29M message-passing MACs at those budgets, compared with 70.22M for full GCN/GAT and 507.46M for full GraphSAGE, and retained higher descriptive representation diversity than every requested Flickr baseline. The advantage did not transfer to Cora, CiteSeer, or PubMed, and connectivity repair significantly improved accuracy over unrepaired joint search only on Cora, so the evidence supports a statistically significant medium-scale result rather than universal state-of-the-art superiority.

**Keywords:** graph neural networks; evolutionary search; graph sparsification; neural architecture search; connectivity repair; over-smoothing

## 1. Introduction

Graph neural networks (GNNs) propagate information along an observed graph. Their behavior therefore depends on two coupled design objects: the input edges that determine where messages travel and the neural architecture that transforms and aggregates those messages. Full-graph GCN [1], GraphSAGE [2], and GAT [3] are strong references, but a fixed graph may contain redundant or noisy edges. Conversely, pruning the graph without adapting the architecture may create a poor graph–model pairing.

Graph sparsification and neural architecture search address these design objects separately. DropEdge randomly removes edges during training to regularize deep GNNs [13], while Unified GNN Sparsification (UGS) jointly prunes graph edges and model weights [14]. GASSIP searches graph, operation, and parameter sparsity through a differentiable supernet [6]. These methods establish that graph or graph–architecture sparsification is prior art. The remaining question is comparative: can a discrete evolutionary joint search find a better accuracy–cost trade-off than strong GNN and sparsification baselines under a common local protocol?

This study answers that question without assuming that significance must favor the proposed method. The protocol was frozen before locked resubmission tests, uses 15 paired seeds per cell, and reports every completed condition. Full-graph models are contextual accuracy references; sparse methods are compared at exact 70% and 90% undirected-edge budgets. Message-passing MACs are constrained during search rather than reported only afterward, and over-smoothing is measured from hidden representations instead of inferred from accuracy.

The contributions are:

- a joint vector chromosome that separates input-edge genes from neural-architecture genes;
- deterministic spanning-forest repair that preserves every original connected component while meeting an exact feasible edge budget;
- a four-dataset, 15-seed comparison with full GCN/GAT/GraphSAGE, random pruning, DropEdge, and UGS under explicit edge and message-passing-MAC accounting;
- normalized Dirichlet-energy and paired Wilcoxon/Holm analysis, including Win/Tie/Loss summaries and a four-condition component ablation; and
- a statistically significant positive Flickr result reported together with negative transfer results on Cora, CiteSeer, and PubMed.

The central claim is deliberately bounded: the repaired joint method significantly outperformed all requested baselines on Flickr at both sparse budgets, but it was not universally superior across datasets.

## 2. Related Work and Comparative Gap

### 2.1 GNN architectures and evolutionary architecture search

GCN performs normalized graph convolution [1], GraphSAGE learns neighborhood aggregation with a separate root transformation [2], and GAT assigns learned attention to neighboring messages [3]. Evolutionary GNN architecture search includes EGNAS [7] and BRKGA-GNN [8]. Such methods can optimize discrete operators, depth, width, and skip connections, but architecture-only search retains the complete input graph.

### 2.2 Graph sparsification and over-smoothing

Random pruning is a necessary control because it separates the effect of fewer edges from an informed optimizer. DropEdge resamples a randomly reduced graph during every training epoch and evaluates on the full graph [13]; it is therefore a training regularizer rather than a static sparse deployment graph. UGS learns differentiable masks over both adjacency entries and weights, iteratively prunes them, rewinds the base weights, and retrains the resulting sparse graph–network pair [14]. UGS is especially relevant because it reduces both graph and parameter computation.

Over-smoothing causes node representations to become locally indistinguishable as propagation proceeds. DropEdge was motivated partly by this problem [13]. Accuracy alone is not a representation-collapse measure, so we directly evaluate normalized Dirichlet energy on the original graph.

### 2.3 Joint graph–architecture optimization

GASSIP is direct differentiable prior art for joint graph sparsification, operation selection, and network pruning [6]. G-RNA connects graph masks with robust architecture search [9], while LRGNN examines depth and skip connectivity [10]. These systems prevent a credible “first joint search” claim. Our contribution is instead a leakage-controlled comparison of a discrete evolutionary joint representation, connectivity repair, and locally executed baselines under matched seeds and explicit sparse budgets.

GASSIP and EGNAS remain useful published context, but their search spaces, weight sharing, software, budgets, and test-access rules are not matched to this study. They are not inserted into local significance tests.

## 3. Method

### 3.1 Problem and information boundary

Let G = (V, E, X, Y) be an attributed graph. Each non-self-loop undirected edge is represented once as the canonical pair (min(u,v), max(u,v)). A candidate is

**C = (M, O),**

where M is a binary edge-mask vector of length |E| and O is a valid GNN architecture. Decoding a retained pair restores both directed entries. Model weights are trained only with training labels, validation labels select checkpoints and search winners, and test labels are read once after the final seed-specific result is frozen. All-node features and observed topology may be used for label-free graph processing; validation and test labels never construct a mask or fitness value.

### 3.2 Joint chromosome and architecture grammar

The vector chromosome is

**[edge-mask bits M | d, o₁, o₂, o₃, o₄, w, p, r],**

where the first block is the edge mask and the second block encodes depth, up to four operators, hidden width, dropout, and a residual flag. Architectures use two to four GCN, mean-GraphSAGE, or GAT layers; widths are 16, 32, or 64; dropout is 0, 0.3, or 0.5; and equal-width hidden residuals are permitted for depths three and four. Unused operator positions have an explicit sentinel. The grammar contains 2,025 legal architectures.

For each edge budget, a two-layer 64-channel GCN defines a hard message-passing-MAC ceiling. Architectures exceeding that ceiling are excluded or repaired before training. Consequently, every proposed sparse candidate respects both the edge target and the fixed-GCN propagation ceiling.

### 3.3 Connectivity repair

Independent edge mutation may isolate nodes or split components. Repair assigns each observed edge a deterministic label-free priority from normalized endpoint-feature cosine similarity, open-neighborhood Jaccard similarity, and endpoint-degree importance. Kruskal’s algorithm constructs a maximum-priority spanning forest inside every original component. Forest edges are mandatory; candidate-selected non-forest edges are then retained, added, or removed in deterministic priority order until the integer-rounded target is reached. Repair never invents an edge and never joins components that were disconnected in the input.

![](figures/joint_chromosome_repair.svg)

**Figure 1.** Editable vector diagram of the joint edge-mask and architecture chromosome. Variation may disconnect a raw offspring; the spanning-forest backbone restores component connectivity before non-backbone edges are adjusted to the exact budget.

### 3.4 Evolutionary search

Every ablation search evaluates exactly 40 unique candidates. Evolution uses population 10, two elites, tournament size three, crossover probability 0.8, architecture-gene mutation probability 0.2, and graph-bit mutation probability 0.01. Candidate models train for at most 60 epochs with validation-loss patience 15. Validation loss is the sole search ranking criterion because edge retention and the MAC ceiling are hard constraints. The frozen winner is retrained for at most 200 epochs with patience 50 and receives one locked test evaluation.

The proposed method varies both graph and architecture genes and applies spanning-forest repair. The three ablations are architecture-only search on the full graph, graph-only search with the fixed GCN, and joint search without repair.

### 3.5 Baselines

The locally executed comparison contains:

1. **Full GCN, GAT, and GraphSAGE:** two layers, 64 hidden channels, 0.5 dropout, and the complete graph.
2. **Random pruning:** one static symmetric graph sampled at the target retention and used for training and inference.
3. **DropEdge:** a paper-faithful local implementation that resamples an exact symmetric edge subset every training epoch and uses the full graph for validation/test inference [13]. Training and inference costs are therefore reported separately.
4. **UGS:** a declared modern PyTorch/PyG reimplementation of iterative joint graph/weight sparsification [14]. Each round learns graph and weight masks, prunes 5% of current graph edges and 20% of current weights by mask magnitude, rewinds base weights, and repeats to the exact graph budget.

All fixed-backbone sparse baselines use the 64-channel GCN. DropEdge and UGS are faithful in their defining mechanics but are not claimed as executions of the authors’ original environments.

### 3.6 Metrics

Test accuracy is the primary predictive metric; Macro-F1 is retained in the machine-readable artifacts. Edge retention counts unique non-self-loop undirected pairs. Message-passing MACs count propagated message channels, include model-added self-loops, and remain separate from dense feature transformations. They are a transparent work proxy, not measured energy or universal latency.

Over-smoothing is evaluated with normalized Dirichlet energy. If zᵢ is the row-normalized final hidden representation of node i, then

**DE = (1/|E|) Σ(u,v)∈E ‖zᵤ − zᵥ‖₂².**

The original input-edge reference is used for every method, so deleting edges cannot mechanically increase the score. Higher DE indicates greater local representation diversity under this measure.

### 3.7 Complexity

Let n = |V|, m = |E|, P be population size, G the number of generations, and Ttrain one candidate-training cost. Constructing and sorting the maximum-priority forest costs

**O(m log m + m α(n)),**

where α is the inverse Ackermann function. A repair costs the same if rankings are rebuilt and O(m) after the invariant forest and priority orders are cached. The outer search costs

**O(m log m + m α(n) + PG(Ttrain + m)).**

The direct-mask population and repair state require O(Pm + n + m) storage. For a GCN-like candidate with T epochs and representative hidden width d, Ttrain = O(T(|E retained|d + nd²)); GAT introduces its attention-head factor. Training dominates in the measured runs. These bounds describe the implementation and do not alone prove wall-clock scalability.

## 4. Experimental Design

### 4.1 Research questions

- **RQ1:** At 70% and 90% retention, does repaired joint search improve test accuracy over the six requested strong baselines under the declared edge and MAC accounting?
- **RQ2:** What edge, message-passing-MAC, and Dirichlet-energy trade-offs accompany accuracy?
- **RQ3:** Which contribution comes from architecture search, graph sparsification, joint optimization, and connectivity repair?
- **RQ4:** Does the result transfer from citation graphs to the medium-scale Flickr graph?

### 4.2 Datasets

**Table 1. Dataset contracts and official fixed splits.**

| Dataset | Nodes | Features | Classes | Unique undirected edges | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 5,278 | 140 | 500 | 1,000 |
| CiteSeer | 3,327 | 3,703 | 6 | 4,552 | 120 | 500 | 1,000 |
| PubMed | 19,717 | 500 | 3 | 44,324 | 60 | 500 | 1,000 |
| Flickr | 89,250 | 500 | 7 | 449,878 | 44,625 | 22,312 | 22,313 |

Cora, CiteSeer, and PubMed use PyG Planetoid public splits [5,12]. Flickr uses the fixed artifact distributed for GraphSAINT/PyG [15] and is the reviewer-approved medium-scale alternative to ogbn-arxiv. All graphs use full-batch training and exact full-graph validation/test inference.

### 4.3 Frozen protocol and statistics

The paired seeds are 3101–3115. Every dataset/method/budget cell therefore contains 15 independent runs. The primary sparse budget is 70%; 90% is secondary. A 50% repaired condition is infeasible because CiteSeer’s spanning forest alone requires 63.47% retention.

For every cell we report mean ± sample standard deviation. The repaired method is compared with each of six baselines using a two-sided paired Wilcoxon signed-rank test with the Pratt convention for zero differences. Holm correction controls the six-comparator family within each dataset and budget at α = 0.05. “+” is a significant repaired-method win, “−” a significant loss, and “=” a nonsignificant result; a tie is not proof of equivalence.

The frozen grid contains 36 baseline cells and 20 ablation cells: 840 final seed-level outcomes, 12,000 ablation candidate fits, and exactly one locked test evaluation per completed seed. All 56 cells completed.

Citation-graph runs used four CPU threads on x86-64 Linux/WSL2. Flickr ran CPU-only on an Apple M4 Pro host with 48 GB unified memory. All Flickr methods and seeds used the same host and software environment; no cross-hardware runtime ranking is made.

## 5. Results

### 5.1 Primary 70% comparison

**Table 2. Accuracy, edge retention, message-passing MACs, and normalized Dirichlet energy at the primary 70% budget. Values are mean ± sample SD over 15 seeds. Full models are contextual references; DropEdge uses sparse training and full-graph inference. MAC values are millions.**

| Dataset | Method | Accuracy (%) | Edge train/infer (%) | MP MACs train/infer (M) | Dirichlet energy |
|---|---|---:|---:|---:|---:|
| Cora | Full GCN | 81.140 ± 0.311 | 100/100 | 0.942/0.942 | 0.099 ± 0.002 |
| Cora | Full GAT | 78.267 ± 1.296 | 100/100 | 0.942/0.942 | 0.124 ± 0.023 |
| Cora | Full GraphSAGE | 80.100 ± 0.497 | 100/100 | 15.802/15.802 | 0.120 ± 0.004 |
| Cora | Random pruning | 78.093 ± 0.679 | 70/70 | 0.717/0.717 | 0.122 ± 0.003 |
| Cora | DropEdge | 81.313 ± 0.391 | 70/100 | 0.717/0.942 | 0.099 ± 0.002 |
| Cora | UGS | 76.240 ± 0.817 | 70/70 | 0.717/0.717 | 0.129 ± 0.005 |
| Cora | Repaired joint | 76.533 ± 1.243 | 70/70 | **0.592/0.592** | 0.090 ± 0.012 |
| CiteSeer | Full GCN | 71.720 ± 0.288 | 100/100 | 0.870/0.870 | 0.060 ± 0.002 |
| CiteSeer | Full GAT | 69.607 ± 1.671 | 100/100 | 0.870/0.870 | 0.054 ± 0.009 |
| CiteSeer | Full GraphSAGE | 71.147 ± 0.698 | 100/100 | 34.295/34.295 | 0.071 ± 0.002 |
| CiteSeer | Random pruning | 69.527 ± 0.570 | 70/70 | 0.679/0.679 | 0.078 ± 0.003 |
| CiteSeer | DropEdge | 71.487 ± 0.422 | 70/100 | 0.679/0.870 | 0.059 ± 0.003 |
| CiteSeer | UGS | 64.613 ± 2.179 | 70/70 | 0.679/0.679 | 0.095 ± 0.017 |
| CiteSeer | Repaired joint | 66.073 ± 1.928 | 70/70 | **0.633/0.633** | 0.043 ± 0.013 |
| PubMed | Full GCN | 79.360 ± 0.346 | 100/100 | 7.260/7.260 | 0.110 ± 0.004 |
| PubMed | Full GAT | 78.020 ± 0.717 | 100/100 | 7.260/7.260 | 0.041 ± 0.010 |
| PubMed | Full GraphSAGE | 76.760 ± 0.466 | 100/100 | 49.997/49.997 | 0.056 ± 0.003 |
| PubMed | Random pruning | 77.927 ± 0.531 | 70/70 | 5.479/5.479 | 0.099 ± 0.005 |
| PubMed | DropEdge | 79.173 ± 0.410 | 70/100 | 5.479/7.260 | 0.110 ± 0.004 |
| PubMed | UGS | 76.840 ± 1.570 | 70/70 | 5.479/5.479 | 0.113 ± 0.007 |
| PubMed | Repaired joint | 76.247 ± 1.306 | 70/70 | **4.094/4.094** | 0.082 ± 0.027 |
| Flickr | Full GCN | 45.551 ± 0.976 | 100/100 | 70.219/70.219 | 0.189 ± 0.017 |
| Flickr | Full GAT | 45.773 ± 0.331 | 100/100 | 70.219/70.219 | 0.075 ± 0.018 |
| Flickr | Full GraphSAGE | 47.716 ± 0.292 | 100/100 | 507.462/507.462 | 0.026 ± 0.004 |
| Flickr | Random pruning | 44.751 ± 0.665 | 70/70 | 51.055/51.055 | 0.140 ± 0.015 |
| Flickr | DropEdge | 44.671 ± 0.631 | 70/100 | 51.055/70.219 | 0.145 ± 0.015 |
| Flickr | UGS | 42.343 ± 0.000 | 70/70 | 51.055/51.055 | 0.019 ± 0.015 |
| Flickr | Repaired joint | **49.584 ± 0.570** | 70/70 | **41.624/41.624** | **0.257 ± 0.106** |

At 70% retention the repaired method significantly beat all six requested Flickr baselines. Its mean gain over the strongest baseline, full GraphSAGE, was 1.868 percentage points; the paired median gain was 1.941 points. It also used 40.7% fewer message-passing MACs than full GCN/GAT and 91.8% fewer than full GraphSAGE. On the three citation graphs, however, the MAC reduction came with lower accuracy than several conventional baselines.

### 5.2 Secondary 90% comparison

**Table 3. Sparse-method outcomes at 90% retention; mean ± sample SD over 15 seeds.**

| Dataset | Method | Accuracy (%) | Edge train/infer (%) | MP MACs train/infer (M) | Dirichlet energy |
|---|---|---:|---:|---:|---:|
| Cora | Random pruning | 80.307 ± 0.697 | 90/90 | 0.867/0.867 | 0.105 ± 0.003 |
| Cora | DropEdge | 81.307 ± 0.522 | 90/100 | 0.867/0.942 | 0.098 ± 0.002 |
| Cora | UGS | 79.773 ± 0.358 | 90/90 | 0.867/0.867 | 0.108 ± 0.002 |
| Cora | Repaired joint | 77.867 ± 4.190 | 90/90 | **0.757/0.757** | 0.065 ± 0.020 |
| CiteSeer | Random pruning | 70.840 ± 0.741 | 90/90 | 0.806/0.806 | 0.066 ± 0.002 |
| CiteSeer | DropEdge | 71.833 ± 0.410 | 90/100 | 0.806/0.870 | 0.060 ± 0.003 |
| CiteSeer | UGS | 68.853 ± 0.858 | 90/90 | 0.806/0.806 | 0.072 ± 0.008 |
| CiteSeer | Repaired joint | 65.307 ± 4.212 | 90/90 | **0.713/0.713** | 0.031 ± 0.013 |
| PubMed | Random pruning | 78.747 ± 0.449 | 90/90 | 6.667/6.667 | 0.106 ± 0.004 |
| PubMed | DropEdge | 79.367 ± 0.294 | 90/100 | 6.667/7.260 | 0.110 ± 0.005 |
| PubMed | UGS | 79.187 ± 0.971 | 90/90 | 6.667/6.667 | 0.107 ± 0.006 |
| PubMed | Repaired joint | 73.680 ± 6.217 | 90/90 | **4.596/4.596** | 0.057 ± 0.023 |
| Flickr | Random pruning | 45.368 ± 0.763 | 90/90 | 63.831/63.831 | 0.173 ± 0.012 |
| Flickr | DropEdge | 45.271 ± 0.979 | 90/100 | 63.831/70.219 | 0.171 ± 0.020 |
| Flickr | UGS | 43.934 ± 0.960 | 90/90 | 63.831/63.831 | 0.076 ± 0.018 |
| Flickr | Repaired joint | **50.095 ± 0.532** | 90/90 | **53.286/53.286** | **0.226 ± 0.121** |

The Flickr result strengthens at 90%: the repaired method’s mean accuracy exceeds full GraphSAGE by 2.379 points while using 89.5% fewer message-passing MACs. Its inference MAC count is also 24.1% below full GCN/GAT. The citation-graph result remains negative and more variable.

### 5.3 Paired significance and Win/Tie/Loss

**Table 4. Flickr paired Wilcoxon results. Δ is repaired joint minus comparator accuracy in percentage points. All outcomes remain significant after six-test Holm correction within each budget.**

| Budget | Comparator | Raw p | Holm p | Median Δ | Rank-biserial | Outcome |
|---:|---|---:|---:|---:|---:|:---:|
| 70% | Full GCN | 0.000653 | 0.000653 | +3.966 | 1.000 | + |
| 70% | Full GAT | 0.000061 | 0.000366 | +3.715 | 1.000 | + |
| 70% | Full GraphSAGE | 0.000061 | 0.000366 | +1.941 | 1.000 | + |
| 70% | Random pruning | 0.000061 | 0.000366 | +4.997 | 1.000 | + |
| 70% | DropEdge | 0.000061 | 0.000366 | +5.154 | 1.000 | + |
| 70% | UGS | 0.000061 | 0.000366 | +7.466 | 1.000 | + |
| 90% | Full GCN | 0.000061 | 0.000366 | +4.293 | 1.000 | + |
| 90% | Full GAT | 0.000061 | 0.000366 | +4.226 | 1.000 | + |
| 90% | Full GraphSAGE | 0.000061 | 0.000366 | +2.420 | 1.000 | + |
| 90% | Random pruning | 0.000061 | 0.000366 | +4.845 | 1.000 | + |
| 90% | DropEdge | 0.000061 | 0.000366 | +4.656 | 1.000 | + |
| 90% | UGS | 0.000061 | 0.000366 | +6.144 | 1.000 | + |

**Table 5. Win/Tie/Loss by dataset and budget across the six requested baselines.**

| Dataset | Budget | Win | Tie | Loss |
|---|---:|---:|---:|---:|
| Cora | 70% | 0 | 1 | 5 |
| Cora | 90% | 0 | 2 | 4 |
| CiteSeer | 70% | 0 | 1 | 5 |
| CiteSeer | 90% | 0 | 0 | 6 |
| PubMed | 70% | 0 | 2 | 4 |
| PubMed | 90% | 0 | 1 | 5 |
| Flickr | 70% | 6 | 0 | 0 |
| Flickr | 90% | 6 | 0 | 0 |

Across all 48 dataset–budget–comparator contrasts, the repaired method records 12 wins, 7 ties, and 29 losses. Thus Table 4 proves statistically significant superiority on Flickr, not across every benchmark. The complete comparator-specific Win/Tie/Loss table and all 48 corrected tests are included in `STATISTICAL_APPENDIX.md`.

### 5.4 Component ablation

**Table 6. Four-condition ablation at 70% target; accuracy is mean ± sample SD over 15 paired seeds. Architecture-only necessarily uses the full graph.**

| Condition | Cora | CiteSeer | PubMed | Flickr |
|---|---:|---:|---:|---:|
| Architecture search only | **79.287 ± 1.774** | 65.980 ± 1.972 | 72.300 ± 7.036 | **50.510 ± 0.524** |
| Graph sparsification only | 78.720 ± 0.492 | **70.200 ± 0.599** | **78.473 ± 0.379** | 44.469 ± 0.257 |
| Joint search without repair | 75.313 ± 2.214 | 63.620 ± 2.962 | 74.933 ± 2.255 | 49.413 ± 0.784 |
| Full repaired joint search | 76.533 ± 1.243 | 66.073 ± 1.928 | 76.247 ± 1.306 | 49.584 ± 0.570 |

**Table 7. Holm-adjusted paired Wilcoxon tests for full repaired joint search versus each ablation. Δ is the paired median accuracy difference in percentage points.**

| Dataset | Comparator | Holm p | Median Δ | Outcome |
|---|---|---:|---:|:---:|
| Cora | Architecture only | 0.002927 | −3.000 | − |
| Cora | Sparsification only | 0.000183 | −2.100 | − |
| Cora | Joint without repair | 0.046649 | +0.500 | + |
| CiteSeer | Architecture only | 0.842367 | +0.200 | = |
| CiteSeer | Sparsification only | 0.002410 | −4.100 | − |
| CiteSeer | Joint without repair | 0.070679 | +3.100 | = |
| PubMed | Architecture only | 0.071127 | +0.900 | = |
| PubMed | Sparsification only | 0.001960 | −1.900 | − |
| PubMed | Joint without repair | 0.088338 | +2.100 | = |
| Flickr | Architecture only | 0.004028 | −0.766 | − |
| Flickr | Sparsification only | 0.000183 | +5.365 | + |
| Flickr | Joint without repair | 0.460211 | −0.031 | = |

Repair guarantees component preservation, but its predictive advantage over unrepaired joint search is significant only on Cora. Positive median differences on CiteSeer and PubMed do not survive Holm correction, and Flickr is a tie. Flickr’s main gain comes from joint graph–architecture adaptation relative to the fixed-GCN sparsification-only condition; architecture-only search remains 0.926 mean percentage points more accurate but uses the complete graph and 57.55M message-passing MACs.

### 5.5 Over-smoothing and efficiency

The Flickr repaired models have the highest descriptive Dirichlet energy among the requested baselines at both budgets: 0.257 ± 0.106 at 70% and 0.226 ± 0.121 at 90%, compared with 0.189 ± 0.017 for full GCN, 0.075 ± 0.018 for full GAT, and 0.026 ± 0.004 for full GraphSAGE. The result is consistent with greater local representation diversity, but DE was not itself subjected to the accuracy-family Wilcoxon tests and should not be interpreted causally.

The citation graphs show that lower propagation cost and higher DE do not guarantee higher accuracy. UGS, for example, has relatively high Cora/CiteSeer DE at 70% but weak accuracy, while the repaired models reduce MACs most consistently and still lose predictive performance. DropEdge often preserves citation-graph accuracy, but its reported test-time graph and MAC count are full by definition. Static deployment comparisons must therefore use its inference column rather than its training-only retention.

### 5.6 Published GASSIP and EGNAS context

**Table 8. Published citation-graph accuracy context. These protocols are unmatched and are not part of local significance tests.**

| Method | Cora | CiteSeer | PubMed | Status here |
|---|---:|---:|---:|---|
| GASSIP [6] | 83.20 ± 0.42 | 71.41 ± 0.57 | 79.50 ± 0.30 | Published values; not reproduced |
| EGNAS-10 [7] | 83.80 | 73.90 | 79.50 | Published values; not reproduced |
| Repaired joint, 70% | 76.53 ± 1.24 | 66.07 ± 1.93 | 76.25 ± 1.31 | Local 15-seed result |

The table is not a leaderboard. GASSIP uses a differentiable weight-sharing supernet, while EGNAS searches architecture and hyperparameters rather than the input graph. A controlled claim against either method would require matched data, search space, budget, selection, test boundary, and software.

### 5.7 Answers to the research questions

- **RQ1:** Yes on Flickr at both budgets; no on Cora, CiteSeer, and PubMed. The Flickr result is significant against every requested comparator after Holm correction.
- **RQ2:** The proposed method consistently uses fewer message-passing MACs than the fixed-GCN sparse ceiling. On Flickr this coincides with higher accuracy and higher descriptive DE; on the citation graphs it does not.
- **RQ3:** Joint optimization strongly beats fixed-GCN sparsification on Flickr, but architecture-only search remains more accurate on the full graph. Connectivity repair provides a validity guarantee and one significant Cora gain, not a universal accuracy gain.
- **RQ4:** The advantage is scale-dependent in the observed benchmarks. Flickr supplies the positive medium-scale evidence, while the three citation graphs define the negative transfer boundary.

## 6. Discussion

The most important finding is the interaction between graph scale and joint adaptation. On Flickr, the architecture search can exploit a much larger edge-selection space while the MAC ceiling prevents it from buying accuracy with unconstrained propagation. The resulting sparse models beat all requested baselines and full GraphSAGE, with large MAC reductions and consistent seed-level signs. This is the strongest evidence in the study.

The result is not a general evolutionary advantage. On smaller citation graphs, simple full GCN or DropEdge is usually more accurate, and the evolutionary models show substantial variability at 90%. Forty candidate evaluations may be adequate to find useful Flickr pairings but too small to reliably explore every graph–architecture interaction. The data also suggest that a large direct mask can express useful solutions, but its O(m) genome will eventually become a scalability limit.

Connectivity repair should be interpreted primarily as constraint enforcement. It ensures that sparsification cannot fragment an originally connected component. This property is valuable even when accuracy is tied, but the ablation shows that repair alone does not cause the Flickr gain. The significant Cora contrast and positive but nonsignificant CiteSeer/PubMed medians justify further study with larger search budgets, not a universal benefit claim.

Finally, MACs and Dirichlet energy are deliberately narrow constructs. Fewer propagation MACs do not guarantee lower wall time on every kernel or hardware platform, and higher DE does not automatically mean better calibrated or more robust predictions. Their value is that they make the resource and representation claims measurable instead of rhetorical.

## 7. Threats to Validity

**Internal validity.** Candidate count and information access are matched, but architecture-dependent early stopping yields unequal epochs and wall time. The proposed method searches 40 candidates, which may favor some spaces over others. UGS and DropEdge are modern local implementations of their defining mechanics, not exact reproductions of legacy environments.

**Statistical conclusion validity.** Fifteen paired seeds provide materially stronger evidence than the earlier three-seed experiments, and Holm correction controls the six accuracy comparisons within each dataset and budget. It does not jointly correct every secondary metric, ablation, and budget in the paper. Nonsignificant outcomes are therefore reported as ties rather than equivalence.

**Construct validity.** Message-passing MACs omit dense transformations, memory movement, and hardware-specific kernels. Dirichlet energy measures local representation diversity on the original graph, not every form of over-smoothing. The study does not establish energy use, carbon reduction, robustness, or causal mechanisms.

**External validity.** Flickr is substantially larger than the three citation graphs and supports a medium-scale claim, but it is not web-scale. All tasks are transductive node classification, and all training is full batch. Results may differ for heterophilous, directed, temporal, edge-attributed, inductive, or graph-level tasks.

**Hardware validity.** Flickr ran on Apple Silicon while the citation graphs ran on x86-64 Linux. Accuracy comparisons are within dataset and paired environment, but cross-dataset wall-time comparisons would be confounded and are not made.

**Comparative validity.** The local GASSIP and EGNAS reproduction audit found incompatible or unmatched protocols. Their published values are contextual only. The statistically supported “all-baseline” result refers to the six locally executed requested baselines.

## 8. Conclusion

This resubmission evaluates connectivity-repaired evolutionary joint graph–architecture search against full GCN, GAT, and GraphSAGE, random pruning, DropEdge, and UGS on four datasets with 15 paired seeds. The proposed method provides a clear positive result on Flickr: at both 70% and 90% retention it significantly exceeds every requested baseline after Holm correction, while using fewer message-passing MACs and retaining higher descriptive Dirichlet energy. The same method does not outperform strong baselines on Cora, CiteSeer, or PubMed.

The correct conclusion is therefore neither “evolution always wins” nor “joint search has no advantage.” Instead, discrete joint adaptation shows a statistically robust advantage in the observed medium-scale setting, while conventional methods remain stronger on the citation graphs. Future work should replace the direct mask with a compact generator, increase and explicitly match compute budgets, test hardware latency and energy, execute a controlled differentiable comparator, and extend the protocol to larger and more diverse graphs.

## Artifact Availability

The repository contains source code, frozen YAML configurations, dataset checksum contracts, the editable SVG chromosome/repair diagram, tests, decision and experiment logs, and the analysis generator. The completed raw result tree contains 840 locked seed-level outcomes and is distributed separately because generated datasets and results are excluded from version control. `STATISTICAL_APPENDIX.md` is generated from those raw records. No public DOI is claimed until an immutable archive is actually created.

## Author Contributions

All authors contributed as Group 16. Author order, institutional affiliation, corresponding-author information, and a venue-specific CRediT statement must be confirmed before upload.

## References

[1] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” *International Conference on Learning Representations*, 2017. <https://arxiv.org/abs/1609.02907>

[2] William L. Hamilton, Rex Ying, and Jure Leskovec. “Inductive Representation Learning on Large Graphs.” *Advances in Neural Information Processing Systems*, 2017. <https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html>

[3] Petar Veličković et al. “Graph Attention Networks.” *International Conference on Learning Representations*, 2018. <https://arxiv.org/abs/1710.10903>

[4] Kalyanmoy Deb et al. “A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II.” *IEEE Transactions on Evolutionary Computation*, 6(2), 2002. <https://doi.org/10.1109/4235.996017>

[5] Zhilin Yang, William W. Cohen, and Ruslan Salakhutdinov. “Revisiting Semi-Supervised Learning with Graph Embeddings.” *International Conference on Machine Learning*, 2016. <https://proceedings.mlr.press/v48/yanga16.html>

[6] Beini Xie et al. “Towards Lightweight Graph Neural Network Search with Curriculum Graph Sparsification.” *ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 2024. <https://doi.org/10.1145/3637528.3671706>

[7] Younkyung Jwa, Chang Wook Ahn, and Man-Je Kim. “EGNAS: Efficient Graph Neural Architecture Search Through Evolutionary Algorithm.” *Mathematics*, 12(23):3828, 2024. <https://doi.org/10.3390/math12233828>

[8] A. A. Silva, R. M. A. Silva, and P. Oliva. “An Approach Using BRKGA for Optimizing Graph Neural Network Architectures.” *Evolutionary Intelligence*, 19, article 100, 2026. <https://doi.org/10.1007/s12065-026-01208-0>

[9] Beini Xie, Heng Chang, Ziwei Zhang, et al. “Adversarially Robust Neural Architecture Search for Graph Neural Networks.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2023. <https://doi.org/10.1109/CVPR52729.2023.00787>

[10] Lanning Wei, Zhiqiang He, Huan Zhao, and Quanming Yao. “Search to Capture Long-Range Dependency with Stacking GNNs for Graph Classification.” *The Web Conference*, 2023. <https://doi.org/10.1145/3543507.3583486>

[11] Zhen Song et al. “FastGNAS: Accelerating and Scaling Graph Neural Architecture Search on Multi-GPUs via Ring-Based Model Migration.” *Proceedings of the ACM on Management of Data*, 4(3), article 182, 2026. <https://doi.org/10.1145/3802059>

[12] Matthias Fey and Jan E. Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019. <https://arxiv.org/abs/1903.02428>

[13] Yu Rong, Wenbing Huang, Tingyang Xu, and Junzhou Huang. “DropEdge: Towards Deep Graph Convolutional Networks on Node Classification.” *International Conference on Learning Representations*, 2020. <https://openreview.net/forum?id=Hkx1qkrKPr>

[14] Tianlong Chen, Yongduo Sui, Xuxi Chen, Aston Zhang, and Zhangyang Wang. “A Unified Lottery Ticket Hypothesis for Graph Neural Networks.” *Proceedings of the 38th International Conference on Machine Learning*, PMLR 139:1695–1706, 2021. <https://proceedings.mlr.press/v139/chen21p.html>

[15] Hanqing Zeng, Hongkuan Zhou, Ajitesh Srivastava, Rajgopal Kannan, and Viktor Prasanna. “GraphSAINT: Graph Sampling Based Inductive Learning Method.” *International Conference on Learning Representations*, 2020. <https://openreview.net/forum?id=BJe8pkHFwS>

## Appendix A. Reproduction Commands

Install and verify:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
env -u PYTHONPATH .venv/bin/python -m pytest
```

Run one complete dataset grid:

```bash
env -u PYTHONPATH .venv/bin/run-resubmission-grid \
  --dataset Cora \
  --part all
```

Replace `Cora` with `CiteSeer`, `PubMed`, or `Flickr`. Generate all tables and tests only after all grids validate:

```bash
env -u PYTHONPATH .venv/bin/analyze-resubmission
```

## Appendix B. Claim Boundary

The evidence supports:

> Across 15 paired seeds, connectivity-repaired joint evolutionary search significantly outperformed full GCN, GAT, and GraphSAGE, random pruning, canonical DropEdge, and UGS on Flickr at both 70% and 90% edge retention after Holm correction, while using fewer message-passing MACs.

It does not support:

- universal state-of-the-art superiority across all four datasets;
- superiority over architecture-only full-graph search;
- a universal accuracy advantage from connectivity repair;
- exact reproduction of the original DropEdge or UGS software environments;
- a matched local victory over GASSIP or EGNAS;
- a claim that MAC reduction proves wall-time, memory, energy, or carbon reduction; or
- web-scale, inductive, robustness, or distribution-shift generalization.
