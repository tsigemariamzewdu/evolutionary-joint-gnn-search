# Frozen Resubmission Protocol

## Purpose and evidence rule

This protocol responds to the resubmission review requesting stronger graph-
sparsification baselines, four datasets, direct efficiency and over-smoothing
measurements, at least 15 seeds, paired significance tests, a component
ablation, a chromosome/repair diagram, and formal complexity analysis. It is
frozen before the new test results are inspected. All completed conditions will
be reported regardless of direction. Statistical significance is an empirical
outcome, not a result the implementation is allowed to manufacture.

## Datasets and information boundary

The study uses the official public splits of Cora, CiteSeer, and PubMed from
PyTorch Geometric's Planetoid loader, plus the official Flickr split distributed
with PyTorch Geometric. Cora is the development dataset. CiteSeer, PubMed, and
Flickr are unchanged transfer datasets. Training labels update weights,
validation labels select checkpoints and search candidates, and test labels are
used once after each seed's method output has been frozen. Node features and the
observed input topology are available transductively; validation/test labels are
never inputs to an edge score, mask, repair, or search objective.

Flickr is selected instead of ogbn-arxiv because the available environment is
CPU-only and Flickr is one of the medium-scale alternatives explicitly allowed
by the review. It has 89,250 nodes, 899,756 stored edge entries, 500 features,
and seven classes. All four datasets use full-batch training and exact full-
graph validation/test inference. The available host has sufficient memory for
Flickr, while the installed PyG environment lacks an approved compiled neighbor-
sampling backend; full-batch execution also avoids a dataset-specific sampling
confound.

## Methods and matched conditions

The full-graph references are two-layer GCN, GAT, and GraphSAGE models. They are
required contextual accuracy references, but are not described as sparse or as
meeting a 70%/90% deployment budget. Sparse
comparisons use the same training/checkpoint policy and comprise:

1. random undirected-edge pruning;
2. canonical DropEdge, which resamples an exact undirected-edge fraction once
   per training epoch and uses the full graph for validation and testing;
3. UGS, with jointly learned differentiable graph and GNN-weight masks,
   magnitude pruning, weight rewinding, and sparse retraining;
4. the proposed connectivity-repaired joint evolutionary graph/architecture
   search.

The primary retained-edge budget is 70% and the secondary budget is 90%, each
counted over unique non-self-loop undirected input edges. Both directions of a
kept pair are stored. These budgets, not realized test performance, determine
the masks. The 70% lower bound is deliberate: preserving a spanning forest of
every original connected component requires 63.47% of CiteSeer's input edges,
so a 50% repaired condition would be infeasible.

Random pruning, UGS, and joint search produce static sparse deployment graphs.
Canonical DropEdge is different: its training graph has the matched expected
retention, while its validation/test graph is full by definition. Results will
therefore report DropEdge's training and inference retention/MACs separately;
it will not be mislabeled as a static 70% or 90% deployment graph. A frozen-mask
DropEdge sensitivity analysis may be reported separately, but cannot replace
the canonical baseline.

UGS is a declared modern reimplementation of the published iterative procedure,
not a claim that the legacy authors' environment was reproduced. Each round
co-optimizes graph and weight masks for at most 200 epochs with patience 50,
prunes 5% of currently retained graph edges and 20% of currently retained GNN
weights by learned-mask magnitude, rewinds the base weights, and repeats until
the exact graph budget is reached. The final binary masks are frozen before the
shared validation-selected retraining schedule.

The shared fixed-backbone comparisons use a two-layer, 64-hidden-channel GCN.
The full-graph GAT and GraphSAGE references use the same depth and hidden width.
The proposed method searches the already frozen GCN/GAT/GraphSAGE grammar. MAC
matching is performed on message-passing MACs, not parameter count: one MAC is
counted per propagated message channel, model-added self-loops are included,
and dense feature transformations are reported separately. If an exact target
is not representable because edge counts are integral, the closest condition
not exceeding the target is used and the realized value is reported.

For each sparse joint-search condition, the fixed two-layer 64-channel GCN at
that exact edge budget defines a hard message-passing-MAC ceiling. Searchable
architectures are filtered before search and repaired after variation so no
trained candidate exceeds this ceiling. Architecture-only search uses the same
rule relative to the full-graph fixed GCN. The eligible architecture count and
the ceiling are recorded per dataset and condition. Thus the sparse comparisons
match both the requested edge ratio and an upper message-passing-MAC budget;
full-graph references remain visibly outside the sparse edge budget.

## Seeds and statistical analysis

The paired method seeds are the integers 3101 through 3115. One seed controls
initialization, stochastic training, stochastic pruning, and search randomness
for that method run. The statistical unit is the independent run seed; candidate
evaluations inside one evolutionary run are not treated as independent samples.

For every dataset/method/budget cell, report the mean, sample standard deviation,
and all 15 seed-level observations. Accuracy is the primary predictive outcome.
For the proposed method against each comparator, use a two-sided paired Wilcoxon
signed-rank test on seed-matched test accuracies. Zero differences use the Pratt
convention. Holm correction controls the family of comparator tests within each
dataset and budget at alpha 0.05. Also report the paired median difference and
rank-biserial effect size. A Win/Tie/Loss entry is `+` only when the corrected
test favors the proposed method, `-` only when it favors the comparator, and `=`
otherwise. A nonsignificant result is a tie, not proof of equality.

## Required outcomes

Each completed run records:

- node-classification test accuracy and macro-F1;
- unique-undirected edge-retention ratio;
- training and inference message-passing MACs;
- trainable and nonzero parameter counts;
- normalized Dirichlet energy of the final hidden representations;
- wall time, peak resident memory where available, seed, configuration, and
  exact graph/model encodings.

Normalized Dirichlet energy is evaluated on the original input-edge reference
set for every method so deleting edges cannot mechanically improve the metric.
For row-normalized hidden vectors `z_i`, it is

`DE = mean_{(u,v) in E_original} ||z_u - z_v||_2^2`.

Higher values mean more local representation diversity and hence less observed
over-smoothing under this measure. Zero-norm rows remain zero. The final hidden
layer immediately before the classifier is used.

## Component ablation

At the primary 70% budget, the same 15 paired seeds compare:

1. architecture search only on the full graph;
2. graph sparsification only with the fixed GCN;
3. joint graph/architecture search without connectivity repair;
4. full joint search with spanning-forest connectivity repair.

Search candidate counts, candidate-training epochs, selection objectives, and
final-training policy are identical. Row 1 is necessarily 100% retention and is
matched by search evaluation budget rather than sparsity. The primary ablation
contrast is row 4 versus each other row, analyzed with the paired Wilcoxon/Holm
procedure above. Structural side effects (components and isolated nodes) are
reported rather than hidden.

Every ablation search evaluates exactly 40 unique candidates using population
10, two elites, tournament size three, crossover probability 0.8, architecture
mutation probability 0.2, and graph-bit mutation probability 0.01. Candidate
weights train for at most 60 epochs with patience 15; the frozen winner retrains
for at most 200 epochs with patience 50 using the paired method seed. Validation
loss alone ranks candidates. The locked test split is evaluated exactly once
after the final checkpoint is frozen.

## Connectivity repair and complexity boundary

The repair operator first computes a deterministic maximum-priority spanning
forest over every connected component of the original graph using Kruskal's
algorithm. Those backbone edges are mandatory. It then keeps the candidate's
remaining selected edges and fills or removes non-backbone edges in deterministic
priority order until the target edge count is reached. Repair never invents an
edge and never joins components that were disconnected in the input.

For `n` nodes, `m` unique input edges, chromosome population `P`, generations
`G`, and one candidate training cost `T_train`, forest construction costs
`O(m log m + m alpha(n))`, one repair costs `O(m log m + m alpha(n))` without
cached rankings and `O(m)` after the forest and both priority orders are cached.
The outer search costs
`O(m log m + m alpha(n) + P G (T_train + m))`. Storage is
`O(Pm + n + m)` for direct masks,
population state, and repair data. The manuscript diagram must show the graph
mask and architecture genes separately, the mandatory forest, and repaired
offspring; it must not depict neural weights as graph edges.

## Staged execution and stopping rules

Implementation and smoke tests precede all full runs. The 15-seed Cora cells run
first, then CiteSeer and PubMed, and Flickr last. Failed seeds are retried only
for documented infrastructure failures with the same configuration and seed.
No method-specific hyperparameter may be changed after its dataset's test file
is opened. If the CPU-only compute envelope prevents a predeclared cell from
finishing, the partial cell is labeled incomplete and excluded from significance
claims; its completed seeds are still disclosed.
