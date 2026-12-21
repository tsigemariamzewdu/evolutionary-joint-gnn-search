# Phase 2 Revision Results

## Scope and completion

This document records the final outcome of D-022, the separately labelled
cosine/Pareto/ACO revision requested in the instructor's mathematical-rigor
guide. It does not relabel the earlier D-020 method.

The strict analyzer completed on 20 December 2026 at:

```text
results/phase2_revision_analysis/20261220T115912Z
```

Completeness was 22/22 revised cells and 330/330 revised locked outcomes. These
were compared with 36/36 unchanged strong-baseline cells and 540/540 baseline
outcomes, producing 870 locked outcomes. Every statistical cell has 15 paired
seeds (3101--3115). Smoke runs are excluded by protocol marker.

## Instructor-comment coverage

The completed method:

1. constructs a deterministic cosine-similarity maximum spanning forest over
   observed edges and protects it during edge evolution;
2. proves preservation of every original nontrivial connected component and
   prevention of new isolated vertices;
3. minimizes validation error jointly with the exact guide objective
   `L * (|V| * d_h^2 + |E'| * d_h)` through NSGA-II;
4. reports full GCN, GAT, and GraphSAGE, random pruning, DropEdge, and UGS on
   Cora, CiteSeer, PubMed, and Flickr;
5. reports accuracy, edge retention, guide MACs, architecture-specific message
   MACs, normalized Dirichlet energy, and isolated-node counts;
6. includes the four requested component conditions and Wilcoxon/Holm tests;
7. tests the optional ACO hybrid against a matched GA at Flickr's feasible 80%
   sparsity boundary; and
8. provides vector diagrams and formal time/memory complexity in the paper.

## Strong-baseline result

Across eight dataset/retention families and six comparators per family, the
Holm-corrected Win/Tie/Loss count is **2/19/27**. Both significant wins occur at
70% retention against UGS:

| Dataset | Median accuracy difference | Raw p | Holm p | Rank-biserial |
|---|---:|---:|---:|---:|
| CiteSeer | +2.900 pp | 0.000305176 | 0.00152588 | 0.950 |
| Flickr | +1.967 pp | 0.000722919 | 0.00433751 | 1.000 |

There is no significant win over full GCN, GAT, GraphSAGE, random pruning, or
DropEdge. The result supports dataset-specific gains over UGS, not general SOTA
superiority.

## Connectivity and component result

At 70% retention, the unrepaired condition created an average of 217.13,
488.27, 3,099.40, and 103.80 additional isolated vertices on Cora, CiteSeer,
PubMed, and Flickr. The repaired condition created zero additional isolates on
all four. CiteSeer's 48 input isolates remain because the method may retain only
observed edges.

Repair does not significantly improve accuracy over unrepaired joint search:
the four outcomes are 0 wins, 4 ties, and 0 losses. Full repaired joint search
also has no significant accuracy win over architecture-only or graph-only
search in the component family. Its consistent contribution is structural
validity.

## ACO result and high-sparsity feasibility

At 20% Flickr retention (80% sparsity), standard repaired GA achieved
`44.851 +/- 1.466%` accuracy and GA+ACO achieved `45.324 +/- 1.512%`.
The paired median difference is `+1.331` percentage points, but the Wilcoxon
result is nonsignificant (`p=0.276855`, rank-biserial `0.333`). This is a tie,
not evidence of an ACO advantage.

GA+ACO reduced audit message-passing MACs from 204.999M for full-graph
architecture-only search to 53.466M (73.9%) while lowering mean accuracy by
1.699 percentage points. The protected-forest maximum feasible sparsities are
50.17% for Cora, 36.53% for CiteSeer, 55.52% for PubMed, and 80.16% for Flickr.
Thus 90% sparsity is infeasible on all four without weakening the guarantee or
inventing edges.

## Provenance and integrity

- Analysis JSON SHA-256:
  `5dcd0a12b2e97711f93b742d124fa79dab852bbd8feb282147bc8ebfee3c73ae`
- Generated tables SHA-256:
  `d3787de21a5006b2f91a0f21ea6d0616b4e5ad765471446ffe1c3f53c188a648`
- Flickr transfer ZIP SHA-256:
  `78f092ad1d6f45d8e6ec0fc2815b896deaa35aee076672da59327ed390094a8c`
- Flickr friend-run commit:
  `b1e39023b192d020d40f10d10d69f8f1afc10e4a`

The transfer ZIP passed archive integrity checks; its inner result archive
matched the sender-provided SHA-256. All 105 full Flickr revision runs share the
same dataset hashes, official split, macOS ARM environment, Torch 2.15.0, and
PyG 2.8.1 as the Flickr baselines. One no-test smoke artifact in the transfer
was excluded from import and analysis.

## Claim boundary

Allowed: the revised method significantly beats UGS on CiteSeer and Flickr at
70% retention; it introduces no additional isolated nodes; and it exhibits a
measured resource--accuracy trade-off at 80% Flickr sparsity.

Not allowed: universal SOTA superiority, a significant ACO advantage, an
accuracy benefit caused by connectivity repair, matched superiority over
GASSIP/EGNAS, or claims that MAC reductions prove wall-time, energy, carbon,
robustness, or web-scale generalization.
