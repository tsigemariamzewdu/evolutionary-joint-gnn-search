# Comparative Baseline Provenance

This record distinguishes a paper-faithful local reimplementation from an
execution of the authors' original environment. It was written before the
locked comparative runs.

## DropEdge

- Paper: Yu Rong, Wenbing Huang, Tingyang Xu, and Junzhou Huang, *DropEdge:
  Towards Deep Graph Convolutional Networks on Node Classification*, ICLR 2020.
- Authoritative source: <https://openreview.net/forum?id=Hkx1qkrKPr>.
- Official repository: <https://github.com/DropEdge/DropEdge>; HEAD inspected on
  2026-12-09: `390cd71223c73ddb9bba47bd990435dde2de450d`.
- Implemented semantic: sample an exact symmetric subset of unique undirected
  input edges independently at every training epoch; use the complete observed
  graph for validation and test inference. Training and inference retention and
  MACs are therefore reported separately.
- Classification: paper-faithful local implementation. It is not described as
  a static deployment sparsifier and is not called an execution of author code.

## UGS

- Paper: Tianlong Chen et al., *A Unified Lottery Ticket Hypothesis for Graph
  Neural Networks*, ICML 2021, PMLR 139:1695–1706.
- Authoritative paper: <https://proceedings.mlr.press/v139/chen21p.html>.
- Official repository: <https://github.com/VITA-Group/Unified-LTH-GNN>.
- Repository HEAD inspected on 2026-12-09:
  `4f1b08ba6c5c5c9ffbb977cc085d72a6fe1eb7ac`.
- Audited file SHA-256 values: node-classification README
  `1dadf86b7e38202516d246de453bd77f676016b8c6c80e4fc5f662bb58535202`,
  iterative driver
  `c099a8794d90679bfaa027f5aa9b75141e28d228d72f0bde28d976fcde6ec87b`,
  and pruning implementation
  `4489e4c6f6fef19b9b83d8acac3c76c1ff68640006b97c77b698893963b37a8e`.
- Implemented semantic: differentiable tied masks over undirected graph edges
  and elementwise GCN weights; joint classification-plus-L1 mask learning;
  iterative 5% graph-mask and 20% weight-mask magnitude pruning; base-weight
  rewinding; frozen binary-mask retraining; and physically sparse deployment.
- Regularization coefficients follow the official README families: 0.01/0.01
  for Cora and CiteSeer and 1e-6/1e-3 for PubMed and the larger Flickr graph.
- Classification: declared modern PyTorch/PyG reimplementation. The original
  legacy software environment and every historical training detail are not
  claimed to be reproduced. The official 200-epoch mask-learning maximum is
  retained; shared patience-50 validation-loss checkpointing, a matched
  64-channel backbone rather than the repository's 512-channel example, tied
  undirected masks, and exact 70%/90% graph targets are deliberate adaptations.
  Flickr has no official UGS recipe, so the PubMed regularization family is an
  explicitly disclosed larger-graph transfer rather than an author default.

## Full-graph models and Flickr

- GCN, GAT, and mean-aggregation GraphSAGE use the documented PyTorch Geometric
  operators under a common two-layer, 64-hidden-channel training protocol.
- Flickr uses the official PyTorch Geometric `Flickr`/GraphSAINT artifact and
  fixed split: <https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Flickr.html>.
- The four raw Flickr file hashes, published dimensions, split counts, graph
  symmetry, duplicate count, and self-loop count are checked before execution.

## Claim boundary

The manuscript may call DropEdge and UGS implemented strong baselines with the
above qualifications. It must not say that an authors' environment was exactly
reproduced, that statistical superiority is guaranteed, or that a full-graph
reference satisfies a sparse deployment budget. All comparisons use local raw
seed-level outcomes; cross-paper values are never inserted into Wilcoxon tests.
