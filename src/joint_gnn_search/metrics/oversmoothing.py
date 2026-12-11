"""Direct representation-diversity metrics for over-smoothing analysis."""

from __future__ import annotations

import torch
from torch import Tensor

from joint_gnn_search.sparsification.edges import unique_undirected_edges


@torch.no_grad()
def normalized_dirichlet_energy(
    embeddings: Tensor,
    reference_edge_index: Tensor,
) -> float:
    """Mean squared distance across reference edges after row normalization.

    The same original-graph edge set must be supplied for every method in a
    comparison. This prevents edge deletion from mechanically reducing the
    number of terms in the metric. Higher values indicate greater local
    representation diversity (less smoothing under this measure).
    """

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [num_nodes, num_features].")
    if not embeddings.is_floating_point():
        raise ValueError("embeddings must have a floating-point dtype.")
    edges = unique_undirected_edges(reference_edge_index)
    if edges.numel() and int(edges.max()) >= embeddings.shape[0]:
        raise ValueError("reference_edge_index contains an unknown node.")
    if not edges.numel():
        return 0.0
    normalized = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    edges = edges.to(normalized.device)
    differences = normalized[edges[:, 0]] - normalized[edges[:, 1]]
    return float(differences.square().sum(dim=1).mean())
