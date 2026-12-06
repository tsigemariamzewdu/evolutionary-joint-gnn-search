"""Structural metrics for an undirected input graph."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from joint_gnn_search.sparsification.edges import unique_undirected_edges


def graph_structure_metrics(
    edge_index: Tensor,
    num_nodes: int,
    original_unique_edges: int,
) -> dict[str, Any]:
    """Measure retention, isolation, and connected components without repair."""

    edges = unique_undirected_edges(edge_index)
    degree = torch.zeros(num_nodes, dtype=torch.long)
    if edges.numel():
        degree.scatter_add_(0, edges[:, 0], torch.ones(edges.shape[0], dtype=torch.long))
        degree.scatter_add_(0, edges[:, 1], torch.ones(edges.shape[0], dtype=torch.long))

    parent = list(range(num_nodes))
    component_size = [1] * num_nodes

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if component_size[left_root] < component_size[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        component_size[left_root] += component_size[right_root]

    for source, destination in edges.tolist():
        union(source, destination)

    sizes: dict[int, int] = {}
    for node in range(num_nodes):
        root = find(node)
        sizes[root] = sizes.get(root, 0) + 1

    retained = int(edges.shape[0])
    return {
        "num_nodes": num_nodes,
        "unique_undirected_edges": retained,
        "stored_directed_entries": int(edge_index.shape[1]),
        "retained_edge_ratio": (
            retained / original_unique_edges if original_unique_edges else 0.0
        ),
        "isolated_nodes": int((degree == 0).sum()),
        "connected_components": len(sizes),
        "largest_component_nodes": max(sizes.values(), default=0),
        "minimum_degree": int(degree.min()) if num_nodes else 0,
        "maximum_degree": int(degree.max()) if num_nodes else 0,
        "mean_degree": float(degree.to(torch.float64).mean()) if num_nodes else 0.0,
    }
