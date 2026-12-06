"""Deterministic operations over unique undirected input edges."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

import torch
from torch import Tensor


@dataclass(frozen=True)
class SparsifiedGraph:
    """A selected unique-edge set and its symmetric PyG representation."""

    unique_edges: Tensor
    edge_index: Tensor
    requested_retention_ratio: float
    retained_unique_edges: int
    original_unique_edges: int

    @property
    def realized_retention_ratio(self) -> float:
        if self.original_unique_edges == 0:
            return 0.0
        return self.retained_unique_edges / self.original_unique_edges


def unique_undirected_edges(edge_index: Tensor) -> Tensor:
    """Return sorted canonical pairs ``(min(u,v), max(u,v))`` without loops."""

    if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges] and dtype torch.long.")
    edges = edge_index.detach().cpu().t().contiguous()
    if not edges.numel():
        return torch.empty((0, 2), dtype=torch.long)
    edges = edges[edges[:, 0] != edges[:, 1]]
    if not edges.numel():
        return torch.empty((0, 2), dtype=torch.long)
    canonical = torch.stack(
        (
            torch.minimum(edges[:, 0], edges[:, 1]),
            torch.maximum(edges[:, 0], edges[:, 1]),
        ),
        dim=1,
    )
    return torch.unique(canonical, dim=0, sorted=True)


def retained_edge_count(total_edges: int, retention_ratio: float) -> int:
    """Round ``total_edges * retention_ratio`` to nearest integer, halves up."""

    if total_edges < 0:
        raise ValueError("total_edges cannot be negative.")
    if not 0.0 <= retention_ratio <= 1.0:
        raise ValueError("retention_ratio must be in [0, 1].")
    exact = Decimal(total_edges) * Decimal(str(retention_ratio))
    return int(exact.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def symmetric_edge_index(unique_edges: Tensor, num_nodes: int) -> Tensor:
    """Decode canonical pairs into two sorted directed entries per pair."""

    if unique_edges.dtype != torch.long or unique_edges.ndim != 2 or unique_edges.shape[1] != 2:
        raise ValueError("unique_edges must have shape [num_edges, 2] and dtype torch.long.")
    if unique_edges.numel() and (
        int(unique_edges.min()) < 0 or int(unique_edges.max()) >= num_nodes
    ):
        raise ValueError("unique_edges contains a node outside the valid range.")
    if unique_edges.numel() and torch.any(unique_edges[:, 0] >= unique_edges[:, 1]):
        raise ValueError("unique_edges must contain canonical non-self-loop pairs with u < v.")
    canonical = torch.unique(unique_edges.detach().cpu(), dim=0, sorted=True)
    if canonical.shape[0] != unique_edges.shape[0]:
        raise ValueError("unique_edges contains duplicate pairs.")
    if not canonical.numel():
        return torch.empty((2, 0), dtype=torch.long)
    directed = torch.cat((canonical, canonical.flip(dims=(1,))), dim=0)
    order = torch.argsort(directed[:, 0] * num_nodes + directed[:, 1])
    return directed[order].t().contiguous()


def cosine_edge_scores(unique_edges: Tensor, features: Tensor) -> Tensor:
    """Score endpoints by cosine similarity using features only."""

    cpu_features = features.detach().cpu().to(torch.float64)
    left = cpu_features[unique_edges[:, 0]]
    right = cpu_features[unique_edges[:, 1]]
    denominator = torch.linalg.vector_norm(left, dim=1) * torch.linalg.vector_norm(
        right, dim=1
    )
    numerator = (left * right).sum(dim=1)
    return torch.where(denominator > 0, numerator / denominator, torch.zeros_like(numerator))


def jaccard_edge_scores(unique_edges: Tensor, num_nodes: int) -> Tensor:
    """Score endpoints by Jaccard similarity of their open neighborhoods."""

    neighborhoods = [set() for _ in range(num_nodes)]
    for source, destination in unique_edges.tolist():
        neighborhoods[source].add(destination)
        neighborhoods[destination].add(source)

    scores = []
    for source, destination in unique_edges.tolist():
        left = neighborhoods[source]
        right = neighborhoods[destination]
        union_size = len(left | right)
        scores.append(len(left & right) / union_size if union_size else 0.0)
    return torch.tensor(scores, dtype=torch.float64)


def _select_top_scored(unique_edges: Tensor, scores: Tensor, count: int) -> Tensor:
    if scores.ndim != 1 or scores.numel() != unique_edges.shape[0]:
        raise ValueError("scores must contain one value per unique edge.")
    ranked = sorted(
        range(unique_edges.shape[0]),
        key=lambda index: (
            -float(scores[index]),
            int(unique_edges[index, 0]),
            int(unique_edges[index, 1]),
        ),
    )
    selected = unique_edges[ranked[:count]]
    return torch.unique(selected, dim=0, sorted=True)


def sparsify_edges(
    edge_index: Tensor,
    num_nodes: int,
    retention_ratio: float,
    method: str,
    features: Tensor | None = None,
    random_seed: int | None = None,
) -> SparsifiedGraph:
    """Select observed unique edges without labels and restore symmetry."""

    original = unique_undirected_edges(edge_index)
    keep = retained_edge_count(original.shape[0], retention_ratio)
    if method == "full":
        if retention_ratio != 1.0:
            raise ValueError("The full method is valid only at retention_ratio=1.0.")
        selected = original
    elif method == "random":
        if random_seed is None:
            raise ValueError("random_seed is required for random sparsification.")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(random_seed)
        selected = original[torch.randperm(original.shape[0], generator=generator)[:keep]]
        selected = torch.unique(selected, dim=0, sorted=True)
    elif method == "cosine":
        if features is None:
            raise ValueError("features are required for cosine sparsification.")
        selected = _select_top_scored(original, cosine_edge_scores(original, features), keep)
    elif method == "jaccard":
        selected = _select_top_scored(
            original, jaccard_edge_scores(original, num_nodes), keep
        )
    else:
        raise ValueError(f"Unknown sparsification method: {method}")

    decoded = symmetric_edge_index(selected, num_nodes)
    return SparsifiedGraph(
        unique_edges=selected,
        edge_index=decoded,
        requested_retention_ratio=retention_ratio,
        retained_unique_edges=int(selected.shape[0]),
        original_unique_edges=int(original.shape[0]),
    )
