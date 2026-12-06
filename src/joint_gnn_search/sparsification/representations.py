"""Phase 5 graph chromosomes and deterministic decoders."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from joint_gnn_search.sparsification.edges import (
    SparsifiedGraph,
    cosine_edge_scores,
    jaccard_edge_scores,
    retained_edge_count,
    symmetric_edge_index,
)


def minmax_scores(values: Tensor) -> Tensor:
    """Map a score vector to [0, 1], using zero for a constant vector."""

    values = values.detach().cpu().to(torch.float64)
    if not values.numel():
        return values
    low, high = values.min(), values.max()
    if float(high - low) == 0.0:
        return torch.zeros_like(values)
    return (values - low) / (high - low)


def structural_edge_scores(unique_edges: Tensor, num_nodes: int) -> Tensor:
    """Score observed edges by normalized endpoint-degree sum, without labels."""

    degree = torch.zeros(num_nodes, dtype=torch.float64)
    ones = torch.ones(unique_edges.shape[0], dtype=torch.float64)
    if unique_edges.numel():
        degree.scatter_add_(0, unique_edges[:, 0], ones)
        degree.scatter_add_(0, unique_edges[:, 1], ones)
    return minmax_scores(degree[unique_edges[:, 0]] + degree[unique_edges[:, 1]])


@dataclass(frozen=True)
class EdgeScoreComponents:
    """Precomputed, label-free compact-representation score components."""

    cosine: Tensor
    jaccard: Tensor
    structural: Tensor

    @classmethod
    def build(
        cls, unique_edges: Tensor, features: Tensor, num_nodes: int
    ) -> "EdgeScoreComponents":
        return cls(
            cosine=minmax_scores(cosine_edge_scores(unique_edges, features)),
            jaccard=minmax_scores(jaccard_edge_scores(unique_edges, num_nodes)),
            structural=structural_edge_scores(unique_edges, num_nodes),
        )


@dataclass(frozen=True)
class DirectMaskSpec:
    """One Boolean gene per canonical observed undirected edge."""

    mask: tuple[bool, ...]

    @property
    def encoding(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.mask)


@dataclass(frozen=True)
class CompactGraphSpec:
    """Simplex score weights plus a target retention ratio."""

    cosine_weight: float
    jaccard_weight: float
    structural_weight: float
    retention_ratio: float

    @property
    def weights(self) -> tuple[float, float, float]:
        return (
            self.cosine_weight,
            self.jaccard_weight,
            self.structural_weight,
        )

    @property
    def encoding(self) -> tuple[int, int, int, int]:
        return tuple(round(value * 1000) for value in (*self.weights, self.retention_ratio))


def repair_compact(
    weights: Sequence[float], retention_ratio: float, minimum: float = 0.1,
    maximum: float = 0.9,
) -> tuple[CompactGraphSpec, int]:
    """Project weights to the simplex and clamp/quantize retention deterministically."""

    repairs = 0
    cleaned = []
    for value in weights[:3]:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0:
            numeric = 0.0
            repairs += 1
        cleaned.append(numeric)
    while len(cleaned) < 3:
        cleaned.append(0.0)
        repairs += 1
    total = sum(cleaned)
    if total <= 0.0:
        cleaned = [1.0 / 3.0] * 3
        repairs += 1
    else:
        normalized = [value / total for value in cleaned]
        repairs += int(any(abs(a - b) > 1e-12 for a, b in zip(cleaned, normalized)))
        cleaned = normalized
    exact_units = [value * 1000 for value in cleaned]
    units = [math.floor(value) for value in exact_units]
    remainder = 1000 - sum(units)
    order = sorted(range(3), key=lambda index: (-(exact_units[index] - units[index]), index))
    for index in order[:remainder]:
        units[index] += 1
    quantized_weights = [value / 1000 for value in units]
    repairs += int(any(abs(a - b) > 1e-12 for a, b in zip(cleaned, quantized_weights)))
    cleaned = quantized_weights
    retention = float(retention_ratio)
    if not math.isfinite(retention):
        retention = minimum
        repairs += 1
    clamped = min(max(retention, minimum), maximum)
    quantized = round(clamped, 3)
    repairs += int(quantized != retention)
    return CompactGraphSpec(*cleaned, quantized), repairs


def random_compact(rng: random.Random) -> CompactGraphSpec:
    values = [rng.expovariate(1.0) for _ in range(3)]
    specification, _ = repair_compact(values, rng.uniform(0.1, 0.9))
    return specification


def random_direct(edge_count: int, rng: random.Random) -> DirectMaskSpec:
    retention = rng.uniform(0.1, 0.9)
    keep = max(1, min(edge_count, retained_edge_count(edge_count, retention)))
    selected = set(rng.sample(range(edge_count), keep))
    return DirectMaskSpec(tuple(index in selected for index in range(edge_count)))


def decode_direct(
    specification: DirectMaskSpec, unique_edges: Tensor, num_nodes: int
) -> SparsifiedGraph:
    if len(specification.mask) != unique_edges.shape[0]:
        raise ValueError("Direct mask length must equal the unique observed-edge count.")
    selected = unique_edges[torch.tensor(specification.mask, dtype=torch.bool)]
    return SparsifiedGraph(
        unique_edges=selected,
        edge_index=symmetric_edge_index(selected, num_nodes),
        requested_retention_ratio=sum(specification.mask) / len(specification.mask),
        retained_unique_edges=int(selected.shape[0]),
        original_unique_edges=int(unique_edges.shape[0]),
    )


def decode_compact(
    specification: CompactGraphSpec,
    unique_edges: Tensor,
    components: EdgeScoreComponents,
    num_nodes: int,
) -> SparsifiedGraph:
    if abs(sum(specification.weights) - 1.0) > 1e-9 or min(specification.weights) < 0:
        raise ValueError("Compact weights must be nonnegative and sum to one.")
    scores = (
        specification.cosine_weight * components.cosine
        + specification.jaccard_weight * components.jaccard
        + specification.structural_weight * components.structural
    )
    count = retained_edge_count(unique_edges.shape[0], specification.retention_ratio)
    ranked = sorted(
        range(unique_edges.shape[0]),
        key=lambda index: (
            -float(scores[index]),
            int(unique_edges[index, 0]),
            int(unique_edges[index, 1]),
        ),
    )
    selected = torch.unique(unique_edges[ranked[:count]], dim=0, sorted=True)
    return SparsifiedGraph(
        unique_edges=selected,
        edge_index=symmetric_edge_index(selected, num_nodes),
        requested_retention_ratio=specification.retention_ratio,
        retained_unique_edges=int(selected.shape[0]),
        original_unique_edges=int(unique_edges.shape[0]),
    )
