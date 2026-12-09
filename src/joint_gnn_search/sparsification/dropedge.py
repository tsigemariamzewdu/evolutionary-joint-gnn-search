"""Canonical per-epoch DropEdge sampling over undirected input edges."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from joint_gnn_search.sparsification.edges import (
    retained_edge_count,
    symmetric_edge_index,
    unique_undirected_edges,
)


@dataclass
class DropEdgeSampler:
    """Resample an exact symmetric edge subset for every training epoch.

    Sampling is a pure function of ``seed`` and the one-based epoch, making
    resumed and repeated runs independent of call order. Evaluation should use
    ``full_edge_index`` because canonical DropEdge is disabled at validation and
    test time.
    """

    full_edge_index: Tensor
    num_nodes: int
    retention_ratio: float
    seed: int
    _unique_edges: Tensor = field(init=False, repr=False)
    _device: torch.device = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.retention_ratio <= 1.0:
            raise ValueError("retention_ratio must be in (0, 1].")
        self._device = self.full_edge_index.device
        self._unique_edges = unique_undirected_edges(self.full_edge_index)

    @property
    def retained_unique_edges(self) -> int:
        return retained_edge_count(self._unique_edges.shape[0], self.retention_ratio)

    def sample(self, epoch: int) -> Tensor:
        if epoch < 1:
            raise ValueError("epoch must be one-based and positive.")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + epoch)
        order = torch.randperm(self._unique_edges.shape[0], generator=generator)
        selected = self._unique_edges[order[: self.retained_unique_edges]]
        return symmetric_edge_index(selected, self.num_nodes).to(self._device)

    def __call__(self, epoch: int) -> Tensor:
        return self.sample(epoch)
