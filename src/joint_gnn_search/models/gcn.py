"""The fixed two-layer GCN used by the Phase 1 baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv

from joint_gnn_search.config import ModelConfig


class GCN(nn.Module):
    """A conventional two-layer full-batch graph convolutional network."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.dropout = config.dropout
        convolution_options = {
            "add_self_loops": config.add_self_loops,
            "normalize": config.normalize_adjacency,
            "cached": config.cached_normalization,
        }
        self.conv1 = GCNConv(
            in_channels,
            config.hidden_channels,
            **convolution_options,
        )
        self.conv2 = GCNConv(
            config.hidden_channels,
            out_channels,
            **convolution_options,
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
