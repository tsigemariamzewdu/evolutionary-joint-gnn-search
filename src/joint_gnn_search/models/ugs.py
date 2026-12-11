"""Modern PyG primitives for Unified GNN Sparsification (UGS)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from joint_gnn_search.sparsification.edges import retained_edge_count


class ElementwiseMask(nn.Module):
    """Trainable soft mask multiplied by an accumulated binary mask."""

    def __init__(self, shape: torch.Size) -> None:
        super().__init__()
        self.trainable = nn.Parameter(torch.ones(shape))
        self.register_buffer("fixed", torch.ones(shape))

    def forward(self, original: Tensor) -> Tensor:
        return original * self.trainable * self.fixed

    def reset_soft(self) -> None:
        with torch.no_grad():
            self.trainable.fill_(1.0)


class MaskedGCNLayer(nn.Module):
    """GCN propagation with an explicit elementwise weight-mask module."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_channels, in_channels)))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.mask = ElementwiseMask(self.weight.shape)
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
    ) -> Tensor:
        normalized_edge_index, normalized_weight = gcn_norm(
            edge_index,
            edge_weight,
            num_nodes=x.shape[0],
            improved=False,
            add_self_loops=True,
            flow="source_to_target",
            dtype=x.dtype,
        )
        projected = nn.functional.linear(x, self.mask(self.weight))
        source, destination = normalized_edge_index
        messages = projected[source] * normalized_weight.unsqueeze(-1)
        output = torch.zeros(
            (x.shape[0], projected.shape[1]),
            dtype=projected.dtype,
            device=projected.device,
        )
        output.index_add_(0, destination, messages)
        return output + self.bias


@dataclass(frozen=True)
class UGSBinaryMasks:
    edge_mask: Tensor
    weight_masks: tuple[Tensor, Tensor]

    @property
    def retained_edges(self) -> int:
        return int(self.edge_mask.sum())

    @property
    def retained_weights(self) -> int:
        return sum(int(mask.sum()) for mask in self.weight_masks)


def _directed_representation(
    unique_edges: Tensor,
    num_nodes: int,
) -> tuple[Tensor, Tensor]:
    if (
        unique_edges.dtype != torch.long
        or unique_edges.ndim != 2
        or unique_edges.shape[1] != 2
    ):
        raise ValueError("unique_edges must have shape [num_edges, 2] and dtype long.")
    if unique_edges.numel() and torch.any(unique_edges[:, 0] >= unique_edges[:, 1]):
        raise ValueError("unique_edges must be canonical pairs with source < destination.")
    if unique_edges.numel() and (
        int(unique_edges.min()) < 0 or int(unique_edges.max()) >= num_nodes
    ):
        raise ValueError("unique_edges contains a node outside the valid range.")
    if torch.unique(unique_edges, dim=0).shape[0] != unique_edges.shape[0]:
        raise ValueError("unique_edges cannot contain duplicates.")

    pair_ids = torch.arange(unique_edges.shape[0], dtype=torch.long)
    directed = torch.cat((unique_edges, unique_edges.flip(dims=(1,))), dim=0)
    directed_pair_ids = torch.cat((pair_ids, pair_ids), dim=0)
    if not directed.numel():
        return torch.empty((2, 0), dtype=torch.long), directed_pair_ids
    order = torch.argsort(directed[:, 0] * num_nodes + directed[:, 1])
    return directed[order].t().contiguous(), directed_pair_ids[order]


def _top_magnitude_mask(
    scores: Tensor,
    current_mask: Tensor,
    keep: int,
) -> Tensor:
    """Keep an exact number of currently active entries with stable tie breaks."""

    if scores.shape != current_mask.shape or current_mask.dtype != torch.bool:
        raise ValueError("scores and boolean current_mask must have equal shapes.")
    active = torch.nonzero(current_mask.flatten(), as_tuple=False).flatten().tolist()
    if not 0 <= keep <= len(active):
        raise ValueError("keep must be between zero and the active entry count.")
    flat_scores = scores.detach().abs().flatten().cpu()
    ranked = sorted(active, key=lambda index: (-float(flat_scores[index]), index))
    selected = torch.zeros(current_mask.numel(), dtype=torch.bool)
    if keep:
        selected[torch.tensor(ranked[:keep], dtype=torch.long)] = True
    return selected.reshape(current_mask.shape).to(current_mask.device)


class UGSTwoLayerGCN(nn.Module):
    """Two-layer GCN with tied edge masks and trainable weight masks."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        unique_edges: Tensor,
        num_nodes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        directed_edge_index, directed_pair_ids = _directed_representation(
            unique_edges.detach().cpu(), num_nodes
        )
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.register_buffer("unique_edges", unique_edges.detach().cpu().clone())
        self.register_buffer("directed_edge_index", directed_edge_index)
        self.register_buffer("directed_pair_ids", directed_pair_ids)
        self.edge_mask_train = nn.Parameter(torch.ones(unique_edges.shape[0]))
        self.register_buffer(
            "edge_mask_fixed",
            torch.ones(unique_edges.shape[0], dtype=torch.bool),
        )
        self.conv1 = MaskedGCNLayer(in_channels, hidden_channels)
        self.conv2 = MaskedGCNLayer(hidden_channels, out_channels)

    @property
    def weight_mask_modules(self) -> tuple[ElementwiseMask, ElementwiseMask]:
        return self.conv1.mask, self.conv2.mask

    def mask_parameters(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        first, second = self.weight_mask_modules
        return self.edge_mask_train, first.trainable, second.trainable

    def base_parameters(self) -> list[nn.Parameter]:
        mask_ids = {id(parameter) for parameter in self.mask_parameters()}
        return [parameter for parameter in self.parameters() if id(parameter) not in mask_ids]

    def base_state(self) -> dict[str, Tensor]:
        """Snapshot only GCN weights/biases, excluding every mask."""

        state = {
            "conv1_weight": self.conv1.weight.detach().clone(),
            "conv2_weight": self.conv2.weight.detach().clone(),
        }
        if self.conv1.bias is not None:
            state["conv1_bias"] = self.conv1.bias.detach().clone()
        if self.conv2.bias is not None:
            state["conv2_bias"] = self.conv2.bias.detach().clone()
        return state

    def load_base_state(self, state: dict[str, Tensor]) -> None:
        """Rewind GCN weights/biases without modifying learned binary masks."""

        with torch.no_grad():
            self.conv1.weight.copy_(state["conv1_weight"])
            self.conv2.weight.copy_(state["conv2_weight"])
            if self.conv1.bias is not None:
                self.conv1.bias.copy_(state["conv1_bias"])
            if self.conv2.bias is not None:
                self.conv2.bias.copy_(state["conv2_bias"])

    def forward_with_embeddings(
        self,
        x: Tensor,
        _edge_index: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if _edge_index is None:
            # Mask discovery operates on the full observed graph with a tied,
            # differentiable value for each undirected edge pair.
            directed_edge_index = self.directed_edge_index.to(x.device)
            pair_ids = self.directed_pair_ids.to(x.device)
            edge_values = (
                self.edge_mask_train
                * self.edge_mask_fixed.to(self.edge_mask_train.dtype)
            )
            directed_edge_weight = edge_values[pair_ids]
        else:
            # Once masks are frozen, callers pass the physically sparse graph.
            # Avoid propagating zero-valued messages over removed full-graph
            # entries so measured deployment latency matches reported MACs.
            directed_edge_index = _edge_index.to(x.device)
            directed_edge_weight = torch.ones(
                directed_edge_index.shape[1],
                dtype=x.dtype,
                device=x.device,
            )
        hidden = self.conv1(x, directed_edge_index, directed_edge_weight)
        hidden = torch.relu(hidden)
        hidden = nn.functional.dropout(hidden, p=self.dropout, training=self.training)
        logits = self.conv2(hidden, directed_edge_index, directed_edge_weight)
        return logits, hidden

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        logits, _ = self.forward_with_embeddings(x, edge_index)
        return logits

    def mask_l1(self) -> tuple[Tensor, Tensor]:
        edge_active = self.edge_mask_fixed.to(self.edge_mask_train.dtype)
        edge_penalty = (self.edge_mask_train * edge_active).abs().sum()
        weight_penalty = sum(
            (module.trainable * module.fixed).abs().sum()
            for module in self.weight_mask_modules
        )
        return edge_penalty, weight_penalty

    def reset_soft_masks(self, trainable: bool = True) -> None:
        with torch.no_grad():
            self.edge_mask_train.fill_(1.0)
        self.edge_mask_train.requires_grad_(trainable)
        for module in self.weight_mask_modules:
            module.reset_soft()
            module.trainable.requires_grad_(trainable)

    def current_binary_masks(self) -> UGSBinaryMasks:
        return UGSBinaryMasks(
            edge_mask=self.edge_mask_fixed.detach().clone(),
            weight_masks=tuple(
                module.fixed.detach().bool().clone()
                for module in self.weight_mask_modules
            ),
        )

    def prune_by_soft_magnitude(
        self,
        target_edge_retention: float,
        weight_prune_fraction: float = 0.2,
    ) -> UGSBinaryMasks:
        """Accumulate exact edge pruning and global weight-mask pruning."""

        if not 0.0 < target_edge_retention <= 1.0:
            raise ValueError("target_edge_retention must be in (0, 1].")
        if not 0.0 <= weight_prune_fraction < 1.0:
            raise ValueError("weight_prune_fraction must be in [0, 1).")
        edge_target = retained_edge_count(
            self.edge_mask_fixed.numel(), target_edge_retention
        )
        edge_target = min(edge_target, int(self.edge_mask_fixed.sum()))
        new_edge_mask = _top_magnitude_mask(
            self.edge_mask_train,
            self.edge_mask_fixed,
            edge_target,
        )

        modules = self.weight_mask_modules
        current_weight_masks = [module.fixed.bool() for module in modules]
        active_weights = sum(int(mask.sum()) for mask in current_weight_masks)
        keep_weights = retained_edge_count(
            active_weights,
            1.0 - weight_prune_fraction,
        )
        scores = torch.cat(
            [module.trainable.detach().abs().flatten() for module in modules]
        )
        current = torch.cat([mask.flatten() for mask in current_weight_masks])
        combined = _top_magnitude_mask(scores, current, keep_weights)
        split = modules[0].fixed.numel()
        new_weight_masks = (
            combined[:split].reshape_as(modules[0].fixed),
            combined[split:].reshape_as(modules[1].fixed),
        )
        with torch.no_grad():
            self.edge_mask_fixed.copy_(new_edge_mask)
            for module, mask in zip(modules, new_weight_masks):
                module.fixed.copy_(mask.to(module.fixed.dtype))
        return self.current_binary_masks()

    def sparse_edge_index(self) -> Tensor:
        """Return the binary-pruned symmetric deployment graph."""

        pair_ids = self.directed_pair_ids
        keep = self.edge_mask_fixed[pair_ids]
        return self.directed_edge_index[:, keep].detach().clone()
