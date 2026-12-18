"""Typed Phase 3 architecture grammar and configurable GNN builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Iterator, Literal

import torch
from torch import Tensor, nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


Operator = Literal["gcn", "sage", "gat"]
OPERATORS: tuple[Operator, ...] = ("gcn", "sage", "gat")
HIDDEN_CHANNELS = (16, 32, 64)
DROPOUTS = (0.0, 0.3, 0.5)
MIN_DEPTH = 2
MAX_DEPTH = 4
ENCODING_LENGTH = 8

_OPERATOR_TO_CODE = {operator: index for index, operator in enumerate(OPERATORS)}


@dataclass(frozen=True)
class ArchitectureSpec:
    """One legal architecture in the frozen D-011 grammar."""

    operators: tuple[Operator, ...]
    hidden_channels: int
    dropout: float
    residual: bool

    def __post_init__(self) -> None:
        if not MIN_DEPTH <= len(self.operators) <= MAX_DEPTH:
            raise ValueError("Architecture depth must be between 2 and 4 layers.")
        if any(operator not in OPERATORS for operator in self.operators):
            raise ValueError(f"Operators must be selected from {OPERATORS}.")
        if self.hidden_channels not in HIDDEN_CHANNELS:
            raise ValueError(f"hidden_channels must be selected from {HIDDEN_CHANNELS}.")
        if self.dropout not in DROPOUTS:
            raise ValueError(f"dropout must be selected from {DROPOUTS}.")
        if self.residual and self.depth < 3:
            raise ValueError("Residual connections require at least two hidden layers.")

    @property
    def depth(self) -> int:
        return len(self.operators)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def encode(self) -> tuple[int, ...]:
        """Encode as fixed length: depth, four operators, width, dropout, residual."""

        padded_operators = [
            _OPERATOR_TO_CODE[operator] for operator in self.operators
        ] + [-1] * (MAX_DEPTH - self.depth)
        return (
            self.depth,
            *padded_operators,
            HIDDEN_CHANNELS.index(self.hidden_channels),
            DROPOUTS.index(self.dropout),
            int(self.residual),
        )

    @classmethod
    def decode(cls, encoding: tuple[int, ...]) -> ArchitectureSpec:
        """Decode a validated fixed-length architecture chromosome."""

        if len(encoding) != ENCODING_LENGTH:
            raise ValueError(f"Architecture encoding must contain {ENCODING_LENGTH} integers.")
        if not all(isinstance(value, int) for value in encoding):
            raise ValueError("Architecture encoding values must be integers.")
        depth = encoding[0]
        if not MIN_DEPTH <= depth <= MAX_DEPTH:
            raise ValueError("Encoded depth must be between 2 and 4.")
        operator_codes = encoding[1:5]
        active_codes = operator_codes[:depth]
        padding = operator_codes[depth:]
        if any(code not in range(len(OPERATORS)) for code in active_codes):
            raise ValueError("Encoded operator is outside the legal range.")
        if any(code != -1 for code in padding):
            raise ValueError("Unused operator positions must contain -1 sentinels.")
        width_code, dropout_code, residual_code = encoding[5:]
        if width_code not in range(len(HIDDEN_CHANNELS)):
            raise ValueError("Encoded hidden width is outside the legal range.")
        if dropout_code not in range(len(DROPOUTS)):
            raise ValueError("Encoded dropout is outside the legal range.")
        if residual_code not in (0, 1):
            raise ValueError("Encoded residual flag must be 0 or 1.")
        return cls(
            operators=tuple(OPERATORS[code] for code in active_codes),
            hidden_channels=HIDDEN_CHANNELS[width_code],
            dropout=DROPOUTS[dropout_code],
            residual=bool(residual_code),
        )


def iter_architecture_specs() -> Iterator[ArchitectureSpec]:
    """Yield every legal specification exactly once in deterministic order."""

    for depth in range(MIN_DEPTH, MAX_DEPTH + 1):
        residual_options = (False,) if depth == 2 else (False, True)
        for operators, width, dropout, residual in product(
            product(OPERATORS, repeat=depth),
            HIDDEN_CHANNELS,
            DROPOUTS,
            residual_options,
        ):
            yield ArchitectureSpec(
                operators=tuple(operators),
                hidden_channels=width,
                dropout=dropout,
                residual=residual,
            )


def architecture_space_cardinality() -> int:
    """Return the exact D-011 search-space size."""

    return sum(
        len(OPERATORS) ** depth
        * len(HIDDEN_CHANNELS)
        * len(DROPOUTS)
        * (1 if depth == 2 else 2)
        for depth in range(MIN_DEPTH, MAX_DEPTH + 1)
    )


class ConfigurableGNN(nn.Module):
    """Build heterogeneous GCN/GraphSAGE/GAT networks from an ArchitectureSpec."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        specification: ArchitectureSpec,
    ) -> None:
        super().__init__()
        self.specification = specification
        self.dropout = specification.dropout
        layers: list[nn.Module] = []
        input_width = in_channels
        for index, operator in enumerate(specification.operators):
            is_output = index == specification.depth - 1
            output_width = out_channels if is_output else specification.hidden_channels
            layers.append(
                self._make_layer(operator, input_width, output_width, is_output)
            )
            input_width = output_width
        self.layers = nn.ModuleList(layers)

    def _make_layer(
        self,
        operator: Operator,
        in_channels: int,
        out_channels: int,
        is_output: bool,
    ) -> nn.Module:
        if operator == "gcn":
            return GCNConv(
                in_channels,
                out_channels,
                add_self_loops=True,
                normalize=True,
                cached=False,
            )
        if operator == "sage":
            return SAGEConv(in_channels, out_channels, aggr="mean")
        heads = 1 if is_output else 4
        per_head_channels = out_channels if is_output else out_channels // heads
        return GATConv(
            in_channels,
            per_head_channels,
            heads=heads,
            concat=not is_output,
            dropout=0.0,
            add_self_loops=True,
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        logits, _ = self.forward_with_embeddings(x, edge_index)
        return logits

    def forward_with_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return logits and the final hidden representation before classification."""

        hidden: Tensor | None = None
        for index, layer in enumerate(self.layers):
            is_output = index == len(self.layers) - 1
            updated = layer(x, edge_index)
            if is_output:
                if hidden is None:
                    raise RuntimeError("Architecture contains no hidden layer.")
                return updated, hidden
            if self.specification.residual and index > 0:
                updated = updated + x
            x = torch.relu(updated)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
            hidden = x
        raise RuntimeError("Architecture contains no output layer.")


def architecture_cost(
    model: nn.Module,
    specification: ArchitectureSpec,
    stored_directed_edges: int,
    num_nodes: int,
) -> dict[str, int]:
    """Report parameters and a transparent directed edge-message proxy.

    GCN and GAT include one model self-loop per node. A GAT hidden layer sends one
    attention-weighted message per head; all other layers send one message per
    stored edge. GraphSAGE's separate root transform is reflected in parameters,
    not in the edge-message count.
    """

    if stored_directed_edges < 0 or num_nodes < 0:
        raise ValueError("Graph sizes cannot be negative.")
    edge_messages = 0
    for index, operator in enumerate(specification.operators):
        is_output = index == specification.depth - 1
        edge_entries = stored_directed_edges + (num_nodes if operator != "sage" else 0)
        heads = 4 if operator == "gat" and not is_output else 1
        edge_messages += edge_entries * heads
    return {
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "directed_edge_messages": edge_messages,
    }


def architecture_macs(
    specification: ArchitectureSpec,
    stored_directed_edges: int,
    num_nodes: int,
    in_channels: int,
    out_channels: int,
) -> dict[str, int]:
    """Count propagation and dense-transformation multiply-accumulates.

    The primary reviewer-requested value is ``message_passing_macs``: one MAC
    per propagated message channel. GCN/GAT model-added self-loops are included.
    Dense node-wise transforms are kept separate so edge and model savings are
    not conflated. Attention-score operations, activations, and normalization
    are outside this deliberately auditable MAC convention.
    """

    if min(stored_directed_edges, num_nodes, in_channels, out_channels) < 0:
        raise ValueError("Graph and channel sizes cannot be negative.")
    input_width = in_channels
    message_passing_macs = 0
    dense_transformation_macs = 0
    for index, operator in enumerate(specification.operators):
        is_output = index == specification.depth - 1
        output_width = out_channels if is_output else specification.hidden_channels
        if operator == "sage":
            message_passing_macs += stored_directed_edges * input_width
            # SAGEConv applies separate neighbor and root transformations.
            dense_transformation_macs += 2 * num_nodes * input_width * output_width
        else:
            edge_entries = stored_directed_edges + num_nodes
            message_passing_macs += edge_entries * output_width
            dense_transformation_macs += num_nodes * input_width * output_width
        input_width = output_width
    return {
        "message_passing_macs": message_passing_macs,
        "dense_transformation_macs": dense_transformation_macs,
        "reported_total_macs": message_passing_macs + dense_transformation_macs,
    }


def revision_guide_macs(
    specification: ArchitectureSpec,
    num_nodes: int,
    retained_undirected_edges: int,
) -> int:
    """Return the Phase 2 revision guide's declared GNN MAC objective.

    The instructor-provided formula is

    ``L * (|V| * d_h**2 + |E'| * d_h)``,

    where ``L`` is architecture depth, ``d_h`` is the shared hidden width, and
    ``|E'|`` counts retained unique undirected input edges.  This objective is
    intentionally kept separate from :func:`architecture_macs`, whose
    operator-specific audit includes directed storage and model-added loops.
    """

    if num_nodes < 0 or retained_undirected_edges < 0:
        raise ValueError("Graph sizes cannot be negative.")
    hidden = specification.hidden_channels
    return specification.depth * (
        num_nodes * hidden * hidden + retained_undirected_edges * hidden
    )
