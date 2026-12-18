"""Topology-aware direct-mask initialization, repair, and variation."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor

from joint_gnn_search.sparsification.edges import retained_edge_count
from joint_gnn_search.sparsification.representations import (
    DirectMaskSpec,
    EdgeScoreComponents,
)


@dataclass(frozen=True)
class MaskRepairResult:
    specification: DirectMaskSpec
    repairs: int


@dataclass(frozen=True)
class ConnectivityRepairResult:
    """A fixed-cardinality mask repaired with an original-component forest."""

    specification: DirectMaskSpec
    repairs: int
    backbone_edges: int
    target_edges: int


@dataclass(frozen=True)
class ConnectivityRepairPlan:
    """Dataset-level forest and deterministic rankings reused by every candidate."""

    edge_count: int
    forest: tuple[int, ...]
    forest_set: frozenset[int]
    removal_order: tuple[int, ...]
    addition_order: tuple[int, ...]


def maximum_spanning_forest_indices(
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
) -> tuple[int, ...]:
    """Return deterministic maximum-priority Kruskal forest edge indices."""

    if (
        unique_edges.dtype != torch.long
        or unique_edges.ndim != 2
        or unique_edges.shape[1] != 2
    ):
        raise ValueError("unique_edges must have shape [num_edges, 2] and dtype long.")
    if priority.ndim != 1 or priority.numel() != unique_edges.shape[0]:
        raise ValueError("priority must contain one value per unique edge.")
    if num_nodes < 0:
        raise ValueError("num_nodes cannot be negative.")
    if unique_edges.numel() and (
        int(unique_edges.min()) < 0 or int(unique_edges.max()) >= num_nodes
    ):
        raise ValueError("unique_edges contains a node outside the valid range.")
    if unique_edges.numel() and torch.any(unique_edges[:, 0] >= unique_edges[:, 1]):
        raise ValueError("unique_edges must be canonical non-self-loop pairs.")

    parent = list(range(num_nodes))
    component_size = [1] * num_nodes

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> bool:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return False
        if component_size[left_root] < component_size[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        component_size[left_root] += component_size[right_root]
        return True

    ranked = sorted(
        range(unique_edges.shape[0]),
        key=lambda index: (
            -float(priority[index]),
            int(unique_edges[index, 0]),
            int(unique_edges[index, 1]),
        ),
    )
    forest = []
    for index in ranked:
        source, destination = unique_edges[index].tolist()
        if union(source, destination):
            forest.append(index)
    return tuple(sorted(forest))


def build_connectivity_repair_plan(
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
) -> ConnectivityRepairPlan:
    """Precompute the invariant forest and priority rankings for one dataset."""

    forest = maximum_spanning_forest_indices(unique_edges, num_nodes, priority)
    forest_set = frozenset(forest)
    removal_order = tuple(
        sorted(
            (
                index
                for index in range(unique_edges.shape[0])
                if index not in forest_set
            ),
            key=lambda index: (
                float(priority[index]),
                int(unique_edges[index, 0]),
                int(unique_edges[index, 1]),
            ),
        )
    )
    addition_order = tuple(
        sorted(
            range(unique_edges.shape[0]),
            key=lambda index: (
                -float(priority[index]),
                int(unique_edges[index, 0]),
                int(unique_edges[index, 1]),
            ),
        )
    )
    return ConnectivityRepairPlan(
        edge_count=int(unique_edges.shape[0]),
        forest=forest,
        forest_set=forest_set,
        removal_order=removal_order,
        addition_order=addition_order,
    )


def repair_connectivity_mask(
    mask: tuple[bool, ...] | list[bool],
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    retention_ratio: float,
    plan: ConnectivityRepairPlan | None = None,
) -> ConnectivityRepairResult:
    """Repair to an exact edge count while preserving every input component.

    A deterministic maximum-priority spanning forest is mandatory. The function
    never invents edges and never joins originally disconnected components.
    """

    if len(mask) != unique_edges.shape[0]:
        raise ValueError("Mask and unique_edges must have equal lengths.")
    target = retained_edge_count(len(mask), retention_ratio)
    repair_plan = (
        build_connectivity_repair_plan(unique_edges, num_nodes, priority)
        if plan is None
        else plan
    )
    if repair_plan.edge_count != len(mask):
        raise ValueError("Connectivity repair plan has the wrong edge count.")
    forest = repair_plan.forest
    if target < len(forest):
        minimum_ratio = len(forest) / len(mask) if mask else 0.0
        raise ValueError(
            "Requested retention cannot contain the input spanning forest; "
            f"minimum feasible ratio is {minimum_ratio:.6f}."
        )

    values = [bool(value) for value in mask]
    repairs = 0
    for index in forest:
        if not values[index]:
            values[index] = True
            repairs += 1

    selected = sum(values)
    if selected > target:
        remaining = selected - target
        for index in repair_plan.removal_order:
            if values[index]:
                values[index] = False
                repairs += 1
                remaining -= 1
                if remaining == 0:
                    break
    elif selected < target:
        remaining = target - selected
        for index in repair_plan.addition_order:
            if not values[index]:
                values[index] = True
                repairs += 1
                remaining -= 1
                if remaining == 0:
                    break

    if sum(values) != target:
        raise RuntimeError("Connectivity repair failed to reach the requested edge count.")
    return ConnectivityRepairResult(
        specification=DirectMaskSpec(tuple(values)),
        repairs=repairs,
        backbone_edges=len(forest),
        target_edges=target,
    )


def preservation_priority(components: EdgeScoreComponents) -> Tensor:
    """Return an equal-weight, label-free priority for preserving observed edges."""

    return (components.cosine + components.jaccard + components.structural) / 3.0


def cosine_backbone_priority(components: EdgeScoreComponents) -> Tensor:
    """Return the revision guide's cosine-only maximum-forest priority.

    ``EdgeScoreComponents.cosine`` is already min-max normalized and computed
    solely from endpoint node features.  Returning a clone prevents a caller
    from mutating the shared component cache while preserving deterministic
    canonical-endpoint tie handling in ``maximum_spanning_forest_indices``.
    """

    return components.cosine.clone()


def _incidence(unique_edges: Tensor, num_nodes: int) -> list[list[int]]:
    incident: list[list[int]] = [[] for _ in range(num_nodes)]
    for index, (source, destination) in enumerate(unique_edges.tolist()):
        incident[source].append(index)
        incident[destination].append(index)
    return incident


def repair_topology_mask(
    mask: tuple[bool, ...] | list[bool],
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    minimum_retention: float,
    maximum_retention: float,
) -> MaskRepairResult:
    """Enforce retention bounds and minimum degree one where originally possible."""

    if len(mask) != unique_edges.shape[0] or priority.numel() != unique_edges.shape[0]:
        raise ValueError("Mask, edges, and priorities must have equal lengths.")
    if not 0.0 < minimum_retention <= maximum_retention <= 1.0:
        raise ValueError("Retention bounds must satisfy 0 < minimum <= maximum <= 1.")
    values = [bool(value) for value in mask]
    repairs = 0
    minimum = retained_edge_count(len(values), minimum_retention)
    maximum = retained_edge_count(len(values), maximum_retention)
    incident = _incidence(unique_edges, num_nodes)

    ranked_high = sorted(
        range(len(values)),
        key=lambda index: (-float(priority[index]), index),
    )
    for index in ranked_high:
        if sum(values) >= minimum:
            break
        if not values[index]:
            values[index] = True
            repairs += 1

    degree = [0] * num_nodes
    for index, selected in enumerate(values):
        if selected:
            source, destination = unique_edges[index].tolist()
            degree[source] += 1
            degree[destination] += 1
    for node, edge_indices in enumerate(incident):
        if edge_indices and degree[node] == 0:
            index = min(
                edge_indices,
                key=lambda candidate: (-float(priority[candidate]), candidate),
            )
            if not values[index]:
                values[index] = True
                source, destination = unique_edges[index].tolist()
                degree[source] += 1
                degree[destination] += 1
                repairs += 1

    ranked_low = sorted(
        range(len(values)),
        key=lambda index: (float(priority[index]), index),
    )
    for index in ranked_low:
        if sum(values) <= maximum:
            break
        if not values[index]:
            continue
        source, destination = unique_edges[index].tolist()
        if degree[source] <= 1 or degree[destination] <= 1:
            continue
        values[index] = False
        degree[source] -= 1
        degree[destination] -= 1
        repairs += 1
    if sum(values) > maximum:
        raise ValueError("Maximum retention is incompatible with minimum-degree repair.")
    return MaskRepairResult(DirectMaskSpec(tuple(values)), repairs)


def random_topology_mask(
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    minimum_retention: float,
    maximum_retention: float,
    rng: random.Random,
) -> MaskRepairResult:
    retention = rng.uniform(minimum_retention, maximum_retention)
    keep = retained_edge_count(unique_edges.shape[0], retention)
    selected = set(rng.sample(range(unique_edges.shape[0]), keep))
    return repair_topology_mask(
        [index in selected for index in range(unique_edges.shape[0])],
        unique_edges,
        num_nodes,
        priority,
        minimum_retention,
        maximum_retention,
    )


def topology_aware_crossover_mutation(
    left: DirectMaskSpec,
    right: DirectMaskSpec,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    minimum_retention: float,
    maximum_retention: float,
    crossover_probability: float,
    swap_fraction: float,
    rng: random.Random,
) -> MaskRepairResult:
    """Uniformly cross masks, then perform score-guided retention-preserving swaps."""

    if len(left.mask) != len(right.mask):
        raise ValueError("Parent masks must have equal lengths.")
    if not 0.0 < swap_fraction <= 1.0:
        raise ValueError("swap_fraction must be in (0, 1].")
    if rng.random() < crossover_probability:
        values = [a if rng.random() < 0.5 else b for a, b in zip(left.mask, right.mask)]
    else:
        values = list(left.mask if rng.random() < 0.5 else right.mask)
    initial = repair_topology_mask(
        values,
        unique_edges,
        num_nodes,
        priority,
        minimum_retention,
        maximum_retention,
    )
    values = list(initial.specification.mask)
    repairs = initial.repairs
    swaps = max(1, round(len(values) * swap_fraction))
    degree = [0] * num_nodes
    for index, selected in enumerate(values):
        if selected:
            source, destination = unique_edges[index].tolist()
            degree[source] += 1
            degree[destination] += 1
    for _ in range(swaps):
        removable = []
        for index, selected in enumerate(values):
            if selected:
                source, destination = unique_edges[index].tolist()
                if degree[source] > 1 and degree[destination] > 1:
                    removable.append(index)
        addable = [index for index, selected in enumerate(values) if not selected]
        if not removable or not addable:
            break
        remove_pool = rng.sample(removable, min(8, len(removable)))
        add_pool = rng.sample(addable, min(8, len(addable)))
        remove_index = min(remove_pool, key=lambda index: (float(priority[index]), index))
        add_index = max(add_pool, key=lambda index: (float(priority[index]), -index))
        values[remove_index] = False
        values[add_index] = True
        for index, delta in ((remove_index, -1), (add_index, 1)):
            source, destination = unique_edges[index].tolist()
            degree[source] += delta
            degree[destination] += delta
    final = repair_topology_mask(
        values,
        unique_edges,
        num_nodes,
        priority,
        minimum_retention,
        maximum_retention,
    )
    return MaskRepairResult(final.specification, repairs + final.repairs)
