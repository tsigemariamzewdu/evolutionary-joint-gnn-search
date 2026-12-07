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


def preservation_priority(components: EdgeScoreComponents) -> Tensor:
    """Return an equal-weight, label-free priority for preserving observed edges."""

    return (components.cosine + components.jaccard + components.structural) / 3.0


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
