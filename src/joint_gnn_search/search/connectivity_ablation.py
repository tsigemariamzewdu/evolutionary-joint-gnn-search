"""Matched evolutionary search for the four-row connectivity ablation."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from torch import Tensor

from joint_gnn_search.models.architecture import ArchitectureSpec, iter_architecture_specs
from joint_gnn_search.search.architecture import crossover_and_mutate
from joint_gnn_search.search.joint import JointSpec
from joint_gnn_search.sparsification.edges import retained_edge_count
from joint_gnn_search.sparsification.representations import DirectMaskSpec
from joint_gnn_search.sparsification.topology_aware import (
    ConnectivityRepairPlan,
    build_connectivity_repair_plan,
    repair_connectivity_mask,
)

AblationCondition = Literal[
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
]
Evaluator = Callable[[JointSpec], dict[str, Any]]


def pack_mask(mask: tuple[bool, ...]) -> str:
    values = np.fromiter(mask, dtype=np.uint8, count=len(mask))
    return np.packbits(values, bitorder="little").tobytes().hex()


def unpack_mask(payload: str, length: int) -> tuple[bool, ...]:
    if length < 0:
        raise ValueError("length cannot be negative.")
    raw = bytes.fromhex(payload)
    values = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    if values.size < length:
        raise ValueError("Packed mask is shorter than the declared length.")
    return tuple(bool(value) for value in values[:length])


def _signature(specification: JointSpec) -> str:
    payload = (
        pack_mask(specification.graph.mask)
        + repr(specification.architecture.encode())
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _payload(specification: JointSpec) -> dict[str, Any]:
    return {
        "graph_mask_packed_hex": pack_mask(specification.graph.mask),
        "graph_mask_length": len(specification.graph.mask),
        "retained_edges": sum(specification.graph.mask),
        "architecture_encoding": list(specification.architecture.encode()),
        "architecture": specification.architecture.to_dict(),
    }


def _from_payload(payload: dict[str, Any]) -> JointSpec:
    return JointSpec(
        DirectMaskSpec(
            unpack_mask(
                payload["graph_mask_packed_hex"],
                int(payload["graph_mask_length"]),
            )
        ),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _exact_mask(edge_count: int, keep: int, rng: random.Random) -> DirectMaskSpec:
    selected = set(rng.sample(range(edge_count), keep))
    return DirectMaskSpec(tuple(index in selected for index in range(edge_count)))


def _repair_exact_randomly(
    mask: tuple[bool, ...],
    keep: int,
    rng: random.Random,
) -> DirectMaskSpec:
    values = list(mask)
    selected = [index for index, value in enumerate(values) if value]
    absent = [index for index, value in enumerate(values) if not value]
    if len(selected) > keep:
        for index in rng.sample(selected, len(selected) - keep):
            values[index] = False
    elif len(selected) < keep:
        for index in rng.sample(absent, keep - len(selected)):
            values[index] = True
    return DirectMaskSpec(tuple(values))


def _graph_specification(
    edge_count: int,
    target_edges: int,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    retention_ratio: float,
    repair_connectivity: bool,
    repair_plan: ConnectivityRepairPlan | None,
    rng: random.Random,
) -> tuple[DirectMaskSpec, int]:
    raw = _exact_mask(edge_count, target_edges, rng)
    if not repair_connectivity:
        return raw, 0
    repaired = repair_connectivity_mask(
        raw.mask,
        unique_edges,
        num_nodes,
        priority,
        retention_ratio,
        plan=repair_plan,
    )
    return repaired.specification, repaired.repairs


def _vary_graph(
    left: DirectMaskSpec,
    right: DirectMaskSpec,
    target_edges: int,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    retention_ratio: float,
    repair_connectivity: bool,
    repair_plan: ConnectivityRepairPlan | None,
    crossover_probability: float,
    mutation_probability: float,
    rng: random.Random,
) -> tuple[DirectMaskSpec, int]:
    if rng.random() < crossover_probability:
        values = [
            left_value if rng.random() < 0.5 else right_value
            for left_value, right_value in zip(left.mask, right.mask)
        ]
    else:
        values = list(left.mask if rng.random() < 0.5 else right.mask)
    mutated = False
    for index in range(len(values)):
        if rng.random() < mutation_probability:
            values[index] = not values[index]
            mutated = True
    if not mutated:
        index = rng.randrange(len(values))
        values[index] = not values[index]
    if repair_connectivity:
        repaired = repair_connectivity_mask(
            values,
            unique_edges,
            num_nodes,
            priority,
            retention_ratio,
            plan=repair_plan,
        )
        return repaired.specification, repaired.repairs
    repaired = _repair_exact_randomly(tuple(values), target_edges, rng)
    changed = sum(a != b for a, b in zip(values, repaired.mask))
    return repaired, changed


def _condition_controls(condition: AblationCondition) -> tuple[bool, bool, bool]:
    """Return vary_graph, vary_architecture, connectivity_repair."""

    controls = {
        "architecture_only": (False, True, False),
        "sparsification_only": (True, False, True),
        "joint_without_repair": (True, True, False),
        "full_repaired_joint": (True, True, True),
    }
    return controls[condition]


@dataclass
class ConnectivityAblationOutcome:
    condition: str
    seed: int
    budget: int
    retention_ratio: float
    evaluations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    best: dict[str, Any]
    duplicate_proposals: int
    repaired_bits: int

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "evaluations_completed": len(self.evaluations)}


def evolutionary_connectivity_ablation(
    evaluator: Evaluator,
    condition: AblationCondition,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    retention_ratio: float,
    fixed_architecture: ArchitectureSpec,
    seed: int,
    budget: int = 40,
    population_size: int = 10,
    elite_count: int = 2,
    tournament_size: int = 3,
    crossover_probability: float = 0.8,
    architecture_mutation_probability: float = 0.2,
    graph_mutation_probability: float = 0.01,
    allowed_architectures: tuple[ArchitectureSpec, ...] | None = None,
) -> ConnectivityAblationOutcome:
    """Run one exact-budget evolutionary ablation condition."""

    if not 0 < elite_count < population_size <= budget:
        raise ValueError("Require 0 < elite_count < population_size <= budget.")
    vary_graph, vary_architecture, connectivity_repair = _condition_controls(condition)
    edge_count = int(unique_edges.shape[0])
    target_edges = retained_edge_count(edge_count, retention_ratio)
    rng = random.Random(seed)
    architecture_space = list(
        iter_architecture_specs()
        if allowed_architectures is None
        else allowed_architectures
    )
    if not architecture_space:
        raise ValueError("At least one architecture must satisfy the search constraints.")
    allowed_encodings = {
        specification.encode() for specification in architecture_space
    }
    full_graph = DirectMaskSpec((True,) * edge_count)
    repair_plan = (
        build_connectivity_repair_plan(unique_edges, num_nodes, priority)
        if connectivity_repair
        else None
    )
    cache: set[str] = set()
    evaluations: list[dict[str, Any]] = []
    population: list[dict[str, Any]] = []
    duplicates = repaired_bits = 0

    def random_specification() -> JointSpec:
        nonlocal repaired_bits
        if vary_graph:
            graph, repairs = _graph_specification(
                edge_count,
                target_edges,
                unique_edges,
                num_nodes,
                priority,
                retention_ratio,
                connectivity_repair,
                repair_plan,
                rng,
            )
            repaired_bits += repairs
        else:
            graph = full_graph
        architecture = rng.choice(architecture_space) if vary_architecture else fixed_architecture
        return JointSpec(graph, architecture)

    def evaluate(specification: JointSpec, generation: int) -> dict[str, Any]:
        record = dict(evaluator(specification))
        if "fitness" not in record:
            raise ValueError("Evaluator must return numeric fitness.")
        record.update(
            {
                "condition": condition,
                "search_seed": seed,
                "generation": generation,
                "evaluation_order": len(evaluations) + 1,
                "encoding_signature": _signature(specification),
                "specification": _payload(specification),
            }
        )
        return record

    while len(population) < population_size:
        specification = random_specification()
        signature = _signature(specification)
        if signature in cache:
            continue
        record = evaluate(specification, 0)
        evaluations.append(record)
        population.append(record)
        cache.add(signature)

    trace = []
    generation = 0
    while True:
        best = min(evaluations, key=lambda item: item["fitness"])
        trace.append(
            {
                "generation": generation,
                "evaluations_completed": len(evaluations),
                "best_so_far_fitness": float(best["fitness"]),
                "best_so_far_signature": best["encoding_signature"],
            }
        )
        if len(evaluations) >= budget:
            break
        generation += 1
        ranked = sorted(population, key=lambda item: item["fitness"])
        next_population = ranked[:elite_count]
        while len(next_population) < population_size and len(evaluations) < budget:
            parents = []
            for _ in range(2):
                tournament = rng.sample(population, min(tournament_size, len(population)))
                parents.append(_from_payload(min(tournament, key=lambda item: item["fitness"])["specification"]))
            left, right = parents
            if vary_graph:
                graph, repairs = _vary_graph(
                    left.graph,
                    right.graph,
                    target_edges,
                    unique_edges,
                    num_nodes,
                    priority,
                    retention_ratio,
                    connectivity_repair,
                    repair_plan,
                    crossover_probability,
                    graph_mutation_probability,
                    rng,
                )
                repaired_bits += repairs
            else:
                graph = full_graph
            if vary_architecture:
                architecture, repairs = crossover_and_mutate(
                    left.architecture,
                    right.architecture,
                    rng,
                    crossover_probability,
                    architecture_mutation_probability,
                )
                repaired_bits += repairs
                if architecture.encode() not in allowed_encodings:
                    architecture = rng.choice(architecture_space)
                    repaired_bits += 1
            else:
                architecture = fixed_architecture
            child = JointSpec(graph, architecture)
            signature = _signature(child)
            if signature in cache:
                duplicates += 1
                continue
            record = evaluate(child, generation)
            evaluations.append(record)
            next_population.append(record)
            cache.add(signature)
        population = next_population

    best = min(evaluations, key=lambda item: item["fitness"])
    return ConnectivityAblationOutcome(
        condition=condition,
        seed=seed,
        budget=budget,
        retention_ratio=retention_ratio,
        evaluations=evaluations,
        trace=trace,
        best=best,
        duplicate_proposals=duplicates,
        repaired_bits=repaired_bits,
    )
