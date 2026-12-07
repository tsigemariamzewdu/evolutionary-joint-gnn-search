"""NSGA-II-style resource-aware joint search for Phase 7."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from torch import Tensor

from joint_gnn_search.models.architecture import iter_architecture_specs
from joint_gnn_search.search.architecture import crossover_and_mutate
from joint_gnn_search.search.joint import JointSpec, joint_signature
from joint_gnn_search.sparsification.topology_aware import (
    random_topology_mask,
    topology_aware_crossover_mutation,
)


Evaluator = Callable[[JointSpec], dict[str, Any]]


def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return whether left weakly improves every objective and strictly one."""

    left_values = tuple(float(value) for value in left["objectives"])
    right_values = tuple(float(value) for value in right["objectives"])
    return all(a <= b for a, b in zip(left_values, right_values)) and any(
        a < b for a, b in zip(left_values, right_values)
    )


def non_dominated_fronts(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    remaining = list(records)
    fronts = []
    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                dominates(other, candidate)
                for other in remaining
                if other is not candidate
            )
        ]
        fronts.append(front)
        identities = {id(candidate) for candidate in front}
        remaining = [candidate for candidate in remaining if id(candidate) not in identities]
    return fronts


def crowding_distances(front: list[dict[str, Any]]) -> dict[int, float]:
    distances = {id(candidate): 0.0 for candidate in front}
    if len(front) <= 2:
        return {id(candidate): float("inf") for candidate in front}
    dimensions = len(front[0]["objectives"])
    for dimension in range(dimensions):
        ordered = sorted(front, key=lambda item: item["objectives"][dimension])
        distances[id(ordered[0])] = distances[id(ordered[-1])] = float("inf")
        low = float(ordered[0]["objectives"][dimension])
        high = float(ordered[-1]["objectives"][dimension])
        if high == low:
            continue
        for index in range(1, len(ordered) - 1):
            previous = float(ordered[index - 1]["objectives"][dimension])
            following = float(ordered[index + 1]["objectives"][dimension])
            distances[id(ordered[index])] += (following - previous) / (high - low)
    return distances


def select_population(records: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    selected = []
    for front in non_dominated_fronts(records):
        if len(selected) + len(front) <= size:
            selected.extend(front)
            continue
        distances = crowding_distances(front)
        selected.extend(
            sorted(
                front,
                key=lambda item: (-distances[id(item)], item["encoding_signature"]),
            )[: size - len(selected)]
        )
        break
    return selected


def hypervolume_3d(
    records: list[dict[str, Any]], reference: tuple[float, float, float]
) -> float:
    """Compute exact dominated hypervolume for minimization in three dimensions."""

    points = [
        tuple(float(value) for value in record["objectives"])
        for record in records
        if all(float(value) < bound for value, bound in zip(record["objectives"], reference))
    ]
    if not points:
        return 0.0
    xs = sorted({point[0] for point in points} | {reference[0]})
    volume = 0.0
    for left, right in zip(xs, xs[1:]):
        active = [point for point in points if point[0] <= left]
        ys = sorted({point[1] for point in active} | {reference[1]})
        area = 0.0
        for low_y, high_y in zip(ys, ys[1:]):
            zs = [point[2] for point in active if point[1] <= low_y]
            if zs:
                area += (high_y - low_y) * max(0.0, reference[2] - min(zs))
        volume += (right - left) * area
    return volume


def compromise_score(
    record: dict[str, Any], reference: tuple[float, float, float]
) -> float:
    return sum(
        min(float(value) / bound, 1.0)
        for value, bound in zip(record["objectives"], reference)
    ) / 3.0


def _spec_from_record(record: dict[str, Any]) -> JointSpec:
    from joint_gnn_search.models.architecture import ArchitectureSpec
    from joint_gnn_search.sparsification.representations import DirectMaskSpec

    payload = record["specification"]
    return JointSpec(
        DirectMaskSpec(tuple(bool(value) for value in payload["graph_mask"])),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _evaluate(
    specification: JointSpec,
    evaluator: Evaluator,
    method: str,
    constraint: str,
    seed: int,
    generation: int,
    order: int,
) -> dict[str, Any]:
    record = dict(evaluator(specification))
    if len(record.get("objectives", [])) != 3:
        raise ValueError("Evaluator must return three minimization objectives.")
    record.update(
        {
            "method": method,
            "constraint": constraint,
            "search_seed": seed,
            "generation": generation,
            "evaluation_order": order,
            "specification": specification.to_dict(),
            "encoding_signature": joint_signature(specification.key),
        }
    )
    return record


def _rank_and_crowding(
    population: list[dict[str, Any]],
) -> tuple[dict[int, int], dict[int, float]]:
    ranks = {}
    distances = {}
    for rank, front in enumerate(non_dominated_fronts(population)):
        front_distances = crowding_distances(front)
        for candidate in front:
            ranks[id(candidate)] = rank
            distances[id(candidate)] = front_distances[id(candidate)]
    return ranks, distances


def _tournament(
    population: list[dict[str, Any]], rng: random.Random
) -> dict[str, Any]:
    ranks, distances = _rank_and_crowding(population)
    left, right = rng.sample(population, 2)
    return min(
        (left, right),
        key=lambda item: (
            ranks[id(item)],
            -distances[id(item)],
            item["encoding_signature"],
        ),
    )


@dataclass
class ResourceSearchOutcome:
    method: str
    constraint: str
    seed: int
    budget: int
    evaluations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    pareto_front: list[dict[str, Any]]
    selected_compromise: dict[str, Any]
    hypervolume: float
    duplicate_proposals: int
    cache_hits: int
    repaired_proposals: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "constraint": self.constraint,
            "seed": self.seed,
            "budget": self.budget,
            "evaluations": self.evaluations,
            "evaluations_completed": len(self.evaluations),
            "trace": self.trace,
            "pareto_front": [
                {
                    "encoding_signature": item["encoding_signature"],
                    "objectives": item["objectives"],
                }
                for item in self.pareto_front
            ],
            "selected_compromise": self.selected_compromise,
            "hypervolume": self.hypervolume,
            "duplicate_proposals": self.duplicate_proposals,
            "cache_hits": self.cache_hits,
            "repaired_proposals": self.repaired_proposals,
        }


def pareto_evolution(
    evaluator: Evaluator,
    constraint: str,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    minimum_retention: float,
    maximum_retention: float,
    reference: tuple[float, float, float],
    seed: int,
    budget: int = 60,
    population_size: int = 12,
    crossover_probability: float = 0.8,
    architecture_mutation_probability: float = 0.2,
    swap_fraction: float = 0.005,
) -> ResourceSearchOutcome:
    if not 2 <= population_size <= budget:
        raise ValueError("Require 2 <= population_size <= budget.")
    rng = random.Random(seed)
    architecture_space = list(iter_architecture_specs())
    evaluations = []
    population = []
    cache: dict[tuple[int, ...], dict[str, Any]] = {}
    duplicates = cache_hits = repairs = 0
    while len(population) < population_size:
        graph_result = random_topology_mask(
            unique_edges,
            num_nodes,
            priority,
            minimum_retention,
            maximum_retention,
            rng,
        )
        repairs += graph_result.repairs
        specification = JointSpec(graph_result.specification, rng.choice(architecture_space))
        if specification.key in cache:
            continue
        record = _evaluate(
            specification,
            evaluator,
            "pareto_evolution",
            constraint,
            seed,
            0,
            len(evaluations) + 1,
        )
        evaluations.append(record)
        population.append(record)
        cache[specification.key] = record
    trace = []
    generation = 0
    while True:
        front = non_dominated_fronts(evaluations)[0]
        trace.append(
            {
                "generation": generation,
                "evaluations_completed": len(evaluations),
                "population_size": len(population),
                "population_diversity": len({item["encoding_signature"] for item in population}),
                "pareto_front_size": len(front),
                "hypervolume": hypervolume_3d(front, reference),
                "front_signatures": [item["encoding_signature"] for item in front],
            }
        )
        if len(evaluations) >= budget:
            break
        offspring = []
        attempts = 0
        while len(offspring) < population_size and len(evaluations) < budget:
            attempts += 1
            left = _spec_from_record(_tournament(population, rng))
            right = _spec_from_record(_tournament(population, rng))
            graph_result = topology_aware_crossover_mutation(
                left.graph,
                right.graph,
                unique_edges,
                num_nodes,
                priority,
                minimum_retention,
                maximum_retention,
                crossover_probability,
                swap_fraction,
                rng,
            )
            architecture, architecture_repairs = crossover_and_mutate(
                left.architecture,
                right.architecture,
                rng,
                crossover_probability,
                architecture_mutation_probability,
            )
            repairs += graph_result.repairs + architecture_repairs
            child = JointSpec(graph_result.specification, architecture)
            if child.key in cache:
                duplicates += 1
                cache_hits += 1
                continue
            record = _evaluate(
                child,
                evaluator,
                "pareto_evolution",
                constraint,
                seed,
                generation + 1,
                len(evaluations) + 1,
            )
            evaluations.append(record)
            offspring.append(record)
            cache[child.key] = record
        population = select_population(population + offspring, population_size)
        generation += 1
    front = non_dominated_fronts(evaluations)[0]
    selected = min(front, key=lambda item: (compromise_score(item, reference), item["encoding_signature"]))
    return ResourceSearchOutcome(

        "pareto_evolution",
        constraint,
        seed,
        budget,
        evaluations,
        trace,
        front,
        selected,
        hypervolume_3d(front, reference),
        duplicates,
        cache_hits,
        repairs,
    )


def pareto_random_search(
    evaluator: Evaluator,
    constraint: str,
    unique_edges: Tensor,
    num_nodes: int,
    priority: Tensor,
    minimum_retention: float,
    maximum_retention: float,
    reference: tuple[float, float, float],
    seed: int,
    budget: int = 60,
) -> ResourceSearchOutcome:
    rng = random.Random(seed)
    architecture_space = list(iter_architecture_specs())
    evaluations = []
    keys = set()
    repairs = 0
    trace = []
    while len(evaluations) < budget:
        graph_result = random_topology_mask(
            unique_edges,
            num_nodes,
            priority,
            minimum_retention,
            maximum_retention,
            rng,
        )
        repairs += graph_result.repairs
        specification = JointSpec(graph_result.specification, rng.choice(architecture_space))
        if specification.key in keys:
            continue
        keys.add(specification.key)
        record = _evaluate(
            specification,
            evaluator,
            "pareto_random",
            constraint,
            seed,
            0,
            len(evaluations) + 1,
        )
        evaluations.append(record)
        front = non_dominated_fronts(evaluations)[0]
        trace.append(
            {
                "evaluations_completed": len(evaluations),
                "pareto_front_size": len(front),
                "hypervolume": hypervolume_3d(front, reference),
            }
        )
    front = non_dominated_fronts(evaluations)[0]
    selected = min(front, key=lambda item: (compromise_score(item, reference), item["encoding_signature"]))
    return ResourceSearchOutcome(
        "pareto_random",
        constraint,
        seed,
        budget,
        evaluations,
        trace,
        front,
        selected,
        hypervolume_3d(front, reference),
        0,
        0,
        repairs,
    )
