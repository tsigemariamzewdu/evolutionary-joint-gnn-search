"""Cosine-forest, two-objective, and ACO-hybrid search for D-022."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from torch import Tensor

from joint_gnn_search.models.architecture import ArchitectureSpec, iter_architecture_specs
from joint_gnn_search.search.architecture import crossover_and_mutate
from joint_gnn_search.search.connectivity_ablation import pack_mask, unpack_mask
from joint_gnn_search.search.joint import JointSpec
from joint_gnn_search.search.resource_aware import (
    crowding_distances,
    non_dominated_fronts,
    select_population,
)
from joint_gnn_search.sparsification.edges import retained_edge_count
from joint_gnn_search.sparsification.representations import DirectMaskSpec
from joint_gnn_search.sparsification.topology_aware import (
    ConnectivityRepairPlan,
    build_connectivity_repair_plan,
    repair_connectivity_mask,
)


RevisionCondition = Literal[
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
]
Guidance = Literal["ga", "aco"]
Evaluator = Callable[[JointSpec], dict[str, Any]]


@dataclass(frozen=True)
class AcoParameters:
    evaporation: float = 0.2
    deposit: float = 1.0
    alpha: float = 1.0
    beta: float = 2.0
    resample_fraction: float = 0.1
    minimum_pheromone: float = 0.05
    maximum_pheromone: float = 10.0

    def __post_init__(self) -> None:
        if not 0.0 < self.evaporation < 1.0:
            raise ValueError("ACO evaporation must lie in (0, 1).")
        if self.deposit <= 0.0 or self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("ACO deposit must be positive and exponents nonnegative.")
        if not 0.0 < self.resample_fraction <= 1.0:
            raise ValueError("ACO resample_fraction must lie in (0, 1].")
        if not 0.0 < self.minimum_pheromone <= self.maximum_pheromone:
            raise ValueError("ACO pheromone bounds must be positive and ordered.")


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


def pareto_compromise(record: dict[str, Any], mac_reference: int) -> float:
    """Equal-weight D-022 compromise over validation error and guide MACs."""

    if mac_reference <= 0:
        raise ValueError("mac_reference must be positive.")
    validation_error, macs = (float(value) for value in record["objectives"])
    return 0.5 * validation_error + 0.5 * macs / mac_reference


def _rank_and_crowding(
    population: list[dict[str, Any]],
) -> tuple[dict[int, int], dict[int, float]]:
    ranks: dict[int, int] = {}
    distances: dict[int, float] = {}
    for rank, front in enumerate(non_dominated_fronts(population)):
        front_distances = crowding_distances(front)
        for candidate in front:
            ranks[id(candidate)] = rank
            distances[id(candidate)] = front_distances[id(candidate)]
    return ranks, distances


def _tournament(
    population: list[dict[str, Any]],
    size: int,
    rng: random.Random,
) -> dict[str, Any]:
    ranks, distances = _rank_and_crowding(population)
    competitors = rng.sample(population, min(size, len(population)))
    return min(
        competitors,
        key=lambda item: (
            ranks[id(item)],
            -distances[id(item)],
            item["encoding_signature"],
        ),
    )


def _condition_controls(condition: RevisionCondition) -> tuple[bool, bool, bool]:
    return {
        "architecture_only": (False, True, False),
        "sparsification_only": (True, False, True),
        "joint_without_repair": (True, True, False),
        "full_repaired_joint": (True, True, True),
    }[condition]


def _exact_random_mask(
    edge_count: int,
    target_edges: int,
    rng: random.Random,
) -> DirectMaskSpec:
    selected = set(rng.sample(range(edge_count), target_edges))
    return DirectMaskSpec(tuple(index in selected for index in range(edge_count)))


def _repair_randomly(
    mask: tuple[bool, ...] | list[bool],
    target_edges: int,
    rng: random.Random,
) -> tuple[DirectMaskSpec, int]:
    values = list(mask)
    selected = [index for index, value in enumerate(values) if value]
    absent = [index for index, value in enumerate(values) if not value]
    repairs = 0
    if len(selected) > target_edges:
        for index in rng.sample(selected, len(selected) - target_edges):
            values[index] = False
            repairs += 1
    elif len(selected) < target_edges:
        for index in rng.sample(absent, target_edges - len(selected)):
            values[index] = True
            repairs += 1
    return DirectMaskSpec(tuple(values)), repairs


def _weighted_choice(
    indices: list[int],
    count: int,
    weights: np.ndarray,
    rng: random.Random,
) -> list[int]:
    if count < 0 or count > len(indices):
        raise ValueError("Weighted sample count is outside the candidate range.")
    if count == 0:
        return []
    candidate_weights = np.asarray([weights[index] for index in indices], dtype=np.float64)
    candidate_weights = np.where(
        np.isfinite(candidate_weights) & (candidate_weights > 0.0),
        candidate_weights,
        0.0,
    )
    probability = None
    total = float(candidate_weights.sum())
    if total > 0.0:
        probability = candidate_weights / total
    generator = np.random.default_rng(rng.randrange(0, 2**63))
    positions = generator.choice(
        len(indices),
        size=count,
        replace=False,
        p=probability,
    )
    return [indices[int(position)] for position in np.atleast_1d(positions)]


class AcoPheromones:
    """Bounded pheromone state for non-backbone edge proposals."""

    def __init__(
        self,
        edge_count: int,
        cosine_priority: Tensor,
        forest_set: frozenset[int],
        parameters: AcoParameters,
    ) -> None:
        if cosine_priority.numel() != edge_count:
            raise ValueError("Cosine priority must contain one value per edge.")
        self.parameters = parameters
        self.forest_set = forest_set
        self.pheromone = np.ones(edge_count, dtype=np.float64)
        self.cosine = cosine_priority.detach().cpu().numpy().astype(np.float64)

    def proposal_weights(self) -> np.ndarray:
        heuristic = np.maximum(self.cosine, 0.0) + 1e-12
        return np.power(self.pheromone, self.parameters.alpha) * np.power(
            heuristic,
            self.parameters.beta,
        )

    def reinforce(
        self,
        population: list[dict[str, Any]],
        mac_reference: int,
    ) -> None:
        self.pheromone *= 1.0 - self.parameters.evaporation
        front = sorted(
            non_dominated_fronts(population)[0],
            key=lambda item: item["encoding_signature"],
        )
        if front:
            scale = self.parameters.deposit / len(front)
            for record in front:
                score = pareto_compromise(record, mac_reference)
                quality = 1.0 / (1.0 + max(score, 0.0))
                mask = unpack_mask(
                    record["specification"]["graph_mask_packed_hex"],
                    int(record["specification"]["graph_mask_length"]),
                )
                selected = [
                    index
                    for index, value in enumerate(mask)
                    if value and index not in self.forest_set
                ]
                self.pheromone[selected] += scale * quality
        np.clip(
            self.pheromone,
            self.parameters.minimum_pheromone,
            self.parameters.maximum_pheromone,
            out=self.pheromone,
        )

    def summary(self) -> dict[str, float | str]:
        return {
            "minimum": float(self.pheromone.min()),
            "maximum": float(self.pheromone.max()),
            "mean": float(self.pheromone.mean()),
            "sha256": hashlib.sha256(self.pheromone.tobytes()).hexdigest(),
        }


def _aco_initial_mask(
    edge_count: int,
    target_edges: int,
    plan: ConnectivityRepairPlan,
    aco: AcoPheromones,
    rng: random.Random,
) -> DirectMaskSpec:
    optional_count = target_edges - len(plan.forest)
    if optional_count < 0:
        raise ValueError("Target cannot contain the cosine spanning forest.")
    optional = [index for index in range(edge_count) if index not in plan.forest_set]
    selected = set(plan.forest)
    selected.update(
        _weighted_choice(optional, optional_count, aco.proposal_weights(), rng)
    )
    return DirectMaskSpec(tuple(index in selected for index in range(edge_count)))


def _aco_swaps(
    specification: DirectMaskSpec,
    plan: ConnectivityRepairPlan,
    aco: AcoPheromones,
    rng: random.Random,
) -> tuple[DirectMaskSpec, int]:
    values = list(specification.mask)
    selected = [
        index
        for index, value in enumerate(values)
        if value and index not in plan.forest_set
    ]
    absent = [
        index
        for index, value in enumerate(values)
        if not value and index not in plan.forest_set
    ]
    if not selected or not absent:
        return specification, 0
    count = min(
        len(selected),
        len(absent),
        max(1, round(len(selected) * aco.parameters.resample_fraction)),
    )
    proposal = aco.proposal_weights()
    removal = np.zeros_like(proposal)
    removal[selected] = 1.0 / np.maximum(proposal[selected], 1e-12)
    removed = _weighted_choice(selected, count, removal, rng)
    added = _weighted_choice(absent, count, proposal, rng)
    for index in removed:
        values[index] = False
    for index in added:
        values[index] = True
    return DirectMaskSpec(tuple(values)), 2 * count


@dataclass
class RevisionSearchOutcome:
    condition: str
    guidance: str
    seed: int
    budget: int
    retention_ratio: float
    evaluations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    pareto_front: list[dict[str, Any]]
    selected_compromise: dict[str, Any]
    backbone_edges: int
    duplicate_proposals: int
    repaired_bits: int
    aco_summary: dict[str, float | str] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "evaluations_completed": len(self.evaluations),
            "pareto_front": [
                {
                    "encoding_signature": item["encoding_signature"],
                    "objectives": item["objectives"],
                }
                for item in self.pareto_front
            ],
        }


def revision_pareto_search(
    evaluator: Evaluator,
    condition: RevisionCondition,
    guidance: Guidance,
    unique_edges: Tensor,
    num_nodes: int,
    cosine_priority: Tensor,
    retention_ratio: float,
    fixed_architecture: ArchitectureSpec,
    mac_reference: int,
    seed: int,
    budget: int = 40,
    population_size: int = 10,
    tournament_size: int = 3,
    crossover_probability: float = 0.8,
    architecture_mutation_probability: float = 0.2,
    graph_mutation_probability: float = 0.01,
    allowed_architectures: tuple[ArchitectureSpec, ...] | None = None,
    aco_parameters: AcoParameters | None = None,
) -> RevisionSearchOutcome:
    """Run the frozen two-objective search, optionally with ACO guidance."""

    if not 2 <= population_size <= budget:
        raise ValueError("Require 2 <= population_size <= budget.")
    if tournament_size < 2:
        raise ValueError("tournament_size must be at least two.")
    vary_graph, vary_architecture, repair_connectivity = _condition_controls(condition)
    if guidance == "aco" and (condition != "full_repaired_joint"):
        raise ValueError("ACO guidance is defined only for full repaired joint search.")
    edge_count = int(unique_edges.shape[0])
    target_edges = retained_edge_count(edge_count, retention_ratio)
    rng = random.Random(seed)
    architecture_space = list(
        iter_architecture_specs()
        if allowed_architectures is None
        else allowed_architectures
    )
    if not architecture_space:
        raise ValueError("At least one architecture must satisfy the MAC ceiling.")
    allowed_encodings = {item.encode() for item in architecture_space}
    full_graph = DirectMaskSpec((True,) * edge_count)
    plan = (
        build_connectivity_repair_plan(unique_edges, num_nodes, cosine_priority)
        if repair_connectivity
        else None
    )
    if plan is not None and target_edges < len(plan.forest):
        raise ValueError(
            "Requested retention cannot contain the cosine spanning forest; "
            f"minimum feasible ratio is {len(plan.forest) / edge_count:.6f}."
        )
    aco = None
    if guidance == "aco":
        if plan is None:
            raise RuntimeError("ACO requires a cosine-forest repair plan.")
        aco = AcoPheromones(
            edge_count,
            cosine_priority,
            plan.forest_set,
            aco_parameters or AcoParameters(),
        )

    evaluations: list[dict[str, Any]] = []
    population: list[dict[str, Any]] = []
    cache: set[str] = set()
    duplicates = repaired_bits = 0

    def new_graph() -> tuple[DirectMaskSpec, int]:
        if not vary_graph:
            return full_graph, 0
        if aco is not None:
            if plan is None:
                raise RuntimeError("ACO requires a repair plan.")
            return _aco_initial_mask(edge_count, target_edges, plan, aco, rng), 0
        raw = _exact_random_mask(edge_count, target_edges, rng)
        if plan is None:
            return raw, 0
        repaired = repair_connectivity_mask(
            raw.mask,
            unique_edges,
            num_nodes,
            cosine_priority,
            retention_ratio,
            plan=plan,
        )
        return repaired.specification, repaired.repairs

    def vary_graph_specification(
        left: DirectMaskSpec,
        right: DirectMaskSpec,
    ) -> tuple[DirectMaskSpec, int]:
        values = list(left.mask if rng.random() >= crossover_probability else ())
        if not values:
            values = [
                left_value if rng.random() < 0.5 else right_value
                for left_value, right_value in zip(left.mask, right.mask)
            ]
        mutated = False
        for index in range(len(values)):
            if rng.random() < graph_mutation_probability:
                values[index] = not values[index]
                mutated = True
        if values and not mutated:
            index = rng.randrange(len(values))
            values[index] = not values[index]
        if plan is None:
            specification, repairs = _repair_randomly(values, target_edges, rng)
        else:
            repaired = repair_connectivity_mask(
                values,
                unique_edges,
                num_nodes,
                cosine_priority,
                retention_ratio,
                plan=plan,
            )
            specification, repairs = repaired.specification, repaired.repairs
        if aco is not None:
            if plan is None:
                raise RuntimeError("ACO requires a repair plan.")
            specification, guided_repairs = _aco_swaps(specification, plan, aco, rng)
            repairs += guided_repairs
        return specification, repairs

    def evaluate(specification: JointSpec, generation: int) -> dict[str, Any]:
        record = dict(evaluator(specification))
        objectives = record.get("objectives")
        if not isinstance(objectives, list) or len(objectives) != 2:
            raise ValueError("Evaluator must return two minimization objectives.")
        record.update(
            {
                "condition": condition,
                "guidance": guidance,
                "search_seed": seed,
                "generation": generation,
                "evaluation_order": len(evaluations) + 1,
                "encoding_signature": _signature(specification),
                "specification": _payload(specification),
                "compromise_score": pareto_compromise(record, mac_reference),
            }
        )
        return record

    while len(population) < population_size:
        graph, repairs = new_graph()
        repaired_bits += repairs
        architecture = rng.choice(architecture_space) if vary_architecture else fixed_architecture
        specification = JointSpec(graph, architecture)
        signature = _signature(specification)
        if signature in cache:
            duplicates += 1
            continue
        record = evaluate(specification, 0)
        evaluations.append(record)
        population.append(record)
        cache.add(signature)

    if aco is not None:
        aco.reinforce(population, mac_reference)
    trace: list[dict[str, Any]] = []
    generation = 0
    while True:
        front = non_dominated_fronts(evaluations)[0]
        selected = min(
            front,
            key=lambda item: (
                pareto_compromise(item, mac_reference),
                item["encoding_signature"],
            ),
        )
        trace.append(
            {
                "generation": generation,
                "evaluations_completed": len(evaluations),
                "pareto_front_size": len(front),
                "selected_so_far_signature": selected["encoding_signature"],
                "selected_so_far_compromise": pareto_compromise(
                    selected,
                    mac_reference,
                ),
                "best_validation_accuracy": max(
                    float(item.get("validation_accuracy", 0.0)) for item in evaluations
                ),
                "minimum_guide_macs": min(
                    float(item["objectives"][1]) for item in evaluations
                ),
                "aco": aco.summary() if aco is not None else None,
            }
        )
        if len(evaluations) >= budget:
            break
        generation += 1
        offspring: list[dict[str, Any]] = []
        while len(offspring) < population_size and len(evaluations) < budget:
            left = _from_payload(
                _tournament(population, tournament_size, rng)["specification"]
            )
            right = _from_payload(
                _tournament(population, tournament_size, rng)["specification"]
            )
            if vary_graph:
                graph, repairs = vary_graph_specification(left.graph, right.graph)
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
            specification = JointSpec(graph, architecture)
            signature = _signature(specification)
            if signature in cache:
                duplicates += 1
                continue
            record = evaluate(specification, generation)
            evaluations.append(record)
            offspring.append(record)
            cache.add(signature)
        population = select_population(population + offspring, population_size)
        if aco is not None:
            aco.reinforce(population, mac_reference)

    front = non_dominated_fronts(evaluations)[0]
    selected = min(
        front,
        key=lambda item: (
            pareto_compromise(item, mac_reference),
            item["encoding_signature"],
        ),
    )
    return RevisionSearchOutcome(
        condition=condition,
        guidance=guidance,
        seed=seed,
        budget=budget,
        retention_ratio=retention_ratio,
        evaluations=evaluations,
        trace=trace,
        pareto_front=front,
        selected_compromise=selected,
        backbone_edges=len(plan.forest) if plan is not None else 0,
        duplicate_proposals=duplicates,
        repaired_bits=repaired_bits,
        aco_summary=aco.summary() if aco is not None else None,
    )
