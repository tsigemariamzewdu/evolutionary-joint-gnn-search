"""Matched Phase 6 search over direct graph masks and GNN architectures."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal

from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    iter_architecture_specs,
)
from joint_gnn_search.search.architecture import crossover_and_mutate
from joint_gnn_search.search.graph import vary_direct
from joint_gnn_search.sparsification.representations import DirectMaskSpec, random_direct


SearchMode = Literal["joint", "graph_only", "architecture_only"]


@dataclass(frozen=True)
class JointSpec:
    """A direct input-edge mask paired with one valid neural architecture."""

    graph: DirectMaskSpec
    architecture: ArchitectureSpec

    @property
    def key(self) -> tuple[int, ...]:
        return (*self.graph.encoding, *self.architecture.encode())

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_mask": list(self.graph.encoding),
            "retained_genes": sum(self.graph.mask),
            "architecture": self.architecture.to_dict(),
            "architecture_encoding": list(self.architecture.encode()),
        }


Evaluator = Callable[[JointSpec], dict[str, Any]]


def baseline_architecture() -> ArchitectureSpec:
    return ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False)


def full_graph_spec(edge_count: int) -> DirectMaskSpec:
    if edge_count < 1:
        raise ValueError("edge_count must be positive.")
    return DirectMaskSpec((True,) * edge_count)


def joint_signature(key: tuple[int, ...] | list[int]) -> str:
    return hashlib.sha256(repr(tuple(key)).encode()).hexdigest()


@dataclass
class JointSearchOutcome:
    condition: str
    seed: int
    budget: int
    evaluations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    best: dict[str, Any]
    duplicate_proposals: int
    cache_hits: int
    repaired_proposals: int

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "evaluations_completed": len(self.evaluations)}


def _random_spec(
    mode: SearchMode,
    edge_count: int,
    rng: random.Random,
    fixed_graph: DirectMaskSpec | None,
    fixed_architecture: ArchitectureSpec | None,
    architecture_space: list[ArchitectureSpec],
) -> JointSpec:
    graph = (
        fixed_graph
        if mode == "architecture_only"
        else random_direct(edge_count, rng)
    )
    architecture = (
        fixed_architecture
        if mode == "graph_only"
        else rng.choice(architecture_space)
    )
    if graph is None or architecture is None:
        raise ValueError("The selected search mode requires a fixed component.")
    return JointSpec(graph, architecture)


def vary_joint(
    left: JointSpec,
    right: JointSpec,
    mode: SearchMode,
    rng: random.Random,
    crossover_probability: float,
    architecture_mutation_probability: float,
    direct_mutation_probability: float,
) -> tuple[JointSpec, int]:
    """Vary only the components authorized by an ablation condition."""

    graph = (
        left.graph
        if mode == "architecture_only"
        else vary_direct(
            left.graph,
            right.graph,
            rng,
            crossover_probability,
            direct_mutation_probability,
        )
    )
    if mode == "graph_only":
        architecture = left.architecture
        repairs = 0
    else:
        architecture, repairs = crossover_and_mutate(
            left.architecture,
            right.architecture,
            rng,
            crossover_probability,
            architecture_mutation_probability,
        )
    return JointSpec(graph, architecture), repairs


def _evaluate(
    specification: JointSpec,
    evaluator: Evaluator,
    condition: str,
    seed: int,
    generation: int,
    order: int,
    stage: str,
) -> dict[str, Any]:
    record = dict(evaluator(specification))
    if "fitness" not in record:
        raise ValueError("Evaluator must return numeric fitness.")
    record.update(
        {
            "condition": condition,
            "search_seed": seed,
            "generation": generation,
            "evaluation_order": order,
            "stage": stage,
            "specification": specification.to_dict(),
            "encoding_signature": joint_signature(specification.key),
        }
    )
    return record


def _tournament(
    population: list[dict[str, Any]], size: int, rng: random.Random
) -> dict[str, Any]:
    return min(
        rng.sample(population, min(size, len(population))),
        key=lambda item: item["fitness"],
    )


def _spec_from_record(record: dict[str, Any]) -> JointSpec:
    payload = record["specification"]
    return JointSpec(
        DirectMaskSpec(tuple(bool(value) for value in payload["graph_mask"])),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _trace(
    generation: int,
    evaluations: list[dict[str, Any]],
    population: list[dict[str, Any]],
    elite_count: int,
    stage: str,
) -> dict[str, Any]:
    ranked = sorted(population, key=lambda item: item["fitness"])
    best = min(evaluations, key=lambda item: item["fitness"])
    return {
        "generation": generation,
        "stage": stage,
        "evaluations_completed": len(evaluations),
        "population_size": len(population),
        "population_diversity": len(
            {item["encoding_signature"] for item in population}
        ),
        "population_signatures": [
            item["encoding_signature"] for item in population
        ],
        "elite_signatures": [
            item["encoding_signature"] for item in ranked[:elite_count]
        ],
        "best_so_far_fitness": float(best["fitness"]),
        "best_so_far_signature": best["encoding_signature"],
    }


def evolutionary_joint_search(
    evaluator: Evaluator,
    condition: str,
    mode: SearchMode,
    edge_count: int,
    seed: int,
    budget: int = 40,
    population_size: int = 10,
    elite_count: int = 2,
    tournament_size: int = 3,
    crossover_probability: float = 0.8,
    architecture_mutation_probability: float = 0.2,
    direct_mutation_probability: float = 0.01,
    fixed_graph: DirectMaskSpec | None = None,
    fixed_architecture: ArchitectureSpec | None = None,
    excluded_keys: set[tuple[int, ...]] | None = None,
    stage: str = "joint",
) -> JointSearchOutcome:
    """Run exact-budget evolution for a joint or frozen-component condition."""

    if not 0 < elite_count < population_size <= budget:
        raise ValueError("Require 0 < elite_count < population_size <= budget.")
    if mode == "graph_only" and fixed_architecture is None:
        raise ValueError("graph_only requires fixed_architecture.")
    if mode == "architecture_only" and fixed_graph is None:
        raise ValueError("architecture_only requires fixed_graph.")
    rng = random.Random(seed)
    architecture_space = list(iter_architecture_specs())
    excluded = excluded_keys or set()
    cache: dict[tuple[int, ...], dict[str, Any]] = {}
    evaluations: list[dict[str, Any]] = []
    population: list[dict[str, Any]] = []
    duplicates = cache_hits = repairs = 0
    while len(population) < population_size:
        specification = _random_spec(
            mode, edge_count, rng, fixed_graph, fixed_architecture, architecture_space
        )
        if specification.key in cache or specification.key in excluded:
            continue
        result = _evaluate(
            specification,
            evaluator,
            condition,
            seed,
            0,
            len(evaluations) + 1,
            stage,
        )
        evaluations.append(result)
        population.append(result)
        cache[specification.key] = result
    trace = [_trace(0, evaluations, population, elite_count, stage)]
    generation = 0
    while len(evaluations) < budget:
        generation += 1
        ranked = sorted(population, key=lambda item: item["fitness"])
        next_population = ranked[:elite_count]
        next_keys = {
            _spec_from_record(item).key for item in next_population
        }
        attempts = 0
        while len(next_population) < population_size and len(evaluations) < budget:
            attempts += 1
            left = _spec_from_record(_tournament(population, tournament_size, rng))
            right = _spec_from_record(_tournament(population, tournament_size, rng))
            child, child_repairs = vary_joint(
                left,
                right,
                mode,
                rng,
                crossover_probability,
                architecture_mutation_probability,
                direct_mutation_probability,
            )
            repairs += child_repairs
            if child.key in cache or child.key in next_keys or child.key in excluded:
                duplicates += 1
                cache_hits += int(child.key in cache)
                if attempts < 1000:
                    continue
                child = _random_spec(
                    mode,
                    edge_count,
                    rng,
                    fixed_graph,
                    fixed_architecture,
                    architecture_space,
                )
                attempts = 0
                if child.key in cache or child.key in excluded:
                    continue
            result = _evaluate(
                child,
                evaluator,
                condition,
                seed,
                generation,
                len(evaluations) + 1,
                stage,
            )
            evaluations.append(result)
            cache[child.key] = result
            next_population.append(result)
            next_keys.add(child.key)
        population = next_population
        trace.append(_trace(generation, evaluations, population, elite_count, stage))
    return JointSearchOutcome(
        condition,
        seed,
        budget,
        evaluations,
        trace,
        min(evaluations, key=lambda item: item["fitness"]),
        duplicates,
        cache_hits,
        repairs,
    )


def random_joint_search(
    evaluator: Evaluator,
    edge_count: int,
    seed: int,
    budget: int = 40,
) -> JointSearchOutcome:
    """Uniformly generate unique joint candidates under an exact budget."""

    if budget < 1:
        raise ValueError("budget must be positive.")
    rng = random.Random(seed)
    space = list(iter_architecture_specs())
    evaluations = []
    keys: set[tuple[int, ...]] = set()
    trace = []
    while len(evaluations) < budget:
        specification = JointSpec(
            random_direct(edge_count, rng), rng.choice(space)
        )
        if specification.key in keys:
            continue
        keys.add(specification.key)
        result = _evaluate(
            specification,
            evaluator,
            "joint_random",
            seed,
            0,
            len(evaluations) + 1,
            "joint",
        )
        evaluations.append(result)
        best = min(evaluations, key=lambda item: item["fitness"])
        trace.append(
            {
                "evaluations_completed": len(evaluations),
                "best_so_far_fitness": float(best["fitness"]),
                "best_so_far_signature": best["encoding_signature"],
            }
        )
    return JointSearchOutcome(
        "joint_random",
        seed,
        budget,
        evaluations,
        trace,
        min(evaluations, key=lambda item: item["fitness"]),
        0,
        0,
        0,
    )


def sequential_joint_search(
    evaluator: Evaluator,
    edge_count: int,
    seed: int,
    budget: int = 40,
    **options: Any,
) -> JointSearchOutcome:
    """Spend half the budget on graph search, then half on architecture search."""

    if budget % 2 or budget < 8:
        raise ValueError("Sequential budget must be even and at least 8.")
    half = budget // 2
    stage_population = min(int(options.pop("population_size", 10)), half)
    graph_stage = evolutionary_joint_search(
        evaluator,
        condition="sequential",
        mode="graph_only",
        edge_count=edge_count,
        seed=seed,
        budget=half,
        population_size=stage_population,
        fixed_architecture=baseline_architecture(),
        stage="graph",
        **options,
    )
    frozen_graph = _spec_from_record(graph_stage.best).graph
    excluded = {_spec_from_record(item).key for item in graph_stage.evaluations}
    architecture_stage = evolutionary_joint_search(
        evaluator,
        condition="sequential",
        mode="architecture_only",
        edge_count=edge_count,
        seed=seed + 100_000,
        budget=half,
        population_size=stage_population,
        fixed_graph=frozen_graph,
        excluded_keys=excluded,
        stage="architecture",
        **options,
    )
    for order, record in enumerate(architecture_stage.evaluations, half + 1):
        record["evaluation_order"] = order
        record["search_seed"] = seed
    for entry in architecture_stage.trace:
        entry["evaluations_completed"] += half
    return JointSearchOutcome(
        "sequential",
        seed,
        budget,
        graph_stage.evaluations + architecture_stage.evaluations,
        graph_stage.trace + architecture_stage.trace,
        architecture_stage.best,
        graph_stage.duplicate_proposals + architecture_stage.duplicate_proposals,
        graph_stage.cache_hits + architecture_stage.cache_hits,
        graph_stage.repaired_proposals + architecture_stage.repaired_proposals,
    )
