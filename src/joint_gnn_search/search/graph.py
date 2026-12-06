"""Budget-matched Phase 5 search over graph representations."""

from __future__ import annotations

import random
import hashlib
from dataclasses import dataclass
from typing import Any, Callable

from joint_gnn_search.sparsification.representations import (
    CompactGraphSpec,
    DirectMaskSpec,
    random_compact,
    random_direct,
    repair_compact,
)

GraphSpec = DirectMaskSpec | CompactGraphSpec
Evaluator = Callable[[GraphSpec], dict[str, Any]]


def spec_key(specification: GraphSpec) -> tuple[int, ...]:
    return specification.encoding


def spec_payload(specification: GraphSpec) -> dict[str, Any]:
    if isinstance(specification, DirectMaskSpec):
        return {
            "representation": "direct",
            "mask": list(specification.encoding),
            "retained_genes": sum(specification.mask),
        }
    return {
        "representation": "compact",
        "weights": list(specification.weights),
        "retention_ratio": specification.retention_ratio,
        "encoding": list(specification.encoding),
    }


def encoding_signature(encoding: list[int] | tuple[int, ...]) -> str:
    payload = bytes(encoding) if all(0 <= value <= 255 for value in encoding) else repr(tuple(encoding)).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass
class GraphSearchOutcome:
    representation: str
    method: str
    seed: int
    budget: int
    evaluations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    best: dict[str, Any]
    duplicate_proposals: int
    cache_hits: int
    repaired_proposals: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "evaluations_completed": len(self.evaluations),
        }


def _random_spec(representation: str, edge_count: int, rng: random.Random) -> GraphSpec:
    if representation == "direct":
        return random_direct(edge_count, rng)
    if representation == "compact":
        return random_compact(rng)
    raise ValueError(f"Unknown graph representation: {representation}")


def vary_direct(
    left: DirectMaskSpec,
    right: DirectMaskSpec,
    rng: random.Random,
    crossover_probability: float,
    mutation_probability: float,
) -> DirectMaskSpec:
    if len(left.mask) != len(right.mask):
        raise ValueError("Direct-mask parents must have equal lengths.")
    if rng.random() < crossover_probability:
        values = [a if rng.random() < 0.5 else b for a, b in zip(left.mask, right.mask)]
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
    if not any(values):
        values[rng.randrange(len(values))] = True
    return DirectMaskSpec(tuple(values))


def vary_compact(
    left: CompactGraphSpec,
    right: CompactGraphSpec,
    rng: random.Random,
    crossover_probability: float,
    mutation_probability: float,
) -> tuple[CompactGraphSpec, int]:
    left_values = [*left.weights, left.retention_ratio]
    right_values = [*right.weights, right.retention_ratio]
    if rng.random() < crossover_probability:
        values = [a if rng.random() < 0.5 else b for a, b in zip(left_values, right_values)]
    else:
        values = list(left_values if rng.random() < 0.5 else right_values)
    positions = [index for index in range(4) if rng.random() < mutation_probability]
    if not positions:
        positions = [rng.randrange(4)]
    for index in positions:
        values[index] += rng.gauss(0.0, 0.15 if index < 3 else 0.1)
    return repair_compact(values[:3], values[3])


def _evaluate(
    specification: GraphSpec,
    evaluator: Evaluator,
    representation: str,
    method: str,
    seed: int,
    generation: int,
    order: int,
) -> dict[str, Any]:
    record = dict(evaluator(specification))
    if "fitness" not in record:
        raise ValueError("Evaluator must return numeric fitness.")
    record.update(
        {
            "representation": representation,
            "method": method,
            "search_seed": seed,
            "generation": generation,
            "evaluation_order": order,
            "specification": spec_payload(specification),
            "encoding": list(spec_key(specification)),
        }
    )
    return record


def _tournament(population: list[dict[str, Any]], size: int, rng: random.Random) -> dict[str, Any]:
    return min(rng.sample(population, min(size, len(population))), key=lambda item: item["fitness"])


def _trace(generation: int, evaluations: list[dict[str, Any]], population: list[dict[str, Any]], elites: int) -> dict[str, Any]:
    ranked = sorted(population, key=lambda item: item["fitness"])
    best = min(evaluations, key=lambda item: item["fitness"])
    keys = [tuple(item["encoding"]) for item in population]
    return {
        "generation": generation,
        "evaluations_completed": len(evaluations),
        "population_size": len(population),
        "population_diversity": len(set(keys)),
        "population_signatures": [encoding_signature(item["encoding"]) for item in population],
        "elite_signatures": [encoding_signature(item["encoding"]) for item in ranked[:elites]],
        "best_so_far_fitness": float(best["fitness"]),
        "best_so_far_signature": encoding_signature(best["encoding"]),
    }


def evolutionary_graph_search(
    evaluator: Evaluator,
    representation: str,
    edge_count: int,
    seed: int,
    budget: int = 40,
    population_size: int = 10,
    elite_count: int = 2,
    tournament_size: int = 3,
    crossover_probability: float = 0.8,
    mutation_probability: float = 0.2,
    direct_mutation_probability: float = 0.01,
) -> GraphSearchOutcome:
    if not 0 < elite_count < population_size <= budget:
        raise ValueError("Require 0 < elite_count < population_size <= budget.")
    rng = random.Random(seed)
    evaluations: list[dict[str, Any]] = []
    cache: dict[tuple[int, ...], dict[str, Any]] = {}
    duplicate_proposals = cache_hits = repaired_proposals = 0
    population: list[dict[str, Any]] = []
    while len(population) < population_size:
        spec = _random_spec(representation, edge_count, rng)
        key = spec_key(spec)
        if key in cache:
            continue
        result = _evaluate(spec, evaluator, representation, "evolution", seed, 0, len(evaluations) + 1)
        evaluations.append(result)
        population.append(result)
        cache[key] = result
    trace = [_trace(0, evaluations, population, elite_count)]
    generation = 0
    while len(evaluations) < budget:
        generation += 1
        ranked = sorted(population, key=lambda item: item["fitness"])
        next_population = ranked[:elite_count]
        next_keys = {tuple(item["encoding"]) for item in next_population}
        attempts = 0
        while len(next_population) < population_size and len(evaluations) < budget:
            attempts += 1
            left_record = _tournament(population, tournament_size, rng)
            right_record = _tournament(population, tournament_size, rng)
            if representation == "direct":
                left = DirectMaskSpec(tuple(bool(v) for v in left_record["encoding"]))
                right = DirectMaskSpec(tuple(bool(v) for v in right_record["encoding"]))
                child: GraphSpec = vary_direct(left, right, rng, crossover_probability, direct_mutation_probability)
            else:
                left_payload, right_payload = left_record["specification"], right_record["specification"]
                left = CompactGraphSpec(*left_payload["weights"], left_payload["retention_ratio"])
                right = CompactGraphSpec(*right_payload["weights"], right_payload["retention_ratio"])
                child, repairs = vary_compact(left, right, rng, crossover_probability, mutation_probability)
                repaired_proposals += repairs
            key = spec_key(child)
            if key in cache or key in next_keys:
                duplicate_proposals += 1
                cache_hits += int(key in cache)
                if attempts < 1000:
                    continue
                child = _random_spec(representation, edge_count, rng)
                key = spec_key(child)
                attempts = 0
                if key in cache:
                    continue
            result = _evaluate(child, evaluator, representation, "evolution", seed, generation, len(evaluations) + 1)
            evaluations.append(result)
            cache[key] = result
            next_population.append(result)
            next_keys.add(key)
        population = next_population
        trace.append(_trace(generation, evaluations, population, elite_count))
    best = min(evaluations, key=lambda item: item["fitness"])
    return GraphSearchOutcome(representation, "evolution", seed, budget, evaluations, trace, best, duplicate_proposals, cache_hits, repaired_proposals)


def random_graph_search(
    evaluator: Evaluator, representation: str, edge_count: int, seed: int, budget: int = 40
) -> GraphSearchOutcome:
    if budget < 1:
        raise ValueError("budget must be positive.")
    rng = random.Random(seed)
    evaluations: list[dict[str, Any]] = []
    keys: set[tuple[int, ...]] = set()
    trace = []
    while len(evaluations) < budget:
        specification = _random_spec(representation, edge_count, rng)
        key = spec_key(specification)
        if key in keys:
            continue
        keys.add(key)
        result = _evaluate(specification, evaluator, representation, "random", seed, 0, len(evaluations) + 1)
        evaluations.append(result)
        best = min(evaluations, key=lambda item: item["fitness"])
        trace.append({"evaluations_completed": len(evaluations), "best_so_far_fitness": float(best["fitness"]), "best_so_far_signature": encoding_signature(best["encoding"])})
    return GraphSearchOutcome(representation, "random", seed, budget, evaluations, trace, min(evaluations, key=lambda item: item["fitness"]), 0, 0, 0)
