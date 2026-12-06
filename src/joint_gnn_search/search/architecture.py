"""Matched budget search over the frozen Phase 3 architecture grammar."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    DROPOUTS,
    ENCODING_LENGTH,
    HIDDEN_CHANNELS,
    MAX_DEPTH,
    MIN_DEPTH,
    OPERATORS,
    iter_architecture_specs,
)


Evaluator = Callable[[ArchitectureSpec], dict[str, Any]]


@dataclass
class SearchOutcome:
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
            "method": self.method,
            "seed": self.seed,
            "budget": self.budget,
            "evaluations_completed": len(self.evaluations),
            "evaluations": self.evaluations,
            "trace": self.trace,
            "best": self.best,
            "duplicate_proposals": self.duplicate_proposals,
            "cache_hits": self.cache_hits,
            "repaired_proposals": self.repaired_proposals,
        }


def repair_encoding(
    raw_encoding: tuple[int, ...], rng: random.Random
) -> tuple[ArchitectureSpec, int]:
    """Deterministically repair an arbitrary fixed-length integer encoding."""

    values = list(raw_encoding[:ENCODING_LENGTH])
    repairs = max(0, len(raw_encoding) - ENCODING_LENGTH)
    while len(values) < ENCODING_LENGTH:
        values.append(-1)
        repairs += 1

    if values[0] not in range(MIN_DEPTH, MAX_DEPTH + 1):
        values[0] = rng.randint(MIN_DEPTH, MAX_DEPTH)
        repairs += 1
    depth = values[0]
    for index in range(1, 5):
        if index <= depth:
            if values[index] not in range(len(OPERATORS)):
                values[index] = rng.randrange(len(OPERATORS))
                repairs += 1
        elif values[index] != -1:
            values[index] = -1
            repairs += 1
    if values[5] not in range(len(HIDDEN_CHANNELS)):
        values[5] = rng.randrange(len(HIDDEN_CHANNELS))
        repairs += 1
    if values[6] not in range(len(DROPOUTS)):
        values[6] = rng.randrange(len(DROPOUTS))
        repairs += 1
    if values[7] not in (0, 1):
        values[7] = rng.randrange(2)
        repairs += 1
    if depth == 2 and values[7] != 0:
        values[7] = 0
        repairs += 1
    return ArchitectureSpec.decode(tuple(values)), repairs


def crossover_and_mutate(
    left: ArchitectureSpec,
    right: ArchitectureSpec,
    rng: random.Random,
    crossover_probability: float,
    mutation_probability: float,
) -> tuple[ArchitectureSpec, int]:
    """Create a valid child by uniform crossover, mutation, and repair."""

    left_encoding = left.encode()
    right_encoding = right.encode()
    if rng.random() < crossover_probability:
        raw = tuple(
            left_value if rng.random() < 0.5 else right_value
            for left_value, right_value in zip(left_encoding, right_encoding)
        )
    else:
        raw = left_encoding if rng.random() < 0.5 else right_encoding

    values = list(raw)
    mutated_positions = [
        index for index in range(ENCODING_LENGTH) if rng.random() < mutation_probability
    ]
    if not mutated_positions:
        mutated_positions = [rng.randrange(ENCODING_LENGTH)]
    for index in mutated_positions:
        if index == 0:
            values[index] = rng.randint(MIN_DEPTH, MAX_DEPTH)
        elif 1 <= index <= 4:
            values[index] = rng.randrange(-1, len(OPERATORS))
        elif index == 5:
            values[index] = rng.randrange(len(HIDDEN_CHANNELS))
        elif index == 6:
            values[index] = rng.randrange(len(DROPOUTS))
        else:
            values[index] = rng.randrange(2)
    child, repairs = repair_encoding(tuple(values), rng)
    if child in (left, right):
        forced = list(child.encode())
        operator_position = 1 + rng.randrange(child.depth)
        forced[operator_position] = (forced[operator_position] + 1) % len(OPERATORS)
        child, forced_repairs = repair_encoding(tuple(forced), rng)
        repairs += forced_repairs
    return child, repairs


def _evaluate(
    specification: ArchitectureSpec,
    evaluator: Evaluator,
    method: str,
    search_seed: int,
    generation: int,
    order: int,
) -> dict[str, Any]:
    payload = dict(evaluator(specification))
    if "fitness" not in payload:
        raise ValueError("Evaluator must return a numeric 'fitness'.")
    payload.update(
        {
            "method": method,
            "search_seed": search_seed,
            "generation": generation,
            "evaluation_order": order,
            "specification": specification.to_dict(),
            "encoding": specification.encode(),
        }
    )
    return payload


def _trace_entry(
    generation: int,
    evaluations: list[dict[str, Any]],
    population: list[dict[str, Any]],
    elite_count: int,
) -> dict[str, Any]:
    ranked = sorted(population, key=lambda candidate: candidate["fitness"])
    best = min(evaluations, key=lambda candidate: candidate["fitness"])
    encodings = [tuple(candidate["encoding"]) for candidate in population]
    return {
        "generation": generation,
        "evaluations_completed": len(evaluations),
        "population_size": len(population),
        "population_diversity": len(set(encodings)),
        "population_encodings": encodings,
        "elite_encodings": [candidate["encoding"] for candidate in ranked[:elite_count]],
        "generation_best_fitness": float(ranked[0]["fitness"]),
        "best_so_far_fitness": float(best["fitness"]),
        "best_so_far_encoding": best["encoding"],
    }


def _tournament(
    population: list[dict[str, Any]], tournament_size: int, rng: random.Random
) -> dict[str, Any]:
    competitors = rng.sample(population, k=min(tournament_size, len(population)))
    return min(competitors, key=lambda candidate: candidate["fitness"])


def evolutionary_search(
    evaluator: Evaluator,
    seed: int,
    budget: int = 40,
    population_size: int = 10,
    elite_count: int = 2,
    tournament_size: int = 3,
    crossover_probability: float = 0.8,
    mutation_probability: float = 0.2,
) -> SearchOutcome:
    """Run budget-exact evolution with duplicate rejection and elitism."""

    if not 0 < elite_count < population_size <= budget:
        raise ValueError("Require 0 < elite_count < population_size <= budget.")
    rng = random.Random(seed)
    space = list(iter_architecture_specs())
    cache: dict[tuple[int, ...], dict[str, Any]] = {}
    evaluations: list[dict[str, Any]] = []
    duplicate_proposals = 0
    cache_hits = 0
    repaired_proposals = 0

    initial_specs = rng.sample(space, population_size)
    population = []
    for specification in initial_specs:
        result = _evaluate(
            specification,
            evaluator,
            "evolution",
            seed,
            generation=0,
            order=len(evaluations) + 1,
        )
        evaluations.append(result)
        cache[specification.encode()] = result
        population.append(result)
    trace = [_trace_entry(0, evaluations, population, elite_count)]

    generation = 0
    while len(evaluations) < budget:
        generation += 1
        ranked = sorted(population, key=lambda candidate: candidate["fitness"])
        next_population = ranked[:elite_count]
        next_encodings = {tuple(candidate["encoding"]) for candidate in next_population}
        attempts = 0
        while len(next_population) < population_size and len(evaluations) < budget:
            attempts += 1
            left = _tournament(population, tournament_size, rng)
            right = _tournament(population, tournament_size, rng)
            child, repairs = crossover_and_mutate(
                ArchitectureSpec.decode(tuple(left["encoding"])),
                ArchitectureSpec.decode(tuple(right["encoding"])),
                rng,
                crossover_probability,
                mutation_probability,
            )
            repaired_proposals += repairs
            encoding = child.encode()
            if encoding in cache or encoding in next_encodings:
                duplicate_proposals += 1
                if encoding in cache:
                    cache_hits += 1
                if attempts < 1000:
                    continue
            if attempts >= 1000:
                remaining = [spec for spec in space if spec.encode() not in cache]
                if not remaining:
                    raise RuntimeError("Architecture space exhausted before the budget.")
                child = rng.choice(remaining)
                encoding = child.encode()
                attempts = 0
            result = _evaluate(
                child,
                evaluator,
                "evolution",
                seed,
                generation=generation,
                order=len(evaluations) + 1,
            )
            evaluations.append(result)
            cache[encoding] = result
            next_population.append(result)
            next_encodings.add(encoding)
        population = next_population
        trace.append(_trace_entry(generation, evaluations, population, elite_count))

    best = min(evaluations, key=lambda candidate: candidate["fitness"])
    return SearchOutcome(
        method="evolution",
        seed=seed,
        budget=budget,
        evaluations=evaluations,
        trace=trace,
        best=best,
        duplicate_proposals=duplicate_proposals,
        cache_hits=cache_hits,
        repaired_proposals=repaired_proposals,
    )


def random_search(
    evaluator: Evaluator,
    seed: int,
    budget: int = 40,
) -> SearchOutcome:
    """Uniformly sample a budget-exact set without replacement."""

    space = list(iter_architecture_specs())
    if not 0 < budget <= len(space):
        raise ValueError("budget must be within the architecture-space size.")
    rng = random.Random(seed)
    evaluations = []
    trace = []
    for specification in rng.sample(space, budget):
        result = _evaluate(
            specification,
            evaluator,
            "random",
            seed,
            generation=0,
            order=len(evaluations) + 1,
        )
        evaluations.append(result)
        best = min(evaluations, key=lambda candidate: candidate["fitness"])
        trace.append(
            {
                "evaluation_order": len(evaluations),
                "evaluations_completed": len(evaluations),
                "best_so_far_fitness": float(best["fitness"]),
                "best_so_far_encoding": best["encoding"],
            }
        )
    best = min(evaluations, key=lambda candidate: candidate["fitness"])
    return SearchOutcome(
        method="random",
        seed=seed,
        budget=budget,
        evaluations=evaluations,
        trace=trace,
        best=best,
        duplicate_proposals=0,
        cache_hits=0,
        repaired_proposals=0,
    )
