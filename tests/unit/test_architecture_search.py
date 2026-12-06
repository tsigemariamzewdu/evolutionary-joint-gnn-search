import random

from joint_gnn_search.models.architecture import ArchitectureSpec
from joint_gnn_search.search.architecture import (
    crossover_and_mutate,
    evolutionary_search,
    random_search,
    repair_encoding,
)


def _deterministic_evaluator(specification: ArchitectureSpec) -> dict[str, float]:
    encoding = specification.encode()
    return {"fitness": float(sum((index + 2) * value for index, value in enumerate(encoding)))}


def test_repair_produces_a_legal_deterministic_encoding() -> None:
    raw = (99, 8, -7, 6, 5, 9, -3, 4)

    first, first_repairs = repair_encoding(raw, random.Random(12))
    second, second_repairs = repair_encoding(raw, random.Random(12))

    assert first == second
    assert first_repairs == second_repairs
    assert ArchitectureSpec.decode(first.encode()) == first
    assert first_repairs > 0


def test_crossover_and_mutation_always_return_legal_child() -> None:
    left = ArchitectureSpec(("gcn", "sage"), 16, 0.0, False)
    right = ArchitectureSpec(("gat", "gcn", "sage", "gat"), 64, 0.5, True)

    for seed in range(50):
        child, _ = crossover_and_mutate(
            left,
            right,
            random.Random(seed),
            crossover_probability=0.8,
            mutation_probability=0.2,
        )
        assert ArchitectureSpec.decode(child.encode()) == child


def test_evolution_is_deterministic_budget_exact_and_preserves_elites() -> None:
    first = evolutionary_search(_deterministic_evaluator, seed=401, budget=40)
    second = evolutionary_search(_deterministic_evaluator, seed=401, budget=40)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 40
    assert len({tuple(record["encoding"]) for record in first.evaluations}) == 40
    for current, following in zip(first.trace, first.trace[1:]):
        next_population = {tuple(value) for value in following["population_encodings"]}
        assert all(tuple(elite) in next_population for elite in current["elite_encodings"])
    assert first.best["fitness"] == min(
        record["fitness"] for record in first.evaluations
    )


def test_random_search_is_uniform_without_replacement_and_budget_exact() -> None:
    first = random_search(_deterministic_evaluator, seed=401, budget=40)
    second = random_search(_deterministic_evaluator, seed=401, budget=40)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 40
    assert len({tuple(record["encoding"]) for record in first.evaluations}) == 40
    assert first.duplicate_proposals == 0
    assert first.cache_hits == 0
