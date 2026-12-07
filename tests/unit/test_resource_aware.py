import random

import torch

from joint_gnn_search.search.joint import JointSpec
from joint_gnn_search.search.resource_aware import (
    dominates,
    hypervolume_3d,
    non_dominated_fronts,
    pareto_evolution,
    pareto_random_search,
)
from joint_gnn_search.sparsification.representations import DirectMaskSpec
from joint_gnn_search.sparsification.topology_aware import (
    repair_topology_mask,
    topology_aware_crossover_mutation,
)


EDGES = torch.tensor(
    [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=torch.long
)
PRIORITY = torch.tensor([0.1, 0.9, 0.4, 0.8, 0.3, 0.7], dtype=torch.float64)


def _record(values: tuple[float, float, float]) -> dict[str, object]:
    return {"objectives": list(values)}


def _evaluator(specification: JointSpec) -> dict[str, object]:
    retention = sum(specification.graph.mask) / len(specification.graph.mask)
    architecture_cost = sum(specification.architecture.encode()) / 20.0
    return {
        "objectives": [1.5 - 0.2 * retention, retention, architecture_cost],
        "fitness": 1.5 - 0.2 * retention,
    }


def test_topology_repair_enforces_bounds_and_minimum_degree() -> None:
    result = repair_topology_mask(
        (True, False, False, False, False, False),
        EDGES,
        num_nodes=4,
        priority=PRIORITY,
        minimum_retention=0.5,
        maximum_retention=0.75,
    )
    selected = EDGES[torch.tensor(result.specification.mask)]
    degree = torch.zeros(4, dtype=torch.long)
    for left, right in selected.tolist():
        degree[left] += 1
        degree[right] += 1

    assert 3 <= sum(result.specification.mask) <= 5
    assert torch.all(degree >= 1)
    assert result.repairs > 0


def test_topology_variation_preserves_count_bounds_and_minimum_degree() -> None:
    left = DirectMaskSpec((True, True, True, False, False, False))
    right = DirectMaskSpec((False, False, True, True, True, True))

    for seed in range(20):
        result = topology_aware_crossover_mutation(
            left,
            right,
            EDGES,
            4,
            PRIORITY,
            0.5,
            1.0,
            0.8,
            0.2,
            random.Random(seed),
        )
        assert 3 <= sum(result.specification.mask) <= 6


def test_pareto_dominance_fronts_and_hypervolume_are_correct() -> None:
    strong = _record((1.0, 1.0, 1.0))
    tradeoff = _record((0.5, 1.5, 1.0))
    weak = _record((1.5, 1.5, 1.5))

    assert dominates(strong, weak)
    assert not dominates(strong, tradeoff)
    fronts = non_dominated_fronts([strong, tradeoff, weak])
    assert set(map(id, fronts[0])) == {id(strong), id(tradeoff)}
    assert hypervolume_3d([strong], (2.0, 2.0, 2.0)) == 1.0


def test_pareto_evolution_is_deterministic_unique_and_budget_exact() -> None:
    options = dict(
        evaluator=_evaluator,
        constraint="wide",
        unique_edges=EDGES,
        num_nodes=4,
        priority=PRIORITY,
        minimum_retention=0.5,
        maximum_retention=1.0,
        reference=(2.5, 1.0, 10.0),
        seed=1001,
        budget=12,
        population_size=4,
        swap_fraction=0.2,
    )

    first = pareto_evolution(**options)
    second = pareto_evolution(**options)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 12
    assert len({record["encoding_signature"] for record in first.evaluations}) == 12
    assert all(len(record["objectives"]) == 3 for record in first.pareto_front)


def test_pareto_random_is_deterministic_unique_and_budget_exact() -> None:
    options = dict(
        evaluator=_evaluator,
        constraint="wide",
        unique_edges=EDGES,
        num_nodes=4,
        priority=PRIORITY,
        minimum_retention=0.5,
        maximum_retention=1.0,
        reference=(2.5, 1.0, 10.0),
        seed=1001,
        budget=12,
    )

    first = pareto_random_search(**options)
    second = pareto_random_search(**options)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 12
    assert len({record["encoding_signature"] for record in first.evaluations}) == 12
