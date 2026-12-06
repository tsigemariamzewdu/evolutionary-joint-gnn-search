import random

import torch

from joint_gnn_search.search.graph import (
    evolutionary_graph_search,
    random_graph_search,
    vary_direct,
)
from joint_gnn_search.sparsification.representations import (
    CompactGraphSpec,
    DirectMaskSpec,
    EdgeScoreComponents,
    decode_compact,
    decode_direct,
    repair_compact,
)


EDGES = torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=torch.long)


def _evaluator(specification: DirectMaskSpec | CompactGraphSpec) -> dict[str, float]:
    return {"fitness": float(sum(specification.encoding))}


def test_direct_decode_preserves_pairs_and_exact_mask_count() -> None:
    specification = DirectMaskSpec((True, False, True, False))
    graph = decode_direct(specification, EDGES, num_nodes=4)

    assert graph.retained_unique_edges == 2
    assert graph.edge_index.shape == (2, 4)
    assert torch.equal(graph.unique_edges, torch.tensor([[0, 1], [1, 2]]))


def test_direct_variation_never_splits_pairs_or_changes_dimension() -> None:
    left = DirectMaskSpec((True, False, True, False))
    right = DirectMaskSpec((False, True, False, True))

    for seed in range(20):
        child = vary_direct(left, right, random.Random(seed), 0.8, 0.2)
        assert len(child.mask) == len(left.mask)
        assert any(child.mask)
        assert all(isinstance(value, bool) for value in child.mask)


def test_compact_repair_projects_to_simplex_and_retention_bounds() -> None:
    specification, repairs = repair_compact((-2.0, 0.0, 4.0), 1.7)

    assert min(specification.weights) >= 0.0
    assert abs(sum(specification.weights) - 1.0) < 1e-12
    assert all(round(value * 1000) == value * 1000 for value in specification.weights)
    assert specification.retention_ratio == 0.9
    assert repairs > 0


def test_compact_decode_has_exact_count_and_deterministic_ties() -> None:
    components = EdgeScoreComponents(
        cosine=torch.ones(4, dtype=torch.float64),
        jaccard=torch.zeros(4, dtype=torch.float64),
        structural=torch.zeros(4, dtype=torch.float64),
    )
    specification = CompactGraphSpec(1.0, 0.0, 0.0, 0.5)

    first = decode_compact(specification, EDGES, components, num_nodes=4)
    second = decode_compact(specification, EDGES, components, num_nodes=4)

    assert first.retained_unique_edges == 2
    assert torch.equal(first.unique_edges, torch.tensor([[0, 1], [0, 2]]))
    assert torch.equal(first.edge_index, second.edge_index)


def test_graph_evolution_is_deterministic_exact_unique_and_elitist() -> None:
    first = evolutionary_graph_search(_evaluator, "compact", 12, seed=601, budget=20, population_size=5, elite_count=1)
    second = evolutionary_graph_search(_evaluator, "compact", 12, seed=601, budget=20, population_size=5, elite_count=1)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 20
    assert len({tuple(record["encoding"]) for record in first.evaluations}) == 20
    for current, following in zip(first.trace, first.trace[1:]):
        assert set(current["elite_signatures"]) <= set(following["population_signatures"])


def test_random_graph_search_is_deterministic_and_budget_exact() -> None:
    first = random_graph_search(_evaluator, "direct", 20, seed=601, budget=20)
    second = random_graph_search(_evaluator, "direct", 20, seed=601, budget=20)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 20
    assert len({tuple(record["encoding"]) for record in first.evaluations}) == 20
    assert first.duplicate_proposals == 0
