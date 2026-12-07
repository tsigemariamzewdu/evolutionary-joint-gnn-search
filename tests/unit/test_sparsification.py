import inspect

import torch

from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.config import load_sparsification_config
from joint_gnn_search.experiments.cora_sparsification import _conditions, _smoke_config
from joint_gnn_search.sparsification.edges import (
    retained_edge_count,
    sparsify_edges,
    symmetric_edge_index,
    unique_undirected_edges,
)


def _example_edges() -> torch.Tensor:
    return torch.tensor(
        [[0, 1, 0, 2, 0, 3, 1, 2, 2, 3], [1, 0, 2, 0, 3, 0, 2, 1, 3, 2]],
        dtype=torch.long,
    )


def test_unique_pairs_remove_loops_directions_and_duplicates() -> None:
    edge_index = torch.tensor(
        [[0, 1, 0, 1, 2, 2], [1, 0, 1, 2, 1, 2]],
        dtype=torch.long,
    )

    pairs = unique_undirected_edges(edge_index)

    assert torch.equal(pairs, torch.tensor([[0, 1], [1, 2]]))


def test_symmetric_decoding_has_exactly_two_entries_per_pair() -> None:
    pairs = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)

    edge_index = symmetric_edge_index(pairs, num_nodes=3)

    assert edge_index.shape == (2, 4)
    assert torch.equal(
        edge_index,
        torch.tensor([[0, 1, 2, 2], [2, 2, 0, 1]], dtype=torch.long),
    )
    assert torch.equal(unique_undirected_edges(edge_index), pairs)


def test_retention_count_uses_half_up_rounding() -> None:
    assert retained_edge_count(5, 0.5) == 3
    assert retained_edge_count(5278, 0.1) == 528


def test_random_selection_is_seeded_and_exact() -> None:
    first = sparsify_edges(_example_edges(), 4, 0.6, "random", random_seed=101)
    second = sparsify_edges(_example_edges(), 4, 0.6, "random", random_seed=101)

    assert first.retained_unique_edges == 3
    assert torch.equal(first.unique_edges, second.unique_edges)
    assert first.edge_index.shape[1] == 6


def test_cosine_ties_are_broken_by_canonical_edge_order() -> None:
    features = torch.ones((4, 2))

    result = sparsify_edges(_example_edges(), 4, 0.4, "cosine", features=features)

    assert torch.equal(result.unique_edges, torch.tensor([[0, 1], [0, 2]]))


def test_jaccard_ties_are_broken_by_canonical_edge_order() -> None:
    triangle = torch.tensor(
        [[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]],
        dtype=torch.long,
    )

    result = sparsify_edges(triangle, 3, 2 / 3, "jaccard")

    assert torch.equal(result.unique_edges, torch.tensor([[0, 1], [0, 2]]))


def test_graph_metrics_count_isolates_and_components() -> None:
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)

    metrics = graph_structure_metrics(edge_index, num_nodes=4, original_unique_edges=2)

    assert metrics["retained_edge_ratio"] == 0.5
    assert metrics["isolated_nodes"] == 2
    assert metrics["connected_components"] == 3
    assert metrics["largest_component_nodes"] == 2


def test_sparsification_api_cannot_receive_labels_or_masks() -> None:
    parameters = inspect.signature(sparsify_edges).parameters

    assert "labels" not in parameters
    assert "y" not in parameters
    assert all("mask" not in name for name in parameters)


def test_approved_grid_has_expected_condition_and_training_counts() -> None:
    config = load_sparsification_config("configs/sparsification/cora_reference.yaml")

    conditions = _conditions(config)

    assert len(conditions) == 36
    assert len(conditions) * len(config.training.seeds) == 180


def test_smoke_grid_exercises_all_methods_without_test_scale_work() -> None:
    config = load_sparsification_config("configs/sparsification/cora_reference.yaml")
    smoke = _smoke_config(config)

    assert {condition["method"] for condition in _conditions(smoke)} == {
        "full",
        "random",
        "cosine",
        "jaccard",
    }
    assert len(_conditions(smoke)) * len(smoke.training.seeds) == 4
