import pytest
import torch

from joint_gnn_search.sparsification.topology_aware import (
    build_connectivity_repair_plan,
    maximum_spanning_forest_indices,
    repair_connectivity_mask,
    cosine_backbone_priority,
)
from joint_gnn_search.sparsification.representations import EdgeScoreComponents


def _fixture() -> tuple[torch.Tensor, torch.Tensor]:
    # A triangle and a three-node path: five nodes, four forest edges.
    edges = torch.tensor(
        [[0, 1], [0, 2], [1, 2], [3, 4], [4, 5]],
        dtype=torch.long,
    )
    priority = torch.tensor([0.9, 0.8, 0.1, 0.7, 0.6])
    return edges, priority


def test_maximum_spanning_forest_is_deterministic_and_component_preserving() -> None:
    edges, priority = _fixture()

    forest = maximum_spanning_forest_indices(edges, num_nodes=6, priority=priority)

    assert forest == (0, 1, 3, 4)


def test_connectivity_repair_reaches_exact_target_and_keeps_forest() -> None:
    edges, priority = _fixture()

    result = repair_connectivity_mask(
        [False, False, True, False, False],
        edges,
        num_nodes=6,
        priority=priority,
        retention_ratio=0.8,
    )

    assert result.backbone_edges == 4
    assert result.target_edges == 4
    assert result.specification.mask == (True, True, False, True, True)
    assert result.repairs == 5


def test_connectivity_repair_rejects_infeasible_retention() -> None:
    edges, priority = _fixture()

    with pytest.raises(ValueError, match="minimum feasible ratio"):
        repair_connectivity_mask(
            [True] * 5,
            edges,
            num_nodes=6,
            priority=priority,
            retention_ratio=0.6,
        )


def test_cached_connectivity_repair_plan_preserves_exact_semantics() -> None:
    edges, priority = _fixture()
    mask = [True, False, True, True, False]
    plan = build_connectivity_repair_plan(edges, num_nodes=6, priority=priority)

    uncached = repair_connectivity_mask(
        mask, edges, num_nodes=6, priority=priority, retention_ratio=1.0
    )
    cached = repair_connectivity_mask(
        mask,
        edges,
        num_nodes=6,
        priority=priority,
        retention_ratio=1.0,
        plan=plan,
    )

    assert cached == uncached


def test_revision_backbone_uses_cosine_and_no_other_score() -> None:
    components = EdgeScoreComponents(
        cosine=torch.tensor([0.2, 0.9, 0.4], dtype=torch.float64),
        jaccard=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
        structural=torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
    )

    priority = cosine_backbone_priority(components)
    components.cosine[1] = 0.0

    assert priority.tolist() == [0.2, 0.9, 0.4]
