import pytest
import torch

from joint_gnn_search.models.architecture import ArchitectureSpec
from joint_gnn_search.search.revision_guide import (
    AcoParameters,
    pareto_compromise,
    revision_pareto_search,
)
from joint_gnn_search.sparsification.topology_aware import (
    maximum_spanning_forest_indices,
)


EDGES = torch.tensor(
    [
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],
        [1, 2],
        [1, 3],
        [1, 4],
        [2, 3],
        [2, 4],
        [3, 4],
    ],
    dtype=torch.long,
)
COSINE = torch.tensor(
    [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05],
    dtype=torch.float64,
)
ARCHITECTURES = (
    ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False),
    ArchitectureSpec(("gcn", "gcn", "gcn"), 16, 0.5, False),
)


def _evaluator(specification):
    architecture_penalty = 0.02 * (specification.architecture.depth - 2)
    mask_bonus = 0.001 * sum(
        index for index, selected in enumerate(specification.graph.mask) if selected
    )
    accuracy = 0.8 - architecture_penalty + mask_bonus
    macs = (
        specification.architecture.depth
        * specification.architecture.hidden_channels
        * 10
    )
    return {
        "objectives": [1.0 - accuracy, macs],
        "validation_accuracy": accuracy,
        "guide_macs": macs,
    }


def _options(guidance: str):
    return dict(
        evaluator=_evaluator,
        condition="full_repaired_joint",
        guidance=guidance,
        unique_edges=EDGES,
        num_nodes=5,
        cosine_priority=COSINE,
        retention_ratio=0.6,
        fixed_architecture=ARCHITECTURES[0],
        mac_reference=1000,
        seed=3101,
        budget=8,
        population_size=4,
        tournament_size=3,
        graph_mutation_probability=0.1,
        allowed_architectures=ARCHITECTURES,
        aco_parameters=AcoParameters(resample_fraction=0.5),
    )


def test_pareto_compromise_uses_equal_normalized_weights() -> None:
    record = {"objectives": [0.2, 400]}

    assert pareto_compromise(record, 1000) == pytest.approx(0.3)


def test_revision_pareto_search_is_deterministic_and_protects_cosine_forest() -> None:
    first = revision_pareto_search(**_options("ga"))
    second = revision_pareto_search(**_options("ga"))
    forest = set(maximum_spanning_forest_indices(EDGES, 5, COSINE))

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 8
    assert first.backbone_edges == 4
    assert all(len(record["objectives"]) == 2 for record in first.evaluations)
    for record in first.evaluations:
        payload = record["specification"]
        from joint_gnn_search.search.connectivity_ablation import unpack_mask

        mask = unpack_mask(payload["graph_mask_packed_hex"], payload["graph_mask_length"])
        assert sum(mask) == 6
        assert forest.issubset({index for index, selected in enumerate(mask) if selected})


def test_aco_hybrid_is_deterministic_bounded_and_budget_exact() -> None:
    first = revision_pareto_search(**_options("aco"))
    second = revision_pareto_search(**_options("aco"))

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 8
    assert first.aco_summary is not None
    assert first.aco_summary["minimum"] >= 0.05
    assert first.aco_summary["maximum"] <= 10.0
    assert first.aco_summary["sha256"] == second.aco_summary["sha256"]
