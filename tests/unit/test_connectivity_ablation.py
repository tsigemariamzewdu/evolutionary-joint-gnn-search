import torch

from joint_gnn_search.models.architecture import ArchitectureSpec
from joint_gnn_search.search.connectivity_ablation import (
    evolutionary_connectivity_ablation,
    pack_mask,
    unpack_mask,
)


def test_packed_masks_round_trip_without_padding_bits() -> None:
    mask = (True, False, True, True, False, False, True, False, True)

    assert unpack_mask(pack_mask(mask), len(mask)) == mask


def test_repaired_ablation_preserves_exact_budget() -> None:
    edges = torch.tensor(
        [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]],
        dtype=torch.long,
    )
    priority = torch.tensor([0.9, 0.8, 0.1, 0.7, 0.2, 0.6])

    def evaluator(specification):
        return {"fitness": float(sum(specification.architecture.encode()))}

    outcome = evolutionary_connectivity_ablation(
        evaluator,
        "full_repaired_joint",
        edges,
        num_nodes=5,
        priority=priority,
        retention_ratio=5 / 6,
        fixed_architecture=ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False),
        seed=17,
        budget=6,
        population_size=4,
        elite_count=1,
    )

    assert outcome.to_dict()["evaluations_completed"] == 6
    assert all(
        record["specification"]["retained_edges"] == 5
        for record in outcome.evaluations
    )
    assert all(
        len(record["specification"]["graph_mask_packed_hex"]) == 2
        for record in outcome.evaluations
    )


def test_ablation_never_leaves_allowed_architecture_budget() -> None:
    edges = torch.tensor(
        [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]],
        dtype=torch.long,
    )
    priority = torch.arange(6, dtype=torch.float32)
    allowed = (
        ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False),
        ArchitectureSpec(("gat", "gcn"), 16, 0.5, False),
    )

    outcome = evolutionary_connectivity_ablation(
        lambda specification: {"fitness": float(sum(specification.graph.mask))},
        "architecture_only",
        edges,
        num_nodes=5,
        priority=priority,
        retention_ratio=5 / 6,
        fixed_architecture=allowed[0],
        seed=21,
        budget=2,
        population_size=2,
        elite_count=1,
        allowed_architectures=allowed,
    )

    assert all(
        tuple(record["specification"]["architecture_encoding"])
        in {specification.encode() for specification in allowed}
        for record in outcome.evaluations
    )
