import torch

from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.training.ugs import UGSMaskTrainingConfig, discover_ugs_masks


def test_ugs_discovery_reaches_exact_edge_budget_and_rewinds() -> None:
    torch.manual_seed(9)
    edges = torch.tensor(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        dtype=torch.long,
    )
    model = UGSTwoLayerGCN(5, 4, 2, edges, num_nodes=4, dropout=0.0)
    initial = model.base_state()
    features = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 0, 1])

    result = discover_ugs_masks(
        model,
        features,
        train_indices=torch.tensor([0, 1]),
        train_targets=labels[:2],
        validation_indices=torch.tensor([2, 3]),
        validation_targets=labels[2:],
        target_edge_retention=0.5,
        config=UGSMaskTrainingConfig(max_epochs=2, patience=2),
    )

    assert result.masks.retained_edges == 3
    assert len(result.rounds) == 3
    assert all(not parameter.requires_grad for parameter in model.mask_parameters())
    assert all(torch.equal(model.base_state()[key], value) for key, value in initial.items())
