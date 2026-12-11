import torch

from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.training import ugs as ugs_training
from joint_gnn_search.training.ugs import (
    UGSMaskTrainingConfig,
    discover_ugs_masks,
    fit_ugs_mask_round,
)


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


def test_ugs_restores_best_checkpoint_after_late_non_finite_objective(
    monkeypatch,
) -> None:
    torch.manual_seed(10)
    edges = torch.tensor(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        dtype=torch.long,
    )
    model = UGSTwoLayerGCN(5, 4, 2, edges, num_nodes=4, dropout=0.0)
    features = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 0, 1])
    losses = iter((0.8, 0.5, float("nan")))

    def controlled_loss(*_args, **_kwargs):
        anchor = next(iter(model.base_parameters())).sum() * 0.0
        return anchor + torch.tensor(next(losses), dtype=features.dtype)

    monkeypatch.setattr(ugs_training, "_supervised_loss", controlled_loss)

    (
        best_epoch,
        epochs_completed,
        best_validation_loss,
        history,
        numerical_stop_epoch,
        numerical_stop_stage,
    ) = fit_ugs_mask_round(
        model,
        features,
        train_indices=torch.tensor([0, 1]),
        train_targets=labels[:2],
        validation_indices=torch.tensor([2, 3]),
        validation_targets=labels[2:],
        config=UGSMaskTrainingConfig(max_epochs=3, patience=3),
    )

    assert best_epoch == 1
    assert epochs_completed == 1
    assert best_validation_loss == 0.5
    assert len(history) == 1
    assert numerical_stop_epoch == 2
    assert numerical_stop_stage == "objective"
    assert all(
        bool(torch.isfinite(parameter).all()) for parameter in model.parameters()
    )
