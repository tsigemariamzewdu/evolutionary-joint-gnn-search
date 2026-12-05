import inspect

import pytest
import torch

from joint_gnn_search.config import ModelConfig, TrainingConfig
from joint_gnn_search.models.gcn import GCN
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import fit_with_validation


def _run_tiny_training(seed: int):
    configure_reproducibility(seed, deterministic=True, num_threads=1)
    features = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
            [1.0, 0.0, 0.1],
            [0.0, 1.0, 0.1],
        ]
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 0, 4, 3, 5], [1, 0, 2, 1, 3, 2, 4, 0, 5, 3]],
        dtype=torch.long,
    )
    model = GCN(3, 2, ModelConfig(hidden_channels=4, dropout=0.0))
    result = fit_with_validation(
        model=model,
        x=features,
        edge_index=edge_index,
        train_indices=torch.tensor([0, 1, 2, 3]),
        train_targets=torch.tensor([0, 0, 1, 1]),
        validation_indices=torch.tensor([4, 5]),
        validation_targets=torch.tensor([0, 1]),
        num_classes=2,
        config=TrainingConfig(max_epochs=4, patience=4, seeds=[seed]),
    )
    return result


def test_training_api_cannot_receive_test_supervision() -> None:
    parameters = inspect.signature(fit_with_validation).parameters

    assert "test_indices" not in parameters
    assert "test_targets" not in parameters


def test_history_contains_no_test_metrics_and_cpu_run_is_deterministic() -> None:
    first = _run_tiny_training(123)
    second = _run_tiny_training(123)

    assert first.history == second.history
    assert first.frozen_validation_metrics == second.frozen_validation_metrics
    assert all(not any("test" in key for key in epoch) for epoch in first.history)
    assert first.best_epoch in range(1, first.epochs_completed + 1)
