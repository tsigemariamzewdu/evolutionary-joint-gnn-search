"""Validation-bounded iterative mask discovery for UGS."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn

from joint_gnn_search.models.ugs import UGSBinaryMasks, UGSTwoLayerGCN
from joint_gnn_search.sparsification.edges import retained_edge_count


@dataclass(frozen=True)
class UGSMaskTrainingConfig:
    learning_rate: float = 0.01
    mask_learning_rate: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 200
    patience: int = 50
    min_delta: float = 0.0
    edge_l1: float = 1e-2
    weight_l1: float = 1e-2
    per_round_edge_prune_fraction: float = 0.05
    per_round_weight_prune_fraction: float = 0.2


@dataclass
class UGSMaskRoundResult:
    round_index: int
    best_epoch: int
    epochs_completed: int
    best_validation_loss: float
    retained_edges_before: int
    retained_edges_after: int
    retained_weights_after: int
    numerical_stop_epoch: int | None
    numerical_stop_stage: str | None
    history: list[dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UGSDiscoveryResult:
    masks: UGSBinaryMasks
    rounds: list[UGSMaskRoundResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_edges": self.masks.retained_edges,
            "retained_weights": self.masks.retained_weights,
            "rounds": [result.to_dict() for result in self.rounds],
        }


def _supervised_loss(
    model: UGSTwoLayerGCN,
    x: Tensor,
    indices: Tensor,
    targets: Tensor,
) -> Tensor:
    return nn.functional.cross_entropy(model(x)[indices], targets)


def fit_ugs_mask_round(
    model: UGSTwoLayerGCN,
    x: Tensor,
    train_indices: Tensor,
    train_targets: Tensor,
    validation_indices: Tensor,
    validation_targets: Tensor,
    config: UGSMaskTrainingConfig,
) -> tuple[
    int,
    int,
    float,
    list[dict[str, float | int]],
    int | None,
    str | None,
]:
    """Co-optimize graph, weight masks, and weights without test access."""

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.base_parameters(),
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
            },
            {
                "params": list(model.mask_parameters()),
                "lr": config.mask_learning_rate,
                "weight_decay": 0.0,
            },
        ]
    )
    best_state: dict[str, Any] | None = None
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    numerical_stop_epoch: int | None = None
    numerical_stop_stage: str | None = None

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        classification_loss = _supervised_loss(model, x, train_indices, train_targets)
        edge_penalty, weight_penalty = model.mask_l1()
        objective = (
            classification_loss
            + config.edge_l1 * edge_penalty
            + config.weight_l1 * weight_penalty
        )
        if not torch.isfinite(objective):
            if best_state is None:
                raise RuntimeError(
                    "UGS mask objective became non-finite before a valid "
                    "validation checkpoint was available."
                )
            numerical_stop_epoch = epoch
            numerical_stop_stage = "objective"
            break
        objective.backward()
        if any(
            parameter.grad is not None
            and not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ):
            if best_state is None:
                raise RuntimeError(
                    "UGS mask gradients became non-finite before a valid "
                    "validation checkpoint was available."
                )
            numerical_stop_epoch = epoch
            numerical_stop_stage = "gradient"
            break
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_objective = _supervised_loss(
                model, x, validation_indices, validation_targets
            )
        if not torch.isfinite(validation_objective):
            if best_state is None:
                raise RuntimeError(
                    "UGS validation loss became non-finite before a valid "
                    "validation checkpoint was available."
                )
            numerical_stop_epoch = epoch
            numerical_stop_stage = "validation_loss"
            break
        validation_loss = float(validation_objective)
        history.append(
            {
                "epoch": epoch,
                "classification_loss": float(classification_loss.detach()),
                "mask_objective": float(objective.detach()),
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_validation_loss - config.min_delta:
            best_validation_loss = validation_loss
            best_epoch = epoch
            first_mask, second_mask = model.weight_mask_modules
            best_state = {
                "base": model.base_state(),
                "edge_mask_train": model.edge_mask_train.detach().clone(),
                "weight_mask_train": (
                    first_mask.trainable.detach().clone(),
                    second_mask.trainable.detach().clone(),
                ),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    if best_state is None:
        raise RuntimeError("UGS mask training produced no validation checkpoint.")
    model.load_base_state(best_state["base"])
    with torch.no_grad():
        model.edge_mask_train.copy_(best_state["edge_mask_train"])
        for module, values in zip(
            model.weight_mask_modules,
            best_state["weight_mask_train"],
        ):
            module.trainable.copy_(values)
    return (
        best_epoch,
        len(history),
        best_validation_loss,
        history,
        numerical_stop_epoch,
        numerical_stop_stage,
    )


def discover_ugs_masks(
    model: UGSTwoLayerGCN,
    x: Tensor,
    train_indices: Tensor,
    train_targets: Tensor,
    validation_indices: Tensor,
    validation_targets: Tensor,
    target_edge_retention: float,
    config: UGSMaskTrainingConfig,
) -> UGSDiscoveryResult:
    """Iterate UGS mask learning, magnitude pruning, and weight rewinding."""

    if not 0.0 < target_edge_retention <= 1.0:
        raise ValueError("target_edge_retention must be in (0, 1].")
    if not 0.0 < config.per_round_edge_prune_fraction < 1.0:
        raise ValueError("per_round_edge_prune_fraction must be in (0, 1).")
    initial_base_state = model.base_state()
    total_edges = model.edge_mask_fixed.numel()
    target_edges = retained_edge_count(total_edges, target_edge_retention)
    rounds: list[UGSMaskRoundResult] = []

    while int(model.edge_mask_fixed.sum()) > target_edges:
        before = int(model.edge_mask_fixed.sum())
        proposed = retained_edge_count(
            before,
            1.0 - config.per_round_edge_prune_fraction,
        )
        # Small graphs may round a 5% prune to zero; every round must progress.
        after = max(target_edges, min(before - 1, proposed))
        model.load_base_state(initial_base_state)
        model.reset_soft_masks(trainable=True)
        (
            best_epoch,
            epochs,
            validation_loss,
            history,
            numerical_stop_epoch,
            numerical_stop_stage,
        ) = fit_ugs_mask_round(
            model,
            x,
            train_indices,
            train_targets,
            validation_indices,
            validation_targets,
            config,
        )
        masks = model.prune_by_soft_magnitude(
            after / total_edges,
            weight_prune_fraction=config.per_round_weight_prune_fraction,
        )
        rounds.append(
            UGSMaskRoundResult(
                round_index=len(rounds) + 1,
                best_epoch=best_epoch,
                epochs_completed=epochs,
                best_validation_loss=validation_loss,
                retained_edges_before=before,
                retained_edges_after=masks.retained_edges,
                retained_weights_after=masks.retained_weights,
                numerical_stop_epoch=numerical_stop_epoch,
                numerical_stop_stage=numerical_stop_stage,
                history=history,
            )
        )

    model.load_base_state(initial_base_state)
    model.reset_soft_masks(trainable=False)
    return UGSDiscoveryResult(model.current_binary_masks(), rounds)
