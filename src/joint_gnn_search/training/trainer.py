"""Full-batch GCN training with validation-only checkpoint selection."""

from __future__ import annotations

import copy
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
from torch import Tensor, nn

from joint_gnn_search.config import TrainingConfig
from joint_gnn_search.metrics.classification import classification_metrics


@dataclass
class FitResult:
    best_epoch: int
    epochs_completed: int
    stopped_early: bool
    best_validation_loss: float
    frozen_train_metrics: dict[str, float]
    frozen_validation_metrics: dict[str, float]
    history: list[dict[str, float | int]]
    training_wall_time_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _loss_and_metrics(
    logits: Tensor,
    indices: Tensor,
    targets: Tensor,
    num_classes: int,
) -> tuple[float, dict[str, float]]:
    selected_logits = logits[indices]
    loss = float(nn.functional.cross_entropy(selected_logits, targets))
    return loss, classification_metrics(selected_logits, targets, num_classes)


@torch.no_grad()
def evaluate_supervision(
    model: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    indices: Tensor,
    targets: Tensor,
    num_classes: int,
) -> dict[str, float]:
    """Evaluate exactly one explicitly supplied split."""

    model.eval()
    logits = model(x, edge_index)
    loss, metrics = _loss_and_metrics(logits, indices, targets, num_classes)
    return {"loss": loss, **metrics}


def fit_with_validation(
    model: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    train_indices: Tensor,
    train_targets: Tensor,
    validation_indices: Tensor,
    validation_targets: Tensor,
    num_classes: int,
    config: TrainingConfig,
    training_edge_sampler: Callable[[int], Tensor] | None = None,
    *,
    training_objective: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> FitResult:
    """Train with train labels and select a checkpoint with validation labels.

    Test indices, labels, and metrics are intentionally absent from this API.
    This makes accidental test-driven training or checkpoint selection harder.
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    loss_function = training_objective or nn.functional.cross_entropy
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        training_edge_index = (
            training_edge_sampler(epoch)
            if training_edge_sampler is not None
            else edge_index
        )
        logits = model(x, training_edge_index)
        training_loss = loss_function(logits[train_indices], train_targets)
        training_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, edge_index)
            train_loss, train_metrics = _loss_and_metrics(
                logits, train_indices, train_targets, num_classes
            )
            validation_loss, validation_metrics = _loss_and_metrics(
                logits, validation_indices, validation_targets, num_classes
            )

        history.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "training_accuracy": train_metrics["accuracy"],
                "training_macro_f1": train_metrics["macro_f1"],
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_macro_f1": validation_metrics["macro_f1"],
            }
        )

        if validation_loss < best_validation_loss - config.min_delta:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    elapsed = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Training completed without a selectable validation checkpoint.")
    model.load_state_dict(copy.deepcopy(best_state))

    train_metrics = evaluate_supervision(
        model, x, edge_index, train_indices, train_targets, num_classes
    )
    validation_metrics = evaluate_supervision(
        model, x, edge_index, validation_indices, validation_targets, num_classes
    )
    epochs_completed = len(history)
    return FitResult(
        best_epoch=best_epoch,
        epochs_completed=epochs_completed,
        stopped_early=epochs_completed < config.max_epochs,
        best_validation_loss=best_validation_loss,
        frozen_train_metrics=train_metrics,
        frozen_validation_metrics=validation_metrics,
        history=history,
        training_wall_time_seconds=elapsed,
    )


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    x: Tensor,
    edge_index: Tensor,
    warmup: int,
    repeats: int,
) -> dict[str, float | int]:
    """Measure unlabeled full-graph forward-pass latency."""

    model.eval()
    uses_cuda = x.device.type == "cuda"
    for _ in range(warmup):
        model(x, edge_index)
    if uses_cuda:
        torch.cuda.synchronize(x.device)

    durations_ms = []
    for _ in range(repeats):
        if uses_cuda:
            torch.cuda.synchronize(x.device)
        started = time.perf_counter()
        model(x, edge_index)
        if uses_cuda:
            torch.cuda.synchronize(x.device)
        durations_ms.append((time.perf_counter() - started) * 1000.0)

    return {
        "warmup_passes": warmup,
        "measured_passes": repeats,
        "mean_milliseconds": float(statistics.fmean(durations_ms)),
        "median_milliseconds": float(statistics.median(durations_ms)),
        "minimum_milliseconds": float(min(durations_ms)),
        "maximum_milliseconds": float(max(durations_ms)),
    }


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
