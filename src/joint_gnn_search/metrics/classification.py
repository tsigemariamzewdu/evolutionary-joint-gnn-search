"""Dependency-light node-classification metrics with explicit conventions."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def classification_metrics(
    logits: Tensor,
    targets: Tensor,
    num_classes: int,
) -> dict[str, float]:
    """Return accuracy and macro-F1 over an already selected split.

    Macro-F1 averages over all dataset classes. A class with no true or
    predicted examples contributes zero, matching an explicit zero-division
    policy rather than silently dropping the class.
    """

    if logits.ndim != 2 or logits.shape[0] != targets.numel():
        raise ValueError("logits and targets have incompatible shapes.")
    if targets.numel() == 0:
        raise ValueError("Cannot calculate classification metrics for an empty split.")
    predictions = logits.argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean())

    f1_scores = []
    for class_id in range(num_classes):
        predicted_positive = predictions == class_id
        actual_positive = targets == class_id
        true_positive = int((predicted_positive & actual_positive).sum())
        false_positive = int((predicted_positive & ~actual_positive).sum())
        false_negative = int((~predicted_positive & actual_positive).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)

    return {
        "accuracy": accuracy,
        "macro_f1": float(sum(f1_scores) / num_classes),
    }
