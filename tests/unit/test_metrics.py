import pytest
import torch

from joint_gnn_search.metrics.classification import classification_metrics


def test_accuracy_and_macro_f1_have_explicit_values() -> None:
    logits = torch.tensor(
        [
            [3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    targets = torch.tensor([0, 1, 2, 2])

    metrics = classification_metrics(logits, targets, num_classes=3)

    assert metrics["accuracy"] == pytest.approx(0.75)
    # Per-class F1 values are 1, 2/3, and 2/3.
    assert metrics["macro_f1"] == pytest.approx(7 / 9)


def test_empty_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty split"):
        classification_metrics(torch.empty((0, 2)), torch.empty(0, dtype=torch.long), 2)
