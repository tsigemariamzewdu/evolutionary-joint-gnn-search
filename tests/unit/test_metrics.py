import pytest
import torch

from joint_gnn_search.metrics.classification import classification_metrics
from joint_gnn_search.metrics.oversmoothing import normalized_dirichlet_energy
from joint_gnn_search.metrics.statistics import (
    apply_holm_outcomes,
    holm_adjust,
    paired_wilcoxon,
)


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


def test_normalized_dirichlet_energy_uses_unique_reference_pairs() -> None:
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    # The duplicated 0--1 directions contribute zero; 1--2 contributes four.
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0], [1, 0, 2, 1, 1]],
        dtype=torch.long,
    )

    energy = normalized_dirichlet_energy(embeddings, edge_index)

    assert energy == pytest.approx(2.0)


def test_normalized_dirichlet_energy_rejects_invalid_embeddings() -> None:
    with pytest.raises(ValueError, match="floating-point"):
        normalized_dirichlet_energy(
            torch.ones((2, 2), dtype=torch.long),
            torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        )


def test_paired_wilcoxon_reports_direction_and_all_zero_tie() -> None:
    positive = paired_wilcoxon(
        [0.8, 0.9, 0.7, 0.85, 0.82],
        [0.7, 0.8, 0.6, 0.75, 0.72],
    )
    tied = paired_wilcoxon([1.0, 2.0], [1.0, 2.0])

    assert positive.rank_biserial == pytest.approx(1.0)
    assert positive.median_difference == pytest.approx(0.1)
    assert tied.p_value == 1.0
    assert tied.rank_biserial == 0.0


def test_holm_adjustment_and_outcome_symbols() -> None:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    positive = paired_wilcoxon(range(1, 16), [0.0] * 15)
    negative = paired_wilcoxon([0.0] * 15, range(1, 16))
    ties = apply_holm_outcomes([positive, negative], alpha=0.05)

    assert [result.outcome for result in ties] == ["+", "-"]
    assert all(result.adjusted_p_value is not None for result in ties)
