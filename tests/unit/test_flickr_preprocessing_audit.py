from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from joint_gnn_search.experiments.flickr_preprocessing_audit import (
    hide_test_split,
    prediction_report,
    run_audit,
)


def test_test_labels_are_unavailable() -> None:
    original = torch.tensor([0, 1, 2, 1])
    data = Data(y=original, test_mask=torch.tensor([False, False, True, True]))
    hidden = hide_test_split(data)
    assert hidden.y.tolist() == [0, 1, -1, -1]
    assert "test_mask" not in hidden
    assert original.tolist() == [0, 1, 2, 1]


def test_prediction_report_exposes_majority_collapse() -> None:
    targets = torch.tensor([0, 0, 0, 1, 2])
    report = prediction_report(torch.zeros(5, dtype=torch.long), targets, 3, 0)
    assert report["accuracy"] == pytest.approx(0.6)
    assert report["majority_prediction_rate"] == 1.0
    assert report["distinct_predicted_classes"] == 1
    assert report["beats_majority_class_baseline"] is False
    assert report["macro_f1"] == pytest.approx(0.25)


def test_audit_rejects_final_experiment_seeds(tmp_path) -> None:
    with pytest.raises(ValueError, match="Audit seeds"):
        run_audit("unused.yaml", "full_gcn", "raw", 3101, tmp_path)
