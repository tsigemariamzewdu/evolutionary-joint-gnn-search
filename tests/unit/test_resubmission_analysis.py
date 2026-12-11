import json

import pytest

from joint_gnn_search.experiments.analyze_resubmission import (
    ABLATION_CONDITIONS,
    DATASETS,
    FULL_METHODS,
    RETENTION_RATIOS,
    SEEDS,
    SPARSE_METHODS,
    _ablation_tests,
    _baseline_tests,
    _discover_cells,
    _summaries,
)
from joint_gnn_search.experiments.resubmission_grid import grid_tasks


def _baseline_records(accuracy: float) -> dict[int, dict]:
    return {
        seed: {
            "locked_test_metrics": {"accuracy": accuracy, "macro_f1": accuracy - 0.1},
            "test_metric_evaluations": 1,
            "normalized_dirichlet_energy": 0.5,
            "training_retention_ratio": 0.7,
            "graph": {"retained_edge_ratio": 0.7},
            "training_macs": {"message_passing_macs": 700},
            "inference_macs": {"message_passing_macs": 700},
            "nonzero_parameters": 100,
        }
        for seed in SEEDS
    }


def _ablation_records(accuracy: float) -> dict[int, dict]:
    return {
        seed: {
            "locked_test_metrics": {"accuracy": accuracy, "macro_f1": accuracy - 0.1},
            "test_metric_evaluations": 1,
            "normalized_dirichlet_energy": 0.5,
            "graph": {"retained_edge_ratio": 0.7},
            "macs": {"message_passing_macs": 700},
            "trainable_parameters": 100,
        }
        for seed in SEEDS
    }


def test_resubmission_analysis_builds_complete_holm_families() -> None:
    baselines = {}
    ablations = {}
    for dataset in DATASETS:
        for method in FULL_METHODS:
            baselines[(dataset, method, None)] = _baseline_records(0.7)
        for retention in RETENTION_RATIOS:
            for method in SPARSE_METHODS:
                baselines[(dataset, method, retention)] = _baseline_records(0.7)
            ablations[(dataset, "full_repaired_joint", retention)] = (
                _ablation_records(0.8)
            )
        for condition in ABLATION_CONDITIONS[:-1]:
            ablations[(dataset, condition, 0.7)] = _ablation_records(0.7)

    baseline_tests, incomplete_baselines = _baseline_tests(baselines, ablations)
    ablation_tests, incomplete_ablations = _ablation_tests(ablations)

    assert not incomplete_baselines
    assert not incomplete_ablations
    assert len(baseline_tests) == len(DATASETS) * len(RETENTION_RATIOS) * 6
    assert len(ablation_tests) == len(DATASETS) * 3
    assert all(result["outcome"] == "+" for result in baseline_tests)
    assert all(result["outcome"] == "+" for result in ablation_tests)


def test_resubmission_summary_distinguishes_training_and_inference_cost() -> None:
    records = _baseline_records(0.75)
    for record in records.values():
        record["training_retention_ratio"] = 0.7
        record["graph"]["retained_edge_ratio"] = 1.0
        record["training_macs"]["message_passing_macs"] = 700
        record["inference_macs"]["message_passing_macs"] = 1000

    summary = _summaries({("Cora", "dropedge", 0.7): records}, "baseline")[0]

    assert summary["training_edge_retention"]["mean"] == 0.7
    assert summary["inference_edge_retention"]["mean"] == 1.0
    assert summary["training_message_passing_macs"]["mean"] == 700
    assert summary["inference_message_passing_macs"]["mean"] == 1000


def test_analysis_merges_disjoint_seed_directories_and_rejects_duplicates(
    tmp_path,
) -> None:
    for directory_name, seed in (("first", 3101), ("second", 3102)):
        directory = tmp_path / directory_name
        directory.mkdir()
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "protocol_mode": "locked_test_once",
                    "dataset": {"name": "Cora"},
                    "method": "full_gcn",
                    "retention_ratio": None,
                }
            ),
            encoding="utf-8",
        )
        (directory / f"seed_{seed}.json").write_text(
            json.dumps({"seed": seed}), encoding="utf-8"
        )

    cells, _ = _discover_cells(tmp_path, "baseline")
    assert sorted(cells[("Cora", "full_gcn", None)]) == [3101, 3102]

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "manifest.json").write_text(
        json.dumps(
            {
                "protocol_mode": "locked_test_once",
                "dataset": {"name": "Cora"},
                "method": "full_gcn",
                "retention_ratio": None,
            }
        ),
        encoding="utf-8",
    )
    (duplicate / "seed_3101.json").write_text(
        json.dumps({"seed": 3101}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Duplicate completed seeds"):
        _discover_cells(tmp_path, "baseline")


def test_restartable_grid_has_every_frozen_cell_and_seed_once() -> None:
    baseline_tasks = grid_tasks("Cora", "baselines")
    ablation_tasks = grid_tasks("Cora", "ablation")
    all_tasks = grid_tasks("Cora", "all")

    assert len(baseline_tasks) == 9 * 15
    assert len(ablation_tasks) == 5 * 15
    assert len(all_tasks) == 14 * 15
    assert len(set(all_tasks)) == len(all_tasks)
