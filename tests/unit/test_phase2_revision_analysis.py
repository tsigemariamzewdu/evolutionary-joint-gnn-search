import json

import pytest

from joint_gnn_search.experiments.analyze_phase2_revision import (
    SEEDS,
    _aco_test,
    _discover_revision,
    _required_keys,
    _summary_table,
)


def _records(offset: float):
    return {
        seed: {
            "test_metric_evaluations": 1,
            "locked_test_metrics": {
                "accuracy": 0.7 + offset + 0.0001 * index,
                "macro_f1": 0.6,
            },
        }
        for index, seed in enumerate(SEEDS)
    }


def test_revision_analysis_requires_22_complete_cells() -> None:
    keys = _required_keys()

    assert len(keys) == 22
    assert ("Flickr", "full_repaired_joint", "ga", 0.2) in keys
    assert ("Flickr", "full_repaired_joint", "aco", 0.2) in keys


def test_aco_analysis_is_predeclared_paired_wilcoxon() -> None:
    cells = {
        ("Flickr", "full_repaired_joint", "ga", 0.2): _records(0.0),
        ("Flickr", "full_repaired_joint", "aco", 0.2): _records(0.01),
    }

    tests, incomplete = _aco_test(cells)

    assert incomplete == []
    assert len(tests) == 1
    assert tests[0]["pairs"] == 15
    assert tests[0]["outcome"] == "+"
    assert tests[0]["adjusted_p_value"] < 0.05


def _write_revision_record(tmp_path, *, cosine_backbone_edges: int) -> None:
    output = tmp_path / "cell"
    output.mkdir()
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "protocol_mode": "locked_test_once",
                "dataset": {"name": "Cora"},
                "condition": "joint_without_repair",
                "guidance": "ga",
                "retention_ratio": 0.7,
            }
        ),
        encoding="utf-8",
    )
    (output / "seed_3101.json").write_text(
        json.dumps(
            {
                "search_seed": 3101,
                "final_seed": 3101,
                "decision": "D-022",
                "guide_macs": 10,
                "guide_mac_reference": 10,
                "cosine_backbone_edges": cosine_backbone_edges,
                "graph": {"isolated_nodes": 1, "connected_components": 2},
                "original_graph": {"isolated_nodes": 0, "connected_components": 1},
            }
        ),
        encoding="utf-8",
    )


def test_revision_analysis_allows_isolation_in_without_repair_ablation(tmp_path) -> None:
    _write_revision_record(tmp_path, cosine_backbone_edges=0)

    cells, skipped = _discover_revision(tmp_path)

    assert skipped == []
    assert set(cells[("Cora", "joint_without_repair", "ga", 0.7)]) == {3101}


def test_revision_analysis_enforces_connectivity_for_protected_backbone(tmp_path) -> None:
    _write_revision_record(tmp_path, cosine_backbone_edges=1)

    with pytest.raises(ValueError, match="additional isolated nodes"):
        _discover_revision(tmp_path)


def test_revision_summary_table_reports_cost_mean_and_sample_sd() -> None:
    summary = {"mean": 2_000_000.0, "sample_standard_deviation": 500_000.0}
    rows = _summary_table(
        [
            {
                "dataset": "Cora",
                "condition": "full_repaired_joint",
                "guidance": "ga",
                "retention_ratio": 0.7,
                "test_accuracy": {"mean": 0.75, "sample_standard_deviation": 0.01},
                "guide_macs": summary,
                "message_passing_macs": summary,
                "isolated_nodes": {"mean": 0.0},
            }
        ]
    )

    assert "Protocol MACs (M), mean ± SD" in rows[0]
    assert rows[2].count("2.000 ± 0.500") == 2
