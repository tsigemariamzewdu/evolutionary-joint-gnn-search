from joint_gnn_search.experiments.analyze_phase2_revision import (
    SEEDS,
    _aco_test,
    _required_keys,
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
