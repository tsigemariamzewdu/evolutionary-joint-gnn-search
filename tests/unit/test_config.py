from pathlib import Path

import pytest

from joint_gnn_search.config import (
    load_architecture_search_config,
    load_architecture_validation_config,
    load_config,
    load_graph_search_config,
    load_joint_search_config,
    load_sparsification_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_approved_config_loads() -> None:
    config = load_config(PROJECT_ROOT / "configs/baseline/cora_gcn.yaml")

    assert config.dataset.name == "Cora"
    assert config.dataset.split == "public"
    assert config.model.hidden_channels == 16
    assert config.training.seeds == [11, 22, 33, 44, 55]
    assert config.device == "cpu"


def test_unknown_setting_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("dataset:\n  name: Cora\n  misspelled_split: public\n")

    with pytest.raises(ValueError, match="Unknown keys in 'dataset'"):
        load_config(config_path)


def test_non_public_split_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "bad_split.yaml"
    config_path.write_text("dataset:\n  name: Cora\n  split: random\n")

    with pytest.raises(ValueError, match="approved Planetoid public split"):
        load_config(config_path)


def test_approved_sparsification_config_loads() -> None:
    config = load_sparsification_config("configs/sparsification/cora_reference.yaml")

    assert config.sparsification.methods == ["random", "cosine", "jaccard"]
    assert config.sparsification.retention_ratios == [1.0, 0.9, 0.75, 0.5, 0.25, 0.1]
    assert config.sparsification.random_seeds == [101, 202, 303, 404, 505]
    assert config.training.seeds == [11, 22, 33, 44, 55]


def test_approved_architecture_validation_config_loads() -> None:
    config = load_architecture_validation_config(
        "configs/architecture/cora_space_validation.yaml"
    )

    assert config.expected_specifications == 2025
    assert config.seed == 311
    assert config.device == "cpu"


def test_approved_architecture_search_config_loads() -> None:
    config = load_architecture_search_config(
        "configs/search/cora_architecture_search.yaml"
    )

    assert config.search.candidate_budget == 40
    assert config.search.search_seeds == [401, 402, 403]
    assert config.search.final_evaluation_seeds == [501, 502, 503]
    assert config.candidate_training.max_epochs == 60
    assert config.final_training.max_epochs == 200


def test_approved_graph_search_config_loads() -> None:
    config = load_graph_search_config("configs/search/cora_graph_search.yaml")

    assert config.search.representations == ["direct", "compact"]
    assert config.search.methods == ["evolution", "random"]
    assert config.search.candidate_budget == 40
    assert config.search.search_seeds == [601, 602, 603]
    assert config.search.final_evaluation_seeds == [701, 702, 703]


def test_approved_joint_search_config_loads() -> None:
    config = load_joint_search_config("configs/search/cora_joint_search.yaml")

    assert config.search.conditions == [
        "joint_evolution", "joint_random", "graph_only",
        "architecture_only", "sequential",
    ]
    assert config.search.candidate_budget == 40
    assert config.search.sequential_graph_budget == 20
    assert config.search.sequential_architecture_budget == 20
    assert config.search.search_seeds == [801, 802, 803]
