from pathlib import Path

import pytest

from joint_gnn_search.config import (
    load_architecture_search_config,
    load_architecture_validation_config,
    load_citeseer_baseline_config,
    load_config,
    load_graph_search_config,
    load_joint_search_config,
    load_pubmed_baseline_config,
    load_pubmed_feasibility_config,
    load_resource_aware_config,
    load_revision_guide_config,
    load_citeseer_confirmation_config,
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


def test_approved_resource_aware_config_loads() -> None:
    config = load_resource_aware_config(
        "configs/search/cora_resource_aware_search.yaml"
    )

    assert config.search.methods == ["pareto_evolution", "pareto_random"]
    assert config.search.constraint_names == ["high", "wide"]
    assert config.search.minimum_retentions == [0.7, 0.5]
    assert config.search.candidate_budget == 60
    assert config.candidate_training.max_epochs == 80
    assert config.search.fidelity_sample_size == 12


def test_frozen_citeseer_confirmation_config_loads() -> None:
    config = load_citeseer_confirmation_config(
        "configs/search/citeseer_resource_aware_confirmation.yaml"
    )

    assert config.dataset.name == "CiteSeer"
    assert config.search.search_seeds == list(range(2001, 2011))
    assert config.search.candidate_budget == 60
    assert config.search.final_evaluation_seeds == [2101, 2102, 2103]


def test_frozen_citeseer_contextual_baseline_config_loads() -> None:
    config = load_citeseer_baseline_config(
        "configs/baseline/citeseer_gcn_contextual.yaml"
    )

    assert config.dataset.name == "CiteSeer"
    assert config.model.hidden_channels == 16
    assert config.training.seeds == list(range(2301, 2311))
    assert config.training.max_epochs == 200


def test_frozen_pubmed_contextual_configs_load() -> None:
    baseline = load_pubmed_baseline_config(
        "configs/baseline/pubmed_gcn_contextual.yaml"
    )
    search = load_pubmed_feasibility_config(
        "configs/search/pubmed_resource_aware_feasibility.yaml"
    )

    assert baseline.dataset.name == "PubMed"
    assert baseline.training.seeds == list(range(2401, 2411))
    assert search.dataset.name == "PubMed"
    assert search.search.search_seeds == [2501]
    assert search.search.candidate_budget == 60
    assert search.search.final_evaluation_seeds == [2601, 2602, 2603]


def test_phase2_revision_config_is_frozen() -> None:
    config = load_revision_guide_config("configs/evaluation/phase2_revision.yaml")

    assert config.protocol.retention_ratios == [0.2, 0.7, 0.9]
    assert config.protocol.search_seeds == list(range(3101, 3116))
    assert config.protocol.hybrid_dataset == "Flickr"
    assert config.protocol.aco_beta == 2.0
    assert config.protocol.candidate_budget == 40
