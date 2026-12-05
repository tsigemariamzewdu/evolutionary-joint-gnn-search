from pathlib import Path

import pytest

from joint_gnn_search.config import load_config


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
