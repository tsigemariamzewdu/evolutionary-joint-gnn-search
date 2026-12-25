"""Flickr must reach every experiment with its published, unscaled features."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from joint_gnn_search.data.flickr import FLICKR_DATASET_CONFIG, load_flickr
from joint_gnn_search.experiments import (
    phase2_revision,
    resubmission_ablation,
    resubmission_baselines,
)


EXPERIMENTS = [phase2_revision, resubmission_ablation, resubmission_baselines]
RAW_FEATURES = Path("data/Flickr/raw/feats.npy")


@pytest.mark.parametrize("module", EXPERIMENTS)
def test_every_experiment_requests_raw_flickr_features(module) -> None:
    config, loader = module._dataset("Flickr")
    assert config == FLICKR_DATASET_CONFIG
    assert config.normalize_features is False
    assert loader is load_flickr


@pytest.mark.parametrize("module", EXPERIMENTS)
@pytest.mark.parametrize("name", ["Cora", "CiteSeer", "PubMed"])
def test_planetoid_preprocessing_is_unchanged(module, name: str) -> None:
    config, _ = module._dataset(name)
    assert config.normalize_features is True


def test_loader_rejects_row_normalization_before_reading_data() -> None:
    with pytest.raises(ValueError, match="raw features"):
        load_flickr(replace(FLICKR_DATASET_CONFIG, normalize_features=True))


@pytest.mark.skipif(not RAW_FEATURES.is_file(), reason="Flickr is not downloaded")
def test_loaded_features_equal_the_published_file() -> None:
    data, statistics = load_flickr(FLICKR_DATASET_CONFIG)
    published = torch.from_numpy(np.load(RAW_FEATURES)).to(torch.float)
    assert statistics["normalize_features"] is False
    assert torch.equal(data.x, published)
