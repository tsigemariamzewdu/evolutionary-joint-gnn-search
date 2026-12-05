"""Typed configuration for the Phase 1 Cora baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    name: str = "Cora"
    root: str = "data/Planetoid"
    split: str = "public"
    normalize_features: bool = True
    require_undirected: bool = True


@dataclass(frozen=True)
class ModelConfig:
    hidden_channels: int = 16
    dropout: float = 0.5
    add_self_loops: bool = True
    normalize_adjacency: bool = True
    cached_normalization: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 200
    patience: int = 50
    min_delta: float = 0.0
    seeds: list[int] = field(default_factory=lambda: [11, 22, 33, 44, 55])


@dataclass(frozen=True)
class EvaluationConfig:
    inference_warmup: int = 5
    inference_repeats: int = 30


@dataclass(frozen=True)
class OutputConfig:
    root: str = "results/baseline"
    save_checkpoint: bool = False


@dataclass(frozen=True)
class BaselineConfig:
    experiment_name: str = "cora_gcn_public_split"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ConfigSection = TypeVar("ConfigSection")


def _parse_section(cls: type[ConfigSection], raw: Any, name: str) -> ConfigSection:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration section '{name}' must be a mapping.")
    allowed = set(cls.__dataclass_fields__)
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{name}': {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> BaselineConfig:
    """Load YAML strictly so misspelled research settings cannot be ignored."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")

    section_names = {"dataset", "model", "training", "evaluation", "output"}
    top_level_names = set(BaselineConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")

    config = BaselineConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        model=_parse_section(ModelConfig, raw.get("model"), "model"),
        training=_parse_section(TrainingConfig, raw.get("training"), "training"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    validate_config(config)
    return config


def validate_config(config: BaselineConfig) -> None:
    """Reject settings outside the approved Phase 1 protocol or invalid ranges."""

    if config.dataset.name != "Cora":
        raise ValueError("Phase 1 supports only the Cora dataset.")
    if config.dataset.split != "public":
        raise ValueError("Phase 1 uses the approved Planetoid public split.")
    if config.device not in {"cpu", "cuda", "auto"}:
        raise ValueError("device must be one of: cpu, cuda, auto")
    if config.num_threads < 1:
        raise ValueError("num_threads must be at least 1.")
    if config.model.hidden_channels < 1:
        raise ValueError("hidden_channels must be positive.")
    if not 0.0 <= config.model.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1).")
    if config.training.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive.")
    if config.training.weight_decay < 0.0:
        raise ValueError("weight_decay cannot be negative.")
    if config.training.max_epochs < 1:
        raise ValueError("max_epochs must be at least 1.")
    if config.training.patience < 1:
        raise ValueError("patience must be at least 1.")
    if config.training.min_delta < 0.0:
        raise ValueError("min_delta cannot be negative.")
    if not config.training.seeds or len(config.training.seeds) != len(set(config.training.seeds)):
        raise ValueError("seeds must be a non-empty list of unique integers.")
    if not all(isinstance(seed, int) and seed >= 0 for seed in config.training.seeds):
        raise ValueError("each seed must be a non-negative integer.")
    if config.evaluation.inference_warmup < 0:
        raise ValueError("inference_warmup cannot be negative.")
    if config.evaluation.inference_repeats < 1:
        raise ValueError("inference_repeats must be at least 1.")
