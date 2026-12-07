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
class SparsificationProtocolConfig:
    methods: list[str] = field(default_factory=lambda: ["random", "cosine", "jaccard"])
    retention_ratios: list[float] = field(
        default_factory=lambda: [1.0, 0.9, 0.75, 0.5, 0.25, 0.1]
    )
    random_seeds: list[int] = field(default_factory=lambda: [101, 202, 303, 404, 505])
    rounding: str = "half_up"
    preserve_connectivity: bool = False
    transductive_all_node_features: bool = True
    transductive_full_topology: bool = True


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


@dataclass(frozen=True)
class SparsificationExperimentConfig:
    experiment_name: str = "cora_reference_sparsification"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sparsification: SparsificationProtocolConfig = field(
        default_factory=SparsificationProtocolConfig
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/sparsification")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchitectureValidationConfig:
    experiment_name: str = "cora_architecture_space_validation"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    seed: int = 311
    expected_specifications: int = 2025
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/architecture_validation")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SearchTrainingConfig:
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 60
    patience: int = 15
    min_delta: float = 0.0


@dataclass(frozen=True)
class ArchitectureSearchProtocolConfig:
    methods: list[str] = field(default_factory=lambda: ["evolution", "random"])
    search_seeds: list[int] = field(default_factory=lambda: [401, 402, 403])
    candidate_budget: int = 40
    population_size: int = 10
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    mutation_probability: float = 0.2
    final_evaluation_seeds: list[int] = field(
        default_factory=lambda: [501, 502, 503]
    )


@dataclass(frozen=True)
class ArchitectureSearchExperimentConfig:
    experiment_name: str = "cora_architecture_search"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    candidate_training: SearchTrainingConfig = field(default_factory=SearchTrainingConfig)
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    search: ArchitectureSearchProtocolConfig = field(
        default_factory=ArchitectureSearchProtocolConfig
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/architecture_search")
    )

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


def load_sparsification_config(path: str | Path) -> SparsificationExperimentConfig:
    """Load the frozen Phase 2 sparsification protocol strictly."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")

    section_names = {
        "dataset",
        "model",
        "training",
        "sparsification",
        "evaluation",
        "output",
    }
    top_level_names = set(SparsificationExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")

    config = SparsificationExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        model=_parse_section(ModelConfig, raw.get("model"), "model"),
        training=_parse_section(TrainingConfig, raw.get("training"), "training"),
        sparsification=_parse_section(
            SparsificationProtocolConfig, raw.get("sparsification"), "sparsification"
        ),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    validate_sparsification_config(config)
    return config


def load_architecture_validation_config(
    path: str | Path,
) -> ArchitectureValidationConfig:
    """Load the frozen Phase 3 exhaustive validation configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {"dataset", "output"}
    top_level_names = set(ArchitectureValidationConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ArchitectureValidationConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    if config.dataset.name != "Cora" or config.dataset.split != "public":
        raise ValueError("Phase 3 validation uses the approved Cora public split.")
    if config.device != "cpu" or config.num_threads != 1:
        raise ValueError("Phase 3 exhaustive validation is frozen to one CPU thread.")
    if not config.deterministic or config.seed != 311:
        raise ValueError("Phase 3 exhaustive validation uses deterministic seed 311.")
    if config.expected_specifications != 2025:
        raise ValueError("Phase 3 expects exactly 2,025 legal specifications.")
    return config


def load_architecture_search_config(
    path: str | Path,
) -> ArchitectureSearchExperimentConfig:
    """Load the frozen Phase 4 matched-search protocol."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset",
        "candidate_training",
        "final_training",
        "search",
        "evaluation",
        "output",
    }
    top_level_names = set(ArchitectureSearchExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ArchitectureSearchExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        candidate_training=_parse_section(
            SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"
        ),
        final_training=_parse_section(
            SearchTrainingConfig, raw.get("final_training"), "final_training"
        ),
        search=_parse_section(
            ArchitectureSearchProtocolConfig, raw.get("search"), "search"
        ),
        evaluation=_parse_section(
            EvaluationConfig, raw.get("evaluation"), "evaluation"
        ),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = ArchitectureSearchExperimentConfig()
    if config.dataset.name != "Cora" or config.dataset.split != "public":
        raise ValueError("Phase 4 uses the approved Cora public split.")
    if config.device != "cpu" or config.num_threads != 1 or not config.deterministic:
        raise ValueError("Phase 4 is frozen to deterministic one-thread CPU execution.")
    if config.candidate_training != expected.candidate_training:
        raise ValueError("Phase 4 candidate-training fidelity differs from D-012.")
    if config.final_training != expected.final_training:
        raise ValueError("Phase 4 final-training protocol differs from D-012.")
    if config.search != expected.search:
        raise ValueError("Phase 4 search protocol differs from D-012.")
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


def validate_sparsification_config(config: SparsificationExperimentConfig) -> None:
    """Reject deviations from the explicitly approved Phase 2 protocol."""

    validate_config(
        BaselineConfig(
            experiment_name=config.experiment_name,
            device=config.device,
            deterministic=config.deterministic,
            num_threads=config.num_threads,
            dataset=config.dataset,
            model=config.model,
            training=config.training,
            evaluation=config.evaluation,
            output=config.output,
        )
    )
    protocol = config.sparsification
    if protocol.methods != ["random", "cosine", "jaccard"]:
        raise ValueError("Phase 2 methods must be random, cosine, and jaccard in order.")
    if protocol.retention_ratios != [1.0, 0.9, 0.75, 0.5, 0.25, 0.1]:
        raise ValueError("Phase 2 retention ratios must match the approved grid.")
    if protocol.random_seeds != [101, 202, 303, 404, 505]:
        raise ValueError("Phase 2 random seeds must match the approved grid.")
    if config.training.seeds != [11, 22, 33, 44, 55]:
        raise ValueError("Phase 2 model seeds must match the approved grid.")
    if protocol.rounding != "half_up":
        raise ValueError("Phase 2 uses deterministic half-up retention rounding.")
    if protocol.preserve_connectivity:
        raise ValueError("Phase 2 measures connectivity outcomes without repairing them.")
    if not protocol.transductive_all_node_features:
        raise ValueError("Phase 2 declares transductive all-node feature scoring.")
    if not protocol.transductive_full_topology:
        raise ValueError("Phase 2 declares transductive full-topology scoring.")
