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


@dataclass(frozen=True)
class GraphSearchProtocolConfig:
    representations: list[str] = field(default_factory=lambda: ["direct", "compact"])
    methods: list[str] = field(default_factory=lambda: ["evolution", "random"])
    search_seeds: list[int] = field(default_factory=lambda: [601, 602, 603])
    candidate_budget: int = 40
    population_size: int = 10
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    mutation_probability: float = 0.2
    direct_mutation_probability: float = 0.01
    minimum_retention: float = 0.1
    maximum_retention: float = 0.9
    preserve_connectivity: bool = False
    final_evaluation_seeds: list[int] = field(default_factory=lambda: [701, 702, 703])


@dataclass(frozen=True)
class GraphSearchExperimentConfig:
    experiment_name: str = "cora_graph_representation_search"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    candidate_training: SearchTrainingConfig = field(default_factory=SearchTrainingConfig)
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    search: GraphSearchProtocolConfig = field(default_factory=GraphSearchProtocolConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/graph_search")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JointSearchProtocolConfig:
    conditions: list[str] = field(
        default_factory=lambda: [
            "joint_evolution",
            "joint_random",
            "graph_only",
            "architecture_only",
            "sequential",
        ]
    )
    search_seeds: list[int] = field(default_factory=lambda: [801, 802, 803])
    candidate_budget: int = 40
    sequential_graph_budget: int = 20
    sequential_architecture_budget: int = 20
    population_size: int = 10
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    architecture_mutation_probability: float = 0.2
    direct_mutation_probability: float = 0.01
    final_evaluation_seeds: list[int] = field(default_factory=lambda: [901, 902, 903])


@dataclass(frozen=True)
class JointSearchExperimentConfig:
    experiment_name: str = "cora_joint_graph_architecture_search"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    candidate_training: SearchTrainingConfig = field(default_factory=SearchTrainingConfig)
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    search: JointSearchProtocolConfig = field(default_factory=JointSearchProtocolConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/joint_search")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceAwareSearchProtocolConfig:
    methods: list[str] = field(
        default_factory=lambda: ["pareto_evolution", "pareto_random"]
    )
    constraint_names: list[str] = field(default_factory=lambda: ["high", "wide"])
    minimum_retentions: list[float] = field(default_factory=lambda: [0.7, 0.5])
    maximum_retention: float = 0.95
    search_seeds: list[int] = field(default_factory=lambda: [1001, 1002, 1003])
    candidate_budget: int = 60
    population_size: int = 12
    crossover_probability: float = 0.8
    architecture_mutation_probability: float = 0.2
    swap_fraction: float = 0.005
    hypervolume_reference: list[float] = field(
        default_factory=lambda: [2.5, 1.0, 10.0]
    )
    final_evaluation_seeds: list[int] = field(
        default_factory=lambda: [1101, 1102, 1103]
    )
    fidelity_sample_size: int = 12
    fidelity_seed: int = 1201
    low_fidelity_epochs: int = 30
    high_fidelity_epochs: int = 120


@dataclass(frozen=True)
class ResourceAwareExperimentConfig:
    experiment_name: str = "cora_resource_aware_joint_search"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 1
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    candidate_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=80, patience=20)
    )
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    search: ResourceAwareSearchProtocolConfig = field(
        default_factory=ResourceAwareSearchProtocolConfig
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/resource_aware_search")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UGSProtocolConfig:
    mask_learning_rate: float = 0.01
    mask_epochs: int = 200
    mask_patience: int = 50
    per_round_edge_prune_fraction: float = 0.05
    per_round_weight_prune_fraction: float = 0.2
    default_edge_l1: float = 0.01
    default_weight_l1: float = 0.01
    large_graph_edge_l1: float = 1e-6
    large_graph_weight_l1: float = 1e-3


@dataclass(frozen=True)
class ResubmissionBaselineProtocolConfig:
    datasets: list[str] = field(
        default_factory=lambda: ["Cora", "CiteSeer", "PubMed", "Flickr"]
    )
    methods: list[str] = field(
        default_factory=lambda: [
            "full_gcn",
            "full_gat",
            "full_sage",
            "random_pruning",
            "dropedge",
            "ugs",
        ]
    )
    retention_ratios: list[float] = field(default_factory=lambda: [0.7, 0.9])
    hidden_channels: int = 64
    dropout: float = 0.5


@dataclass(frozen=True)
class ResubmissionBaselineConfig:
    experiment_name: str = "comparative_strong_baselines"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 4
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            seeds=list(range(3101, 3116)),
        )
    )
    protocol: ResubmissionBaselineProtocolConfig = field(
        default_factory=ResubmissionBaselineProtocolConfig
    )
    ugs: UGSProtocolConfig = field(default_factory=UGSProtocolConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/evaluation_baselines")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConnectivityAblationProtocolConfig:
    datasets: list[str] = field(
        default_factory=lambda: ["Cora", "CiteSeer", "PubMed", "Flickr"]
    )
    conditions: list[str] = field(
        default_factory=lambda: [
            "architecture_only",
            "sparsification_only",
            "joint_without_repair",
            "full_repaired_joint",
        ]
    )
    search_seeds: list[int] = field(default_factory=lambda: list(range(3101, 3116)))
    retention_ratios: list[float] = field(default_factory=lambda: [0.7, 0.9])
    ablation_retention_ratio: float = 0.7
    candidate_budget: int = 40
    population_size: int = 10
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.8
    architecture_mutation_probability: float = 0.2
    graph_mutation_probability: float = 0.01
    fixed_hidden_channels: int = 64
    fixed_dropout: float = 0.5


@dataclass(frozen=True)
class ConnectivityAblationConfig:
    experiment_name: str = "comparative_connectivity_ablation"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 4
    candidate_training: SearchTrainingConfig = field(default_factory=SearchTrainingConfig)
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    protocol: ConnectivityAblationProtocolConfig = field(
        default_factory=ConnectivityAblationProtocolConfig
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/evaluation_ablation")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RevisionGuideProtocolConfig:
    """Frozen D-022 cosine/Pareto/ACO revision protocol."""

    datasets: list[str] = field(
        default_factory=lambda: ["Cora", "CiteSeer", "PubMed", "Flickr"]
    )
    conditions: list[str] = field(
        default_factory=lambda: [
            "architecture_only",
            "sparsification_only",
            "joint_without_repair",
            "full_repaired_joint",
        ]
    )
    search_seeds: list[int] = field(default_factory=lambda: list(range(3101, 3116)))
    retention_ratios: list[float] = field(default_factory=lambda: [0.2, 0.7, 0.9])
    ablation_retention_ratio: float = 0.7
    secondary_retention_ratio: float = 0.9
    hybrid_dataset: str = "Flickr"
    hybrid_retention_ratio: float = 0.2
    candidate_budget: int = 40
    population_size: int = 10
    tournament_size: int = 3
    crossover_probability: float = 0.8
    architecture_mutation_probability: float = 0.2
    graph_mutation_probability: float = 0.01
    fixed_hidden_channels: int = 64
    fixed_dropout: float = 0.5
    aco_evaporation: float = 0.2
    aco_deposit: float = 1.0
    aco_alpha: float = 1.0
    aco_beta: float = 2.0
    aco_resample_fraction: float = 0.1
    aco_min_pheromone: float = 0.05
    aco_max_pheromone: float = 10.0


@dataclass(frozen=True)
class RevisionGuideConfig:
    experiment_name: str = "phase2_cosine_pareto_aco_revision"
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 4
    candidate_training: SearchTrainingConfig = field(default_factory=SearchTrainingConfig)
    final_training: SearchTrainingConfig = field(
        default_factory=lambda: SearchTrainingConfig(max_epochs=200, patience=50)
    )
    protocol: RevisionGuideProtocolConfig = field(
        default_factory=RevisionGuideProtocolConfig
    )
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(
        default_factory=lambda: OutputConfig(root="results/phase2_revision")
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


def load_resubmission_baseline_config(
    path: str | Path,
) -> ResubmissionBaselineConfig:
    """Load and validate the pre-result strong-baseline protocol."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {"training", "protocol", "ugs", "evaluation", "output"}
    top_level_names = set(ResubmissionBaselineConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ResubmissionBaselineConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        training=_parse_section(TrainingConfig, raw.get("training"), "training"),
        protocol=_parse_section(
            ResubmissionBaselineProtocolConfig,
            raw.get("protocol"),
            "protocol",
        ),
        ugs=_parse_section(UGSProtocolConfig, raw.get("ugs"), "ugs"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = ResubmissionBaselineConfig()
    if config != expected:
        raise ValueError(
            "Baseline configuration differs from frozen comparative decision D-020."
        )
    return config


def load_connectivity_ablation_config(path: str | Path) -> ConnectivityAblationConfig:
    """Load the frozen four-row comparative ablation."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "candidate_training",
        "final_training",
        "protocol",
        "evaluation",
        "output",
    }
    top_level_names = set(ConnectivityAblationConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ConnectivityAblationConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        candidate_training=_parse_section(
            SearchTrainingConfig,
            raw.get("candidate_training"),
            "candidate_training",
        ),
        final_training=_parse_section(
            SearchTrainingConfig,
            raw.get("final_training"),
            "final_training",
        ),
        protocol=_parse_section(
            ConnectivityAblationProtocolConfig,
            raw.get("protocol"),
            "protocol",
        ),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    if config != ConnectivityAblationConfig():
        raise ValueError("Connectivity ablation differs from frozen decision D-020.")
    return config


def load_revision_guide_config(path: str | Path) -> RevisionGuideConfig:
    """Load and validate the D-022 mathematical-rigor and ACO protocol."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "candidate_training",
        "final_training",
        "protocol",
        "evaluation",
        "output",
    }
    top_level_names = set(RevisionGuideConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = RevisionGuideConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        candidate_training=_parse_section(
            SearchTrainingConfig,
            raw.get("candidate_training"),
            "candidate_training",
        ),
        final_training=_parse_section(
            SearchTrainingConfig,
            raw.get("final_training"),
            "final_training",
        ),
        protocol=_parse_section(
            RevisionGuideProtocolConfig,
            raw.get("protocol"),
            "protocol",
        ),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    if config != RevisionGuideConfig():
        raise ValueError("Revision-guide configuration differs from approved D-022.")
    return config


def load_citeseer_baseline_config(path: str | Path) -> BaselineConfig:
    """Load the frozen post-confirmation CiteSeer GCN reference protocol."""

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
    expected = BaselineConfig(
        experiment_name="citeseer_gcn_contextual_baseline",
        dataset=DatasetConfig(name="CiteSeer"),
        training=TrainingConfig(seeds=list(range(2301, 2311))),
        output=OutputConfig(root="results/baseline_confirmation"),
    )
    if config != expected:
        raise ValueError("CiteSeer contextual GCN configuration differs from D-017.")
    return config


def load_pubmed_baseline_config(path: str | Path) -> BaselineConfig:
    """Load the frozen ten-seed PubMed GCN contextual protocol."""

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
    expected = BaselineConfig(
        experiment_name="pubmed_gcn_contextual_baseline",
        dataset=DatasetConfig(name="PubMed"),
        training=TrainingConfig(seeds=list(range(2401, 2411))),
        output=OutputConfig(root="results/baseline_confirmation"),
    )
    if config != expected:
        raise ValueError("PubMed contextual GCN configuration differs from D-018.")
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


def load_graph_search_config(path: str | Path) -> GraphSearchExperimentConfig:
    """Load the approved Phase 5 graph-representation search protocol strictly."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset", "model", "candidate_training", "final_training", "search",
        "evaluation", "output",
    }
    top_level_names = set(GraphSearchExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = GraphSearchExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        model=_parse_section(ModelConfig, raw.get("model"), "model"),
        candidate_training=_parse_section(SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"),
        final_training=_parse_section(SearchTrainingConfig, raw.get("final_training"), "final_training"),
        search=_parse_section(GraphSearchProtocolConfig, raw.get("search"), "search"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = GraphSearchExperimentConfig()
    if config.dataset.name != "Cora" or config.dataset.split != "public":
        raise ValueError("Phase 5 uses the approved Cora public split.")
    if config.device != "cpu" or config.num_threads != 1 or not config.deterministic:
        raise ValueError("Phase 5 is frozen to deterministic one-thread CPU execution.")
    if config.model != expected.model:
        raise ValueError("Phase 5 keeps the approved Phase 1 GCN fixed.")
    if config.candidate_training != expected.candidate_training or config.final_training != expected.final_training:
        raise ValueError("Phase 5 training fidelity differs from D-013.")
    if config.search != expected.search:
        raise ValueError("Phase 5 search protocol differs from D-013.")
    return config


def load_joint_search_config(path: str | Path) -> JointSearchExperimentConfig:
    """Load the approved Phase 6 matched joint-search protocol strictly."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset", "candidate_training", "final_training", "search",
        "evaluation", "output",
    }
    top_level_names = set(JointSearchExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = JointSearchExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        candidate_training=_parse_section(SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"),
        final_training=_parse_section(SearchTrainingConfig, raw.get("final_training"), "final_training"),
        search=_parse_section(JointSearchProtocolConfig, raw.get("search"), "search"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = JointSearchExperimentConfig()
    if config.dataset.name != "Cora" or config.dataset.split != "public":
        raise ValueError("Phase 6 uses the approved Cora public split.")
    if config.device != "cpu" or config.num_threads != 1 or not config.deterministic:
        raise ValueError("Phase 6 is frozen to deterministic one-thread CPU execution.")
    if config.candidate_training != expected.candidate_training or config.final_training != expected.final_training:
        raise ValueError("Phase 6 training fidelity differs from D-014.")
    if config.search != expected.search:
        raise ValueError("Phase 6 search protocol differs from D-014.")
    return config


def load_resource_aware_config(path: str | Path) -> ResourceAwareExperimentConfig:
    """Load the approved Phase 7 Pareto-search protocol strictly."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset", "candidate_training", "final_training", "search",
        "evaluation", "output",
    }
    top_level_names = set(ResourceAwareExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ResourceAwareExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        candidate_training=_parse_section(SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"),
        final_training=_parse_section(SearchTrainingConfig, raw.get("final_training"), "final_training"),
        search=_parse_section(ResourceAwareSearchProtocolConfig, raw.get("search"), "search"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = ResourceAwareExperimentConfig()
    if config.dataset.name != "Cora" or config.dataset.split != "public":
        raise ValueError("Phase 7 development uses Cora's approved public split.")
    if config.device != "cpu" or config.num_threads != 1 or not config.deterministic:
        raise ValueError("Phase 7 is frozen to deterministic one-thread CPU execution.")
    if config.candidate_training != expected.candidate_training or config.final_training != expected.final_training:
        raise ValueError("Phase 7 training fidelity differs from D-015.")
    if config.search != expected.search:
        raise ValueError("Phase 7 search protocol differs from D-015.")
    return config


def load_citeseer_confirmation_config(path: str | Path) -> ResourceAwareExperimentConfig:
    """Load the frozen ten-seed CiteSeer confirmation protocol."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset", "candidate_training", "final_training", "search",
        "evaluation", "output",
    }
    top_level_names = set(ResourceAwareExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ResourceAwareExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        candidate_training=_parse_section(SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"),
        final_training=_parse_section(SearchTrainingConfig, raw.get("final_training"), "final_training"),
        search=_parse_section(ResourceAwareSearchProtocolConfig, raw.get("search"), "search"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = ResourceAwareExperimentConfig(
        experiment_name="citeseer_resource_aware_joint_confirmation",
        dataset=DatasetConfig(name="CiteSeer"),
        search=ResourceAwareSearchProtocolConfig(
            search_seeds=list(range(2001, 2011)),
            final_evaluation_seeds=[2101, 2102, 2103],
            fidelity_seed=2201,
        ),
        output=OutputConfig(root="results/resource_aware_confirmation"),
    )
    if config != expected:
        raise ValueError("CiteSeer confirmation configuration differs from D-016.")
    return config


def load_pubmed_feasibility_config(path: str | Path) -> ResourceAwareExperimentConfig:
    """Load the one-outer-seed frozen-method PubMed feasibility protocol."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    section_names = {
        "dataset", "candidate_training", "final_training", "search",
        "evaluation", "output",
    }
    top_level_names = set(ResourceAwareExperimentConfig.__dataclass_fields__) - section_names
    unknown = set(raw) - section_names - top_level_names
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    config = ResourceAwareExperimentConfig(
        **{key: raw[key] for key in top_level_names if key in raw},
        dataset=_parse_section(DatasetConfig, raw.get("dataset"), "dataset"),
        candidate_training=_parse_section(SearchTrainingConfig, raw.get("candidate_training"), "candidate_training"),
        final_training=_parse_section(SearchTrainingConfig, raw.get("final_training"), "final_training"),
        search=_parse_section(ResourceAwareSearchProtocolConfig, raw.get("search"), "search"),
        evaluation=_parse_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        output=_parse_section(OutputConfig, raw.get("output"), "output"),
    )
    expected = ResourceAwareExperimentConfig(
        experiment_name="pubmed_resource_aware_feasibility",
        dataset=DatasetConfig(name="PubMed"),
        search=ResourceAwareSearchProtocolConfig(
            search_seeds=[2501],
            final_evaluation_seeds=[2601, 2602, 2603],
            fidelity_seed=2701,
        ),
        output=OutputConfig(root="results/resource_aware_feasibility"),
    )
    if config != expected:
        raise ValueError("PubMed feasibility configuration differs from D-018.")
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
