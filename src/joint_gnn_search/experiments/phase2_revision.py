"""Run one D-022 cosine-forest/Pareto/ACO revision cell."""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch

from joint_gnn_search.config import (
    DatasetConfig,
    RevisionGuideConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_revision_guide_config,
)
from joint_gnn_search.data.citeseer import load_citeseer
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.data.flickr import load_flickr
from joint_gnn_search.data.pubmed import load_pubmed
from joint_gnn_search.experiments.reporting import (
    collect_environment,
    create_unique_output_directory,
    write_json_atomic,
)
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.metrics.oversmoothing import normalized_dirichlet_energy
from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_macs,
    iter_architecture_specs,
    revision_guide_macs,
)
from joint_gnn_search.search.connectivity_ablation import pack_mask, unpack_mask
from joint_gnn_search.search.joint import JointSpec
from joint_gnn_search.search.revision_guide import (
    AcoParameters,
    revision_pareto_search,
)
from joint_gnn_search.sparsification.edges import (
    cosine_edge_scores,
    retained_edge_count,
    unique_undirected_edges,
)
from joint_gnn_search.sparsification.representations import (
    DirectMaskSpec,
    decode_direct,
    minmax_scores,
)
from joint_gnn_search.training.reproducibility import (
    configure_reproducibility,
    resolve_device,
)
from joint_gnn_search.training.trainer import (
    evaluate_supervision,
    fit_with_validation,
    measure_inference_latency,
)


DatasetLoader = Callable[[DatasetConfig], tuple[Any, dict[str, Any]]]
CONDITIONS = (
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
)
GUIDANCE = ("ga", "aco")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dataset(name: str) -> tuple[DatasetConfig, DatasetLoader]:
    return {
        "Cora": (DatasetConfig(name="Cora"), load_cora),
        "CiteSeer": (DatasetConfig(name="CiteSeer"), load_citeseer),
        "PubMed": (DatasetConfig(name="PubMed"), load_pubmed),
        "Flickr": (
            DatasetConfig(name="Flickr", root="data/Flickr", split="official"),
            load_flickr,
        ),
    }[name]


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, f"{split}_mask")
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return indices, data.y[indices]


def _training_config(config: SearchTrainingConfig, seed: int) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_epochs=config.max_epochs,
        patience=config.patience,
        min_delta=config.min_delta,
        seeds=[seed],
    )


def _candidate_seed(search_seed: int, specification: JointSpec) -> int:
    payload = (
        str(search_seed)
        + pack_mask(specification.graph.mask)
        + repr(specification.architecture.encode())
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % (2**31)


def _specification(payload: dict[str, Any]) -> JointSpec:
    return JointSpec(
        DirectMaskSpec(
            unpack_mask(
                payload["graph_mask_packed_hex"],
                int(payload["graph_mask_length"]),
            )
        ),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _compact_fit(fit: Any) -> dict[str, Any]:
    return {
        "best_epoch": fit.best_epoch,
        "epochs_completed": fit.epochs_completed,
        "stopped_early": fit.stopped_early,
        "best_validation_loss": fit.best_validation_loss,
        "frozen_train_metrics": fit.frozen_train_metrics,
        "frozen_validation_metrics": fit.frozen_validation_metrics,
        "training_wall_time_seconds": fit.training_wall_time_seconds,
    }


def _mean_std(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "sample_standard_deviation": (
            float(statistics.stdev(values)) if len(values) > 1 else 0.0
        ),
    }


def _validate_cell(
    config: RevisionGuideConfig,
    dataset_name: str,
    condition: str,
    guidance: str,
    retention_ratio: float,
) -> None:
    protocol = config.protocol
    if dataset_name not in protocol.datasets:
        raise ValueError("Dataset is outside D-022.")
    if condition not in protocol.conditions:
        raise ValueError("Condition is outside D-022.")
    if guidance not in GUIDANCE:
        raise ValueError("Guidance must be 'ga' or 'aco'.")
    if retention_ratio not in protocol.retention_ratios:
        raise ValueError("Retention is outside the frozen D-022 budgets.")
    if guidance == "aco" and not (
        dataset_name == protocol.hybrid_dataset
        and condition == "full_repaired_joint"
        and retention_ratio == protocol.hybrid_retention_ratio
    ):
        raise ValueError("ACO is frozen only for Flickr repaired joint search at 20% retention.")
    if retention_ratio == protocol.hybrid_retention_ratio and not (
        dataset_name == protocol.hybrid_dataset
        and condition == "full_repaired_joint"
    ):
        raise ValueError("The 20% retention boundary is frozen only for repaired Flickr search.")
    if retention_ratio == protocol.secondary_retention_ratio and condition != "full_repaired_joint":
        raise ValueError("Only repaired joint search runs the secondary 90% retention budget.")
    if retention_ratio == protocol.ablation_retention_ratio and guidance != "ga":
        raise ValueError("The component ablation uses standard GA guidance.")


def run_cell(
    config: RevisionGuideConfig,
    config_path: str | Path,
    dataset_name: str,
    condition: str,
    guidance: str = "ga",
    retention_ratio: float = 0.7,
    seeds: list[int] | None = None,
    smoke: bool = False,
) -> Path:
    _validate_cell(config, dataset_name, condition, guidance, retention_ratio)
    selected_seeds = list(config.protocol.search_seeds if seeds is None else seeds)
    if any(seed not in config.protocol.search_seeds for seed in selected_seeds):
        raise ValueError("Search seed is outside the frozen 3101--3115 set.")
    candidate_training = config.candidate_training
    final_training = config.final_training
    evaluation = config.evaluation
    protocol = config.protocol
    if smoke:
        selected_seeds = [selected_seeds[0]]
        candidate_training = replace(candidate_training, max_epochs=2, patience=2)
        final_training = replace(final_training, max_epochs=2, patience=2)
        evaluation = replace(evaluation, inference_warmup=1, inference_repeats=2)
        protocol = replace(protocol, candidate_budget=6, population_size=4)

    device = resolve_device(config.device)
    experiment_id = (
        f"{dataset_name.lower()}_{condition}_{guidance}_r{retention_ratio:.1f}"
        f"{'_smoke' if smoke else ''}_{_timestamp()}"
    )
    output_directory = create_unique_output_directory(config.output.root, experiment_id)
    write_json_atomic(
        output_directory / "resolved_config.json",
        {
            "config": config.to_dict(),
            "source_config": str(config_path),
            "source_config_sha256": _sha256(config_path),
            "decision": "D-022",
            "dataset": dataset_name,
            "condition": condition,
            "guidance": guidance,
            "retention_ratio": retention_ratio,
            "seeds": selected_seeds,
            "protocol_mode": "smoke_no_test" if smoke else "locked_test_once",
        },
    )

    dataset_config, loader = _dataset(dataset_name)
    data, dataset_statistics = loader(dataset_config)
    original_edge_index = data.edge_index.detach().clone()
    unique_edges = unique_undirected_edges(original_edge_index)
    uses_backbone = condition in {"sparsification_only", "full_repaired_joint"}
    cosine_priority = (
        minmax_scores(cosine_edge_scores(unique_edges, data.x))
        if uses_backbone
        else torch.zeros(unique_edges.shape[0], dtype=torch.float64)
    )
    original_graph_metrics = graph_structure_metrics(
        original_edge_index,
        data.num_nodes,
        unique_edges.shape[0],
    )
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    fixed_architecture = ArchitectureSpec(
        ("gcn", "gcn"),
        protocol.fixed_hidden_channels,
        protocol.fixed_dropout,
        False,
    )
    objective_edges = (
        unique_edges.shape[0]
        if condition == "architecture_only"
        else retained_edge_count(unique_edges.shape[0], retention_ratio)
    )
    guide_mac_reference = revision_guide_macs(
        fixed_architecture,
        data.num_nodes,
        int(objective_edges),
    )
    allowed_architectures = tuple(
        specification
        for specification in iter_architecture_specs()
        if revision_guide_macs(
            specification,
            data.num_nodes,
            int(objective_edges),
        )
        <= guide_mac_reference
    )
    detailed_mac_reference = architecture_macs(
        fixed_architecture,
        int(original_edge_index.shape[1])
        if condition == "architecture_only"
        else 2 * int(objective_edges),
        data.num_nodes,
        data.num_features,
        dataset_statistics["num_classes"],
    )["message_passing_macs"]
    aco_parameters = AcoParameters(
        evaporation=protocol.aco_evaporation,
        deposit=protocol.aco_deposit,
        alpha=protocol.aco_alpha,
        beta=protocol.aco_beta,
        resample_fraction=protocol.aco_resample_fraction,
        minimum_pheromone=protocol.aco_min_pheromone,
        maximum_pheromone=protocol.aco_max_pheromone,
    )
    records: list[dict[str, Any]] = []

    for search_seed in selected_seeds:

        def evaluator(specification: JointSpec) -> dict[str, Any]:
            graph = decode_direct(specification.graph, unique_edges, data.num_nodes)
            graph_edge_index = graph.edge_index.to(device)
            candidate_seed = _candidate_seed(search_seed, specification)
            candidate_guide_macs = revision_guide_macs(
                specification.architecture,
                data.num_nodes,
                graph.retained_unique_edges,
            )
            configure_reproducibility(
                candidate_seed,
                config.deterministic,
                config.num_threads,
            )
            model = ConfigurableGNN(
                data.num_features,
                dataset_statistics["num_classes"],
                specification.architecture,
            ).to(device)
            try:
                fit = fit_with_validation(
                    model,
                    data.x,
                    graph_edge_index,
                    train_indices,
                    train_targets,
                    validation_indices,
                    validation_targets,
                    dataset_statistics["num_classes"],
                    _training_config(candidate_training, candidate_seed),
                )
                validation_accuracy = float(
                    fit.frozen_validation_metrics["accuracy"]
                )
                return {
                    "status": "completed",
                    "objectives": [1.0 - validation_accuracy, candidate_guide_macs],
                    "validation_accuracy": validation_accuracy,
                    "guide_macs": candidate_guide_macs,
                    "candidate_seed": candidate_seed,
                    "fit": _compact_fit(fit),
                }
            except Exception as error:
                return {
                    "status": "failed",
                    "objectives": [1e30, 1e30],
                    "validation_accuracy": 0.0,
                    "guide_macs": candidate_guide_macs,
                    "candidate_seed": candidate_seed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }

        configure_reproducibility(search_seed, config.deterministic, config.num_threads)
        started = time.perf_counter()
        outcome = revision_pareto_search(
            evaluator=evaluator,
            condition=condition,
            guidance=guidance,
            unique_edges=unique_edges,
            num_nodes=data.num_nodes,
            cosine_priority=cosine_priority,
            retention_ratio=retention_ratio,
            fixed_architecture=fixed_architecture,
            mac_reference=guide_mac_reference,
            seed=search_seed,
            budget=protocol.candidate_budget,
            population_size=protocol.population_size,
            tournament_size=protocol.tournament_size,
            crossover_probability=protocol.crossover_probability,
            architecture_mutation_probability=protocol.architecture_mutation_probability,
            graph_mutation_probability=protocol.graph_mutation_probability,
            allowed_architectures=allowed_architectures,
            aco_parameters=aco_parameters,
        )
        search_wall_time = time.perf_counter() - started
        selected = _specification(outcome.selected_compromise["specification"])
        final_graph = decode_direct(selected.graph, unique_edges, data.num_nodes)
        final_edge_index = final_graph.edge_index.to(device)
        final_seed = search_seed
        configure_reproducibility(final_seed, config.deterministic, config.num_threads)
        final_model = ConfigurableGNN(
            data.num_features,
            dataset_statistics["num_classes"],
            selected.architecture,
        ).to(device)
        final_fit = fit_with_validation(
            final_model,
            data.x,
            final_edge_index,
            train_indices,
            train_targets,
            validation_indices,
            validation_targets,
            dataset_statistics["num_classes"],
            _training_config(final_training, final_seed),
        )
        graph_metrics = graph_structure_metrics(
            final_edge_index,
            data.num_nodes,
            unique_edges.shape[0],
        )
        detailed_cost = architecture_macs(
            selected.architecture,
            int(final_edge_index.shape[1]),
            data.num_nodes,
            data.num_features,
            dataset_statistics["num_classes"],
        )
        selected_guide_macs = revision_guide_macs(
            selected.architecture,
            data.num_nodes,
            final_graph.retained_unique_edges,
        )
        final_model.eval()
        with torch.no_grad():
            _, embeddings = final_model.forward_with_embeddings(data.x, final_edge_index)
        record: dict[str, Any] = {
            "decision": "D-022",
            "dataset": dataset_name,
            "condition": condition,
            "guidance": guidance,
            "retention_ratio": retention_ratio,
            "search_seed": search_seed,
            "final_seed": final_seed,
            "search_wall_time_seconds": search_wall_time,
            "search": outcome.to_dict(),
            "selected_specification": outcome.selected_compromise["specification"],
            "selected_objectives": outcome.selected_compromise["objectives"],
            "selected_compromise_score": outcome.selected_compromise[
                "compromise_score"
            ],
            "fit": final_fit.to_dict(),
            "graph": graph_metrics,
            "original_graph": original_graph_metrics,
            "cosine_backbone_edges": outcome.backbone_edges,
            "minimum_feasible_retention": (
                outcome.backbone_edges / unique_edges.shape[0]
                if outcome.backbone_edges
                else 0.0
            ),
            "guide_macs": selected_guide_macs,
            "guide_mac_reference": guide_mac_reference,
            "macs": detailed_cost,
            "message_passing_mac_reference": detailed_mac_reference,
            "allowed_architecture_count": len(allowed_architectures),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in final_model.parameters()
                if parameter.requires_grad
            ),
            "normalized_dirichlet_energy": normalized_dirichlet_energy(
                embeddings,
                original_edge_index,
            ),
            "test_metric_evaluations": 0,
        }
        write_json_atomic(
            output_directory / f"seed_{search_seed}_pretest.json",
            {
                "decision": "D-022",
                "dataset": dataset_name,
                "condition": condition,
                "guidance": guidance,
                "retention_ratio": retention_ratio,
                "search_seed": search_seed,
                "final_seed": final_seed,
                "selected_specification": outcome.selected_compromise[
                    "specification"
                ],
                "selected_objectives": outcome.selected_compromise["objectives"],
                "selected_compromise_score": outcome.selected_compromise[
                    "compromise_score"
                ],
                "graph": graph_metrics,
                "cosine_backbone_edges": outcome.backbone_edges,
                "guide_mac_reference": guide_mac_reference,
                "allowed_architecture_count": len(allowed_architectures),
            },
        )
        if not smoke:
            test_indices, test_targets = _supervision(data, "test")
            record["locked_test_metrics"] = evaluate_supervision(
                final_model,
                data.x,
                final_edge_index,
                test_indices,
                test_targets,
                dataset_statistics["num_classes"],
            )
            record["test_metric_evaluations"] = 1
        record["inference_latency"] = measure_inference_latency(
            final_model,
            data.x,
            final_edge_index,
            evaluation.inference_warmup,
            evaluation.inference_repeats,
        )
        records.append(record)
        write_json_atomic(output_directory / f"seed_{search_seed}.json", record)

    summary: dict[str, Any] = {
        "runs": len(records),
        "validation_accuracy": _mean_std(
            [record["fit"]["frozen_validation_metrics"]["accuracy"] for record in records]
        ),
        "retained_edge_ratio": _mean_std(
            [record["graph"]["retained_edge_ratio"] for record in records]
        ),
        "guide_macs": _mean_std([float(record["guide_macs"]) for record in records]),
        "dirichlet_energy": _mean_std(
            [record["normalized_dirichlet_energy"] for record in records]
        ),
    }
    if not smoke:
        summary["test_accuracy"] = _mean_std(
            [record["locked_test_metrics"]["accuracy"] for record in records]
        )
        summary["test_macro_f1"] = _mean_std(
            [record["locked_test_metrics"]["macro_f1"] for record in records]
        )
    write_json_atomic(
        output_directory / "manifest.json",
        {
            "experiment_id": experiment_id,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_mode": "smoke_no_test" if smoke else "locked_test_once",
            "test_metrics_used_for_training_or_selection": False,
            "dataset": dataset_statistics,
            "original_graph": original_graph_metrics,
            "condition": condition,
            "guidance": guidance,
            "retention_ratio": retention_ratio,
            "guide_mac_reference": guide_mac_reference,
            "message_passing_mac_reference": detailed_mac_reference,
            "allowed_architecture_count": len(allowed_architectures),
            "summary": summary,
            "environment": collect_environment(),
        },
    )
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/evaluation/phase2_revision.yaml",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["Cora", "CiteSeer", "PubMed", "Flickr"],
    )
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--guidance", choices=GUIDANCE, default="ga")
    parser.add_argument("--retention", type=float, choices=[0.2, 0.7, 0.9], default=0.7)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_revision_guide_config(arguments.config)
    output_directory = run_cell(
        config,
        arguments.config,
        arguments.dataset,
        arguments.condition,
        guidance=arguments.guidance,
        retention_ratio=arguments.retention,
        seeds=arguments.seed,
        smoke=arguments.smoke,
    )
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
