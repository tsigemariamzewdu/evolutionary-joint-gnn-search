"""Run the frozen four-row component ablation for the comparative study."""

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
    ConnectivityAblationConfig,
    DatasetConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_connectivity_ablation_config,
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
)
from joint_gnn_search.search.connectivity_ablation import (
    evolutionary_connectivity_ablation,
    pack_mask,
    unpack_mask,
)
from joint_gnn_search.search.joint import JointSpec
from joint_gnn_search.sparsification.edges import (
    retained_edge_count,
    unique_undirected_edges,
)
from joint_gnn_search.sparsification.representations import (
    DirectMaskSpec,
    EdgeScoreComponents,
    decode_direct,
)
from joint_gnn_search.sparsification.topology_aware import preservation_priority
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


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dataset(name: str) -> tuple[DatasetConfig, DatasetLoader]:
    mapping: dict[str, tuple[DatasetConfig, DatasetLoader]] = {
        "Cora": (DatasetConfig(name="Cora"), load_cora),
        "CiteSeer": (DatasetConfig(name="CiteSeer"), load_citeseer),
        "PubMed": (DatasetConfig(name="PubMed"), load_pubmed),
        "Flickr": (
            DatasetConfig(name="Flickr", root="data/Flickr", split="official"),
            load_flickr,
        ),
    }
    return mapping[name]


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


def run_cell(
    config: ConnectivityAblationConfig,
    config_path: str | Path,
    dataset_name: str,
    condition: str,
    retention_ratio: float | None = None,
    seeds: list[int] | None = None,
    smoke: bool = False,
) -> Path:
    selected_seeds = list(config.protocol.search_seeds if seeds is None else seeds)
    if dataset_name not in config.protocol.datasets:
        raise ValueError("Dataset is outside the frozen ablation.")
    if condition not in config.protocol.conditions:
        raise ValueError("Condition is outside the frozen ablation.")
    if any(seed not in config.protocol.search_seeds for seed in selected_seeds):
        raise ValueError("Search seed is outside the frozen 3101--3115 set.")
    selected_retention = (
        config.protocol.ablation_retention_ratio
        if retention_ratio is None
        else retention_ratio
    )
    if selected_retention not in config.protocol.retention_ratios:
        raise ValueError("Retention must be one of the frozen 0.7/0.9 budgets.")
    if (
        condition != "full_repaired_joint"
        and selected_retention != config.protocol.ablation_retention_ratio
    ):
        raise ValueError("Only the full repaired method runs the secondary 0.9 budget.")
    candidate_training = config.candidate_training
    final_training = config.final_training
    evaluation = config.evaluation
    protocol = config.protocol
    if smoke:
        selected_seeds = [selected_seeds[0]]
        candidate_training = replace(candidate_training, max_epochs=2, patience=2)
        final_training = replace(final_training, max_epochs=2, patience=2)
        evaluation = replace(evaluation, inference_warmup=1, inference_repeats=2)
        protocol = replace(protocol, candidate_budget=6, population_size=4, elite_count=1)

    device = resolve_device(config.device)
    experiment_id = (
        f"{dataset_name.lower()}_{condition}_r{selected_retention:.1f}"
        f"{'_smoke' if smoke else ''}_{_timestamp()}"
    )
    output_directory = create_unique_output_directory(config.output.root, experiment_id)
    write_json_atomic(
        output_directory / "resolved_config.json",
        {
            "config": config.to_dict(),
            "source_config": str(config_path),
            "source_config_sha256": _sha256(config_path),
            "dataset": dataset_name,
            "condition": condition,
            "retention_ratio": selected_retention,
            "seeds": selected_seeds,
            "protocol_mode": "smoke_no_test" if smoke else "locked_test_once",
        },
    )

    dataset_config, loader = _dataset(dataset_name)
    data, dataset_statistics = loader(dataset_config)
    original_edge_index = data.edge_index.detach().clone()
    unique_edges = unique_undirected_edges(original_edge_index)
    if condition in {"sparsification_only", "full_repaired_joint"}:
        components = EdgeScoreComponents.build(unique_edges, data.x, data.num_nodes)
        priority = preservation_priority(components)
    else:
        # These conditions never consult a topology priority. Avoid the costly
        # Flickr score tensors while retaining the shared search API.
        priority = torch.zeros(unique_edges.shape[0], dtype=torch.float32)
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    fixed_architecture = ArchitectureSpec(
        ("gcn", "gcn"),
        protocol.fixed_hidden_channels,
        protocol.fixed_dropout,
        False,
    )
    mac_budget_edges = (
        int(original_edge_index.shape[1])
        if condition == "architecture_only"
        else 2 * retained_edge_count(unique_edges.shape[0], selected_retention)
    )
    message_passing_mac_budget = architecture_macs(
        fixed_architecture,
        mac_budget_edges,
        data.num_nodes,
        data.num_features,
        dataset_statistics["num_classes"],
    )["message_passing_macs"]
    allowed_architectures = tuple(
        specification
        for specification in iter_architecture_specs()
        if architecture_macs(
            specification,
            mac_budget_edges,
            data.num_nodes,
            data.num_features,
            dataset_statistics["num_classes"],
        )["message_passing_macs"]
        <= message_passing_mac_budget
    )
    records = []

    for search_seed in selected_seeds:
        def evaluator(specification: JointSpec) -> dict[str, Any]:
            graph = decode_direct(specification.graph, unique_edges, data.num_nodes)
            graph_edge_index = graph.edge_index.to(device)
            candidate_seed = _candidate_seed(search_seed, specification)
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
                return {
                    "status": "completed",
                    "fitness": fit.best_validation_loss,
                    "candidate_seed": candidate_seed,
                    "fit": _compact_fit(fit),
                }
            except Exception as error:
                return {
                    "status": "failed",
                    "fitness": 1e30,
                    "candidate_seed": candidate_seed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }

        configure_reproducibility(search_seed, config.deterministic, config.num_threads)
        started = time.perf_counter()
        outcome = evolutionary_connectivity_ablation(
            evaluator=evaluator,
            condition=condition,
            unique_edges=unique_edges,
            num_nodes=data.num_nodes,
            priority=priority,
            retention_ratio=selected_retention,
            fixed_architecture=fixed_architecture,
            seed=search_seed,
            budget=protocol.candidate_budget,
            population_size=protocol.population_size,
            elite_count=protocol.elite_count,
            tournament_size=protocol.tournament_size,
            crossover_probability=protocol.crossover_probability,
            architecture_mutation_probability=(
                protocol.architecture_mutation_probability
            ),
            graph_mutation_probability=protocol.graph_mutation_probability,
            allowed_architectures=allowed_architectures,
        )
        search_wall_time = time.perf_counter() - started
        selected = _specification(outcome.best["specification"])
        final_graph = decode_direct(selected.graph, unique_edges, data.num_nodes)
        final_edge_index = final_graph.edge_index.to(device)
        # D-020 pairs each final model with the same 3101--3115 method seed.
        # Candidate initializations remain deterministic hashes inside the run.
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
        cost = architecture_macs(
            selected.architecture,
            int(final_edge_index.shape[1]),
            data.num_nodes,
            data.num_features,
            dataset_statistics["num_classes"],
        )
        final_model.eval()
        with torch.no_grad():
            _, embeddings = final_model.forward_with_embeddings(data.x, final_edge_index)
        record: dict[str, Any] = {
            "condition": condition,
            "retention_ratio": selected_retention,
            "search_seed": search_seed,
            "final_seed": final_seed,
            "search_wall_time_seconds": search_wall_time,
            "search": outcome.to_dict(),
            "selected_specification": outcome.best["specification"],
            "fit": final_fit.to_dict(),
            "graph": graph_metrics,
            "macs": cost,
            "message_passing_mac_budget": message_passing_mac_budget,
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
                "condition": condition,
                "retention_ratio": selected_retention,
                "search_seed": search_seed,
                "final_seed": final_seed,
                "selected_specification": outcome.best["specification"],
                "selected_validation_loss": outcome.best["fitness"],
                "graph": graph_metrics,
                "message_passing_mac_budget": message_passing_mac_budget,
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
            "condition": condition,
            "retention_ratio": selected_retention,
            "message_passing_mac_budget": message_passing_mac_budget,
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
        default="configs/evaluation/connectivity_ablation.yaml",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["Cora", "CiteSeer", "PubMed", "Flickr"],
    )
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--retention", type=float, choices=[0.7, 0.9], default=0.7)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_connectivity_ablation_config(arguments.config)
    output_directory = run_cell(
        config,
        arguments.config,
        arguments.dataset,
        arguments.condition,
        retention_ratio=arguments.retention,
        seeds=arguments.seed,
        smoke=arguments.smoke,
    )
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
