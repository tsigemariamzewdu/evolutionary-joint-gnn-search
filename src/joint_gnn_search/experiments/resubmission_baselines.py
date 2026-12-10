"""Run frozen strong-baseline cells for the resubmission benchmark."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch

from joint_gnn_search.config import (
    DatasetConfig,
    ResubmissionBaselineConfig,
    load_resubmission_baseline_config,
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
)
from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.sparsification.dropedge import DropEdgeSampler
from joint_gnn_search.sparsification.edges import (
    sparsify_edges,
    unique_undirected_edges,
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
from joint_gnn_search.training.ugs import (
    UGSMaskTrainingConfig,
    discover_ugs_masks,
)

DatasetLoader = Callable[[DatasetConfig], tuple[Any, dict[str, Any]]]
FULL_METHODS = {"full_gcn", "full_gat", "full_sage"}
SPARSE_METHODS = {"random_pruning", "dropedge", "ugs"}


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, f"{split}_mask")
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return indices, data.y[indices]


def _dataset(name: str) -> tuple[DatasetConfig, DatasetLoader]:
    if name == "Cora":
        return DatasetConfig(name="Cora"), load_cora
    if name == "CiteSeer":
        return DatasetConfig(name="CiteSeer"), load_citeseer
    if name == "PubMed":
        return DatasetConfig(name="PubMed"), load_pubmed
    if name == "Flickr":
        return (
            DatasetConfig(name="Flickr", root="data/Flickr", split="official"),
            load_flickr,
        )
    raise ValueError(f"Unsupported resubmission dataset: {name}")


def _architecture(method: str, hidden_channels: int, dropout: float) -> ArchitectureSpec:
    operator = {
        "full_gcn": "gcn",
        "full_gat": "gat",
        "full_sage": "sage",
    }.get(method, "gcn")
    return ArchitectureSpec(
        operators=(operator, operator),
        hidden_channels=hidden_channels,
        dropout=dropout,
        residual=False,
    )


def _mean_std(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "sample_standard_deviation": (
            float(statistics.stdev(values)) if len(values) > 1 else 0.0
        ),
    }


def _summary(records: list[dict[str, Any]], include_test: bool) -> dict[str, Any]:
    output = {
        "runs": len(records),
        "validation_accuracy": _mean_std(
            [record["fit"]["frozen_validation_metrics"]["accuracy"] for record in records]
        ),
        "dirichlet_energy": _mean_std(
            [record["normalized_dirichlet_energy"] for record in records]
        ),
        "training_wall_time_seconds": _mean_std(
            [record["fit"]["training_wall_time_seconds"] for record in records]
        ),
    }
    if include_test:
        output["test_accuracy"] = _mean_std(
            [record["locked_test_metrics"]["accuracy"] for record in records]
        )
        output["test_macro_f1"] = _mean_std(
            [record["locked_test_metrics"]["macro_f1"] for record in records]
        )
    return output


def _validate_cell(
    config: ResubmissionBaselineConfig,
    dataset: str,
    method: str,
    retention_ratio: float | None,
    seeds: list[int],
) -> None:
    if dataset not in config.protocol.datasets:
        raise ValueError(f"Dataset is outside D-020: {dataset}")
    if method not in config.protocol.methods:
        raise ValueError(f"Method is outside D-020: {method}")
    if any(seed not in config.training.seeds for seed in seeds):
        raise ValueError("Every seed must belong to the frozen 3101--3115 set.")
    if method in FULL_METHODS and retention_ratio is not None:
        raise ValueError("Full-graph methods do not accept a retention ratio.")
    if method in SPARSE_METHODS and retention_ratio not in config.protocol.retention_ratios:
        raise ValueError("Sparse methods require a frozen 0.7 or 0.9 retention ratio.")


def run_cell(
    config: ResubmissionBaselineConfig,
    config_path: str | Path,
    dataset_name: str,
    method: str,
    retention_ratio: float | None,
    seeds: list[int] | None = None,
    smoke: bool = False,
) -> Path:
    """Run one dataset/method/budget cell and return its result directory."""

    selected_seeds = list(config.training.seeds if seeds is None else seeds)
    _validate_cell(config, dataset_name, method, retention_ratio, selected_seeds)
    training_config = config.training
    evaluation_config = config.evaluation
    if smoke:
        selected_seeds = [selected_seeds[0]]
        training_config = replace(training_config, max_epochs=2, patience=2)
        evaluation_config = replace(
            evaluation_config,
            inference_warmup=1,
            inference_repeats=2,
        )
    dataset_config, loader = _dataset(dataset_name)
    device = resolve_device(config.device)
    budget_label = "full" if retention_ratio is None else f"r{retention_ratio:.1f}"
    experiment_id = (
        f"{dataset_name.lower()}_{method}_{budget_label}"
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
            "method": method,
            "retention_ratio": retention_ratio,
            "seeds": selected_seeds,
            "protocol_mode": "smoke_no_test" if smoke else "locked_test_once",
        },
    )

    data, dataset_statistics = loader(dataset_config)
    original_edge_index = data.edge_index.detach().clone()
    original_unique_edges = dataset_statistics[
        "unique_undirected_edges_excluding_self_loops"
    ]
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    architecture = _architecture(
        method,
        config.protocol.hidden_channels,
        config.protocol.dropout,
    )
    records = []

    for seed in selected_seeds:
        configure_reproducibility(seed, config.deterministic, config.num_threads)
        training_edge_sampler = None
        inference_edge_index = data.edge_index
        ugs_discovery: dict[str, Any] | None = None

        if method == "random_pruning":
            sparse = sparsify_edges(
                original_edge_index,
                data.num_nodes,
                retention_ratio,
                method="random",
                random_seed=seed,
            )
            inference_edge_index = sparse.edge_index.to(device)
            model: torch.nn.Module = ConfigurableGNN(
                data.num_features,
                dataset_statistics["num_classes"],
                architecture,
            ).to(device)
        elif method == "dropedge":
            model = ConfigurableGNN(
                data.num_features,
                dataset_statistics["num_classes"],
                architecture,
            ).to(device)
            training_edge_sampler = DropEdgeSampler(
                data.edge_index,
                data.num_nodes,
                retention_ratio,
                seed,
            )
        elif method == "ugs":
            model = UGSTwoLayerGCN(
                data.num_features,
                config.protocol.hidden_channels,
                dataset_statistics["num_classes"],
                unique_undirected_edges(original_edge_index),
                data.num_nodes,
                config.protocol.dropout,
            ).to(device)
            large_graph = dataset_name in {"PubMed", "Flickr"}
            mask_config = UGSMaskTrainingConfig(
                learning_rate=training_config.learning_rate,
                mask_learning_rate=config.ugs.mask_learning_rate,
                weight_decay=training_config.weight_decay,
                max_epochs=1 if smoke else config.ugs.mask_epochs,
                patience=1 if smoke else config.ugs.mask_patience,
                edge_l1=(
                    config.ugs.large_graph_edge_l1
                    if large_graph
                    else config.ugs.default_edge_l1
                ),
                weight_l1=(
                    config.ugs.large_graph_weight_l1
                    if large_graph
                    else config.ugs.default_weight_l1
                ),
                per_round_edge_prune_fraction=config.ugs.per_round_edge_prune_fraction,
                per_round_weight_prune_fraction=config.ugs.per_round_weight_prune_fraction,
            )
            discovery = discover_ugs_masks(
                model,
                data.x,
                train_indices,
                train_targets,
                validation_indices,
                validation_targets,
                retention_ratio,
                mask_config,
            )
            ugs_discovery = discovery.to_dict()
            inference_edge_index = model.sparse_edge_index().to(device)
        else:
            model = ConfigurableGNN(
                data.num_features,
                dataset_statistics["num_classes"],
                architecture,
            ).to(device)

        fit = fit_with_validation(
            model,
            data.x,
            inference_edge_index,
            train_indices,
            train_targets,
            validation_indices,
            validation_targets,
            dataset_statistics["num_classes"],
            training_config,
            training_edge_sampler=training_edge_sampler,
        )
        model.eval()
        with torch.no_grad():
            _, embeddings = model.forward_with_embeddings(
                data.x,
                inference_edge_index,
            )
        structure = graph_structure_metrics(
            inference_edge_index,
            data.num_nodes,
            original_unique_edges,
        )
        inference_cost = architecture_macs(
            architecture,
            structure["stored_directed_entries"],
            data.num_nodes,
            data.num_features,
            dataset_statistics["num_classes"],
        )
        if method == "dropedge":
            retained_training_edges = training_edge_sampler.retained_unique_edges
            training_stored_entries = 2 * retained_training_edges
        else:
            retained_training_edges = structure["unique_undirected_edges"]
            training_stored_entries = structure["stored_directed_entries"]
        training_cost = architecture_macs(
            architecture,
            training_stored_entries,
            data.num_nodes,
            data.num_features,
            dataset_statistics["num_classes"],
        )

        if method == "ugs":
            binary_masks = model.current_binary_masks()
            trainable_parameters = sum(
                parameter.numel() for parameter in model.base_parameters()
            )
            nonzero_parameters = binary_masks.retained_weights + sum(
                int(convolution.bias.numel())
                for convolution in (model.conv1, model.conv2)
                if convolution.bias is not None
            )
        else:
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad
            )
            nonzero_parameters = trainable_parameters

        record: dict[str, Any] = {
            "seed": seed,
            "method": method,
            "requested_retention_ratio": retention_ratio,
            "architecture": architecture.to_dict(),
            "architecture_encoding": architecture.encode(),
            "fit": fit.to_dict(),
            "graph": structure,
            "training_unique_edges": retained_training_edges,
            "training_retention_ratio": retained_training_edges / original_unique_edges,
            "training_macs": training_cost,
            "inference_macs": inference_cost,
            "trainable_parameters": trainable_parameters,
            "nonzero_parameters": nonzero_parameters,
            "normalized_dirichlet_energy": normalized_dirichlet_energy(
                embeddings,
                original_edge_index,
            ),
            "inference_edge_index_sha256": _tensor_sha256(inference_edge_index),
            "ugs_discovery": ugs_discovery,
            "test_metric_evaluations": 0,
        }
        pretest_path = output_directory / f"seed_{seed}_pretest.json"
        write_json_atomic(
            pretest_path,
            {
                key: record[key]
                for key in (
                    "seed",
                    "method",
                    "requested_retention_ratio",
                    "architecture_encoding",
                    "graph",
                    "inference_edge_index_sha256",
                )
            },
        )
        if not smoke:
            test_indices, test_targets = _supervision(data, "test")
            record["locked_test_metrics"] = evaluate_supervision(
                model,
                data.x,
                inference_edge_index,
                test_indices,
                test_targets,
                dataset_statistics["num_classes"],
            )
            record["test_metric_evaluations"] = 1
        record["inference_latency"] = measure_inference_latency(
            model,
            data.x,
            inference_edge_index,
            evaluation_config.inference_warmup,
            evaluation_config.inference_repeats,
        )
        records.append(record)
        write_json_atomic(output_directory / f"seed_{seed}.json", record)

    write_json_atomic(
        output_directory / "manifest.json",
        {
            "experiment_id": experiment_id,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_mode": "smoke_no_test" if smoke else "locked_test_once",
            "test_metrics_used_for_training_or_selection": False,
            "dataset": dataset_statistics,
            "method": method,
            "retention_ratio": retention_ratio,
            "summary": _summary(records, include_test=not smoke),
            "environment": collect_environment(),
            "seed_result_files": [f"seed_{seed}.json" for seed in selected_seeds],
        },
    )
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/resubmission/baselines.yaml")
    parser.add_argument("--dataset", required=True, choices=["Cora", "CiteSeer", "PubMed", "Flickr"])
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(FULL_METHODS | SPARSE_METHODS),
    )
    parser.add_argument("--retention", type=float, choices=[0.7, 0.9])
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_resubmission_baseline_config(arguments.config)
    output_directory = run_cell(
        config,
        arguments.config,
        arguments.dataset,
        arguments.method,
        arguments.retention,
        seeds=arguments.seed,
        smoke=arguments.smoke,
    )
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
