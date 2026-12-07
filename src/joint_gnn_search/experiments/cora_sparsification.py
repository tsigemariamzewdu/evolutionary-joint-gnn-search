"""Run the approved Phase 2 reference sparsification grid on Cora."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
from scipy.stats import t as student_t

from joint_gnn_search.config import (
    SparsificationExperimentConfig,
    load_sparsification_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.gcn import GCN
from joint_gnn_search.sparsification.edges import sparsify_edges
from joint_gnn_search.training.reproducibility import (
    configure_reproducibility,
    resolve_device,
)
from joint_gnn_search.training.trainer import (
    evaluate_supervision,
    fit_with_validation,
    measure_inference_latency,
    parameter_count,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, f"{split}_mask")
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return indices, data.y[indices]


def _summary(values: Iterable[float]) -> dict[str, Any]:
    observations = [float(value) for value in values]
    if not observations:
        raise ValueError("Cannot summarize an empty sequence.")
    count = len(observations)
    mean = float(statistics.fmean(observations))
    sample_sd = float(statistics.stdev(observations)) if count > 1 else 0.0
    if count > 1:
        margin = float(student_t.ppf(0.975, count - 1)) * sample_sd / math.sqrt(count)
    else:
        margin = 0.0
    return {
        "count": count,
        "mean": mean,
        "sample_standard_deviation": sample_sd,
        "confidence_interval_95": [mean - margin, mean + margin],
        "minimum": min(observations),
        "maximum": max(observations),
    }


METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "validation_loss": ("fit", "frozen_validation_metrics", "loss"),
    "validation_accuracy": ("fit", "frozen_validation_metrics", "accuracy"),
    "validation_macro_f1": ("fit", "frozen_validation_metrics", "macro_f1"),
    "training_wall_time_seconds": ("fit", "training_wall_time_seconds"),
    "inference_median_milliseconds": ("inference_latency", "median_milliseconds"),
    "test_loss": ("locked_test_metrics", "loss"),
    "test_accuracy": ("locked_test_metrics", "accuracy"),
    "test_macro_f1": ("locked_test_metrics", "macro_f1"),
}


def _value(record: dict[str, Any], path: tuple[str, ...]) -> float:
    current: Any = record
    for key in path:
        current = current[key]
    return float(current)


def _metric_summary(
    records: list[dict[str, Any]], include_test: bool
) -> dict[str, dict[str, Any]]:
    return {
        name: _summary(_value(record, path) for record in records)
        for name, path in METRIC_PATHS.items()
        if include_test or not name.startswith("test_")
    }


def _marginalize(
    records: list[dict[str, Any]],
    grouping_field: str,
    include_test: bool,
) -> dict[str, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        value = record[grouping_field]
        if value is not None:
            grouped[int(value)].append(record)
    output: dict[str, dict[str, Any]] = {}
    for name, path in METRIC_PATHS.items():
        if not include_test and name.startswith("test_"):
            continue
        marginal_means = [
            statistics.fmean(_value(record, path) for record in group)
            for group in grouped.values()
        ]
        output[name] = _summary(marginal_means)
    return output


def _aggregate(
    records: list[dict[str, Any]], include_test: bool
) -> dict[str, Any]:
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record["method"], record["retention_ratio"])].append(record)

    baseline_by_model_seed = {
        int(record["model_seed"]): record
        for record in records
        if record["method"] == "full"
    }
    aggregate: dict[str, Any] = {}
    for (method, ratio), group in sorted(groups.items()):
        key = f"{method}@{ratio:.2f}"
        entry: dict[str, Any] = {
            "method": method,
            "retention_ratio": ratio,
            "training_runs": len(group),
            "run_level_descriptive_summary": _metric_summary(group, include_test),
            "model_seed_marginal_summary": _marginalize(
                group, "model_seed", include_test
            ),
            "primary_uncertainty_unit": (
                "five model-seed marginal means; random graph seeds are averaged "
                "within each model seed"
            ),
        }
        if method == "random":
            entry["graph_seed_marginal_summary"] = _marginalize(
                group, "graph_seed", include_test
            )

        if method != "full":
            deltas: dict[str, Any] = {}
            by_model_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for record in group:
                by_model_seed[int(record["model_seed"])].append(record)
            for name, path in METRIC_PATHS.items():
                if not include_test and name.startswith("test_"):
                    continue
                paired = []
                for model_seed, model_records in sorted(by_model_seed.items()):
                    condition_mean = statistics.fmean(
                        _value(record, path) for record in model_records
                    )
                    paired.append(
                        condition_mean - _value(baseline_by_model_seed[model_seed], path)
                    )
                deltas[name] = _summary(paired)
            entry["paired_delta_from_full_graph"] = deltas
        aggregate[key] = entry
    return aggregate


def _smoke_config(
    config: SparsificationExperimentConfig,
) -> SparsificationExperimentConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        training=replace(
            config.training,
            max_epochs=2,
            patience=2,
            seeds=[config.training.seeds[0]],
        ),
        sparsification=replace(
            config.sparsification,
            retention_ratios=[1.0, 0.5],
            random_seeds=[config.sparsification.random_seeds[0]],
        ),
        evaluation=replace(config.evaluation, inference_warmup=1, inference_repeats=2),
    )


def _conditions(config: SparsificationExperimentConfig) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = [
        {"method": "full", "retention_ratio": 1.0, "graph_seed": None}
    ]
    for ratio in config.sparsification.retention_ratios:
        if ratio == 1.0:
            continue
        for method in config.sparsification.methods:
            if method == "random":
                for graph_seed in config.sparsification.random_seeds:
                    conditions.append(
                        {
                            "method": method,
                            "retention_ratio": ratio,
                            "graph_seed": graph_seed,
                        }
                    )
            else:
                conditions.append(
                    {"method": method, "retention_ratio": ratio, "graph_seed": None}
                )
    return conditions


def _condition_id(condition: dict[str, Any]) -> str:
    ratio = round(float(condition["retention_ratio"]) * 100)
    seed = "" if condition["graph_seed"] is None else f"_graph{condition['graph_seed']}"
    return f"{condition['method']}_retain{ratio:03d}{seed}"


def run_experiment(
    config: SparsificationExperimentConfig,
    config_path: str | Path,
    smoke: bool = False,
) -> Path:
    """Run the frozen Phase 2 grid and return its output directory."""

    if smoke:
        config = _smoke_config(config)
    device = resolve_device(config.device)
    experiment_id = f"{config.experiment_name}_{_timestamp()}"
    output_directory = Path(config.output.root) / experiment_id
    output_directory.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc)
    protocol_mode = "smoke_training_only" if smoke else "locked_full_grid"

    write_json_atomic(
        output_directory / "resolved_config.json",
        {
            "schema_version": "phase2-v1",
            "config": config.to_dict(),
            "source_config": str(config_path),
            "source_config_sha256": _sha256(config_path),
            "protocol_mode": protocol_mode,
        },
    )

    data, dataset_statistics = load_cora(config.dataset)
    original_unique_edges = dataset_statistics[
        "unique_undirected_edges_excluding_self_loops"
    ]
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    conditions = _conditions(config)
    condition_records: list[dict[str, Any]] = []
    training_records: list[dict[str, Any]] = []
    result_files: list[str] = []

    for condition in conditions:
        preprocessing_started = time.perf_counter()
        sparse_graph = sparsify_edges(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            retention_ratio=condition["retention_ratio"],
            method=condition["method"],
            features=data.x if condition["method"] == "cosine" else None,
            random_seed=condition["graph_seed"],
        )
        preprocessing_seconds = time.perf_counter() - preprocessing_started
        condition_id = _condition_id(condition)
        graph_metrics = graph_structure_metrics(
            sparse_graph.edge_index,
            num_nodes=data.num_nodes,
            original_unique_edges=original_unique_edges,
        )
        condition_record = {
            "condition_id": condition_id,
            **condition,
            "requested_retention_ratio": sparse_graph.requested_retention_ratio,
            "realized_retention_ratio": sparse_graph.realized_retention_ratio,
            "retained_unique_edges": sparse_graph.retained_unique_edges,
            "original_unique_edges": sparse_graph.original_unique_edges,
            "preprocessing_wall_time_seconds": preprocessing_seconds,
            "graph_metrics": graph_metrics,
            "uses_labels_or_masks_for_scoring": False,
            "uses_observed_edge_set": True,
            "uses_all_node_features": condition["method"] == "cosine",
            "uses_neighborhood_topology": condition["method"] == "jaccard",
        }
        condition_records.append(condition_record)
        condition_path = Path("conditions") / f"{condition_id}.json"
        write_json_atomic(output_directory / condition_path, condition_record)
        result_files.append(str(condition_path))
        graph_edge_index = sparse_graph.edge_index.to(device)

        for model_seed in config.training.seeds:
            configure_reproducibility(
                model_seed, config.deterministic, config.num_threads
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = GCN(
                in_channels=data.num_features,
                out_channels=dataset_statistics["num_classes"],
                config=config.model,
            ).to(device)
            fit = fit_with_validation(
                model=model,
                x=data.x,
                edge_index=graph_edge_index,
                train_indices=train_indices,
                train_targets=train_targets,
                validation_indices=validation_indices,
                validation_targets=validation_targets,
                num_classes=dataset_statistics["num_classes"],
                config=config.training,
            )
            record: dict[str, Any] = {
                "condition_id": condition_id,
                **condition,
                "model_seed": model_seed,
                "device": str(device),
                "parameter_count": parameter_count(model),
                "fit": fit.to_dict(),
                "test_metric_evaluations": 0,
            }
            if not smoke:
                test_indices, test_targets = _supervision(data, "test")
                record["locked_test_metrics"] = evaluate_supervision(
                    model,
                    data.x,
                    graph_edge_index,
                    test_indices,
                    test_targets,
                    dataset_statistics["num_classes"],
                )
                record["test_metric_evaluations"] = 1
            record["inference_latency"] = measure_inference_latency(
                model,
                data.x,
                graph_edge_index,
                config.evaluation.inference_warmup,
                config.evaluation.inference_repeats,
            )
            record["cuda_peak_memory_bytes"] = (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            )
            training_records.append(record)
            record_path = Path("records") / f"{condition_id}_model{model_seed}.json"
            write_json_atomic(output_directory / record_path, record)
            result_files.append(str(record_path))

    completed_at = datetime.now(timezone.utc)
    expected_training_runs = len(conditions) * len(config.training.seeds)
    manifest = {
        "schema_version": "phase2-v1",
        "experiment_id": experiment_id,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "protocol_mode": protocol_mode,
        "test_metrics_used_for_training_or_selection": False,
        "test_metric_evaluations_per_trained_model": 0 if smoke else 1,
        "dataset": dataset_statistics,
        "grid": {
            "graph_conditions": len(conditions),
            "model_seeds": config.training.seeds,
            "expected_training_runs": expected_training_runs,
            "completed_training_runs": len(training_records),
        },
        "information_boundary": {
            "random": "observed topology and graph seed only",
            "cosine": "all-node row-normalized features on observed edges; no labels",
            "jaccard": "full observed topology; no features or labels",
            "test": "one locked evaluation per trained model after validation selection",
        },
        "condition_records": condition_records,
        "aggregate": _aggregate(training_records, include_test=not smoke),
        "environment": collect_environment(),
        "result_files": result_files,
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/sparsification/cora_reference.yaml",
        help="Path to the Phase 2 sparsification configuration.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run four two-epoch training checks without accessing test metrics.",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_sparsification_config(arguments.config)
    output_directory = run_experiment(config, arguments.config, smoke=arguments.smoke)
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
