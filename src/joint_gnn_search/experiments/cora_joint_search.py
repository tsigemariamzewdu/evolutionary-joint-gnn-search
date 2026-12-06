"""Run the matched Phase 6 joint graph-architecture search ablations."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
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
    JointSearchExperimentConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_joint_search_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_cost,
)
from joint_gnn_search.search.joint import (
    JointSpec,
    baseline_architecture,
    evolutionary_joint_search,
    full_graph_spec,
    random_joint_search,
    sequential_joint_search,
)
from joint_gnn_search.sparsification.edges import unique_undirected_edges
from joint_gnn_search.sparsification.representations import DirectMaskSpec, decode_direct
from joint_gnn_search.training.reproducibility import configure_reproducibility, resolve_device
from joint_gnn_search.training.trainer import (
    evaluate_supervision,
    fit_with_validation,
    measure_inference_latency,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _summary(values: Iterable[float]) -> dict[str, Any]:
    observations = [float(value) for value in values]
    if not observations:
        raise ValueError("Cannot summarize an empty sequence.")
    count = len(observations)
    mean = statistics.fmean(observations)
    sd = statistics.stdev(observations) if count > 1 else 0.0
    margin = float(student_t.ppf(0.975, count - 1)) * sd / math.sqrt(count) if count > 1 else 0.0
    return {
        "count": count,
        "mean": mean,
        "sample_standard_deviation": sd,
        "confidence_interval_95": [mean - margin, mean + margin],
        "minimum": min(observations),
        "maximum": max(observations),
    }


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.nonzero(getattr(data, f"{split}_mask"), as_tuple=False).flatten()
    return indices, data.y[indices]


def _training_config(config: SearchTrainingConfig, seed: int) -> TrainingConfig:
    return TrainingConfig(
        config.learning_rate,
        config.weight_decay,
        config.max_epochs,
        config.patience,
        config.min_delta,
        [seed],
    )


def _candidate_seed(search_seed: int, specification: JointSpec) -> int:
    digest = hashlib.sha256(
        f"{search_seed}:{specification.key}".encode()
    ).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _spec_from_payload(payload: dict[str, Any]) -> JointSpec:
    return JointSpec(
        DirectMaskSpec(tuple(bool(value) for value in payload["graph_mask"])),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _smoke_config(config: JointSearchExperimentConfig) -> JointSearchExperimentConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        candidate_training=replace(config.candidate_training, max_epochs=2, patience=2),
        final_training=replace(config.final_training, max_epochs=2, patience=2),
        search=replace(
            config.search,
            search_seeds=[config.search.search_seeds[0]],
            candidate_budget=8,
            sequential_graph_budget=4,
            sequential_architecture_budget=4,
            population_size=4,
            elite_count=1,
            tournament_size=2,
            final_evaluation_seeds=[config.search.final_evaluation_seeds[0]],
        ),
        evaluation=replace(config.evaluation, inference_warmup=1, inference_repeats=2),
    )


def _aggregate_search(runs: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for condition in sorted({run["condition"] for run in runs}):
        group = [run for run in runs if run["condition"] == condition]
        output[condition] = {
            "runs": len(group),
            "best_validation_loss": _summary(run["best"]["fitness"] for run in group),
            "best_retained_edge_ratio": _summary(run["best"]["graph_metrics"]["retained_edge_ratio"] for run in group),
            "best_parameters": _summary(run["best"]["cost"]["trainable_parameters"] for run in group),
            "search_wall_time_seconds": _summary(run["search_wall_time_seconds"] for run in group),
            "duplicate_proposals": _summary(run["duplicate_proposals"] for run in group),
            "candidate_failures": sum(item["status"] != "completed" for run in group for item in run["evaluations"]),
        }
    return output


def _aggregate_final(records: list[dict[str, Any]]) -> dict[str, Any]:
    paths = {
        "test_accuracy": ("locked_test_metrics", "accuracy"),
        "test_macro_f1": ("locked_test_metrics", "macro_f1"),
        "validation_accuracy": ("fit", "frozen_validation_metrics", "accuracy"),
        "retained_edge_ratio": ("graph_metrics", "retained_edge_ratio"),
        "isolated_nodes": ("graph_metrics", "isolated_nodes"),
        "trainable_parameters": ("cost", "trainable_parameters"),
        "directed_edge_messages": ("cost", "directed_edge_messages"),
        "inference_milliseconds": ("inference_latency", "median_milliseconds"),
    }
    output = {}
    for condition in sorted({record["condition"] for record in records}):
        group = [record for record in records if record["condition"] == condition]
        summaries = {}
        for metric, path in paths.items():
            by_outer: dict[int, list[float]] = defaultdict(list)
            for record in group:
                current: Any = record
                for part in path:
                    current = current[part]
                by_outer[int(record["search_seed"])].append(float(current))
            summaries[metric] = _summary(
                statistics.fmean(values) for values in by_outer.values()
            )
        output[condition] = {
            "retraining_records": len(group),
            "primary_uncertainty_unit": "three outer-seed means after averaging three retrains",
            "outer_seed_marginal_summary": summaries,
        }
    return output


def run_experiment(
    config: JointSearchExperimentConfig,
    config_path: str | Path,
    smoke: bool = False,
    resume_directory: str | Path | None = None,
) -> Path:
    if smoke and resume_directory:
        raise ValueError("Smoke runs cannot be resumed.")
    if smoke:
        config = _smoke_config(config)
    device = resolve_device(config.device)
    started_at = datetime.now(timezone.utc)
    output_directory = (
        Path(resume_directory)
        if resume_directory
        else Path(config.output.root) / f"{config.experiment_name}_{_timestamp()}"
    )
    output_directory.mkdir(parents=True, exist_ok=bool(resume_directory))
    lock_handle = (output_directory / ".run.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_handle.close()
        raise RuntimeError(f"Another process is writing to {output_directory}.") from error

    resolved_path = output_directory / "resolved_config.json"
    if not resolved_path.exists():
        write_json_atomic(
            resolved_path,
            {
                "schema_version": "phase6-v1",
                "config": config.to_dict(),
                "source_config": str(config_path),
                "source_config_sha256": _sha256(config_path),
                "protocol_mode": "smoke_no_test" if smoke else "locked_full",
            },
        )

    data, dataset_statistics = load_cora(config.dataset)
    data = data.to(device)
    original_edges = unique_undirected_edges(data.edge_index)
    edge_count = int(original_edges.shape[0])
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    runs: list[dict[str, Any]] = []

    def evaluator(specification: JointSpec, search_seed: int) -> dict[str, Any]:
        sparse = decode_direct(specification.graph, original_edges, data.num_nodes)
        graph_edges = sparse.edge_index.to(device)
        model_seed = _candidate_seed(search_seed, specification)
        configure_reproducibility(model_seed, config.deterministic, config.num_threads)
        model = ConfigurableGNN(
            data.num_features,
            dataset_statistics["num_classes"],
            specification.architecture,
        ).to(device)
        graph_metrics = graph_structure_metrics(
            graph_edges, data.num_nodes, edge_count
        )
        try:
            fit = fit_with_validation(
                model,
                data.x,
                graph_edges,
                train_indices,
                train_targets,
                validation_indices,
                validation_targets,
                dataset_statistics["num_classes"],
                _training_config(config.candidate_training, model_seed),
            )
            return {
                "status": "completed",
                "fitness": fit.best_validation_loss,
                "candidate_model_seed": model_seed,
                "fit": fit.to_dict(),
                "graph_metrics": graph_metrics,
                "cost": architecture_cost(
                    model,
                    specification.architecture,
                    int(graph_edges.shape[1]),
                    data.num_nodes,
                ),
                "test_metric_evaluations": 0,
            }
        except Exception as error:
            return {
                "status": "failed",
                "fitness": 1e30,
                "candidate_model_seed": model_seed,
                "graph_metrics": graph_metrics,
                "error_type": type(error).__name__,
                "error": str(error),
                "test_metric_evaluations": 0,
            }

    for condition in config.search.conditions:
        for search_seed in config.search.search_seeds:
            run_path = output_directory / "search_runs" / f"{condition}_seed{search_seed}.json"
            if run_path.exists():
                run = json.loads(run_path.read_text(encoding="utf-8"))
                if run["evaluations_completed"] != config.search.candidate_budget:
                    raise ValueError(f"Incomplete search artifact: {run_path}")
                runs.append(run)
                continue

            evaluate = lambda specification, seed=search_seed: evaluator(specification, seed)
            common = {
                "evaluator": evaluate,
                "edge_count": edge_count,
                "seed": search_seed,
                "budget": config.search.candidate_budget,
            }
            evolution = {
                "population_size": config.search.population_size,
                "elite_count": config.search.elite_count,
                "tournament_size": config.search.tournament_size,
                "crossover_probability": config.search.crossover_probability,
                "architecture_mutation_probability": config.search.architecture_mutation_probability,
                "direct_mutation_probability": config.search.direct_mutation_probability,
            }
            before = time.perf_counter()
            if condition == "joint_evolution":
                outcome = evolutionary_joint_search(
                    **common, **evolution, condition=condition, mode="joint"
                )
            elif condition == "joint_random":
                outcome = random_joint_search(**common)
            elif condition == "graph_only":
                outcome = evolutionary_joint_search(
                    **common,
                    **evolution,
                    condition=condition,
                    mode="graph_only",
                    fixed_architecture=baseline_architecture(),
                )
            elif condition == "architecture_only":
                outcome = evolutionary_joint_search(
                    **common,
                    **evolution,
                    condition=condition,
                    mode="architecture_only",
                    fixed_graph=full_graph_spec(edge_count),
                )
            elif condition == "sequential":
                outcome = sequential_joint_search(**common, **evolution)
            else:
                raise ValueError(f"Unknown Phase 6 condition: {condition}")
            run = outcome.to_dict()
            run["search_wall_time_seconds"] = time.perf_counter() - before
            runs.append(run)
            write_json_atomic(run_path, run)
            print(
                f"Completed {condition} seed {search_seed}: "
                f"{len(outcome.evaluations)}/{config.search.candidate_budget}",
                flush=True,
            )

    pretest = {
        "schema_version": "phase6-pretest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_config_sha256": _sha256(config_path),
        "test_metrics_used_for_search": False,
        "selected_joint_candidates": [
            {
                "condition": run["condition"],
                "search_seed": run["seed"],
                "specification": run["best"]["specification"],
                "fitness": run["best"]["fitness"],
                "graph_metrics": run["best"]["graph_metrics"],
                "cost": run["best"]["cost"],
            }
            for run in runs
        ],
    }
    pretest_path = output_directory / "pretest_selection.json"
    if pretest_path.exists():
        existing = json.loads(pretest_path.read_text(encoding="utf-8"))
        if existing["selected_joint_candidates"] != pretest["selected_joint_candidates"]:
            raise ValueError("Existing frozen selections differ from search results.")
    else:
        write_json_atomic(pretest_path, pretest)

    final_records: list[dict[str, Any]] = []
    if not smoke:
        test_indices, test_targets = _supervision(data, "test")
        for run in runs:
            specification = _spec_from_payload(run["best"]["specification"])
            sparse = decode_direct(specification.graph, original_edges, data.num_nodes)
            graph_edges = sparse.edge_index.to(device)
            for evaluation_seed in config.search.final_evaluation_seeds:
                final_path = output_directory / "final_evaluations" / f"{run['condition']}_search{run['seed']}_eval{evaluation_seed}.json"
                if final_path.exists():
                    final_records.append(json.loads(final_path.read_text(encoding="utf-8")))
                    continue
                configure_reproducibility(
                    evaluation_seed, config.deterministic, config.num_threads
                )
                model = ConfigurableGNN(
                    data.num_features,
                    dataset_statistics["num_classes"],
                    specification.architecture,
                ).to(device)
                fit = fit_with_validation(
                    model,
                    data.x,
                    graph_edges,
                    train_indices,
                    train_targets,
                    validation_indices,
                    validation_targets,
                    dataset_statistics["num_classes"],
                    _training_config(config.final_training, evaluation_seed),
                )
                record = {
                    "condition": run["condition"],
                    "search_seed": run["seed"],
                    "evaluation_seed": evaluation_seed,
                    "specification": run["best"]["specification"],
                    "search_fitness": run["best"]["fitness"],
                    "fit": fit.to_dict(),
                    "locked_test_metrics": evaluate_supervision(
                        model,
                        data.x,
                        graph_edges,
                        test_indices,
                        test_targets,
                        dataset_statistics["num_classes"],
                    ),
                    "test_metric_evaluations": 1,
                    "graph_metrics": graph_structure_metrics(
                        graph_edges, data.num_nodes, edge_count
                    ),
                    "cost": architecture_cost(
                        model,
                        specification.architecture,
                        int(graph_edges.shape[1]),
                        data.num_nodes,
                    ),
                    "inference_latency": measure_inference_latency(
                        model,
                        data.x,
                        graph_edges,
                        config.evaluation.inference_warmup,
                        config.evaluation.inference_repeats,
                    ),
                }
                final_records.append(record)
                write_json_atomic(final_path, record)

    completed_at = datetime.now(timezone.utc)
    manifest = {
        "schema_version": "phase6-v1",
        "experiment_id": output_directory.name,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "test_metrics_used_for_search": False,
        "pretest_selection_sha256": _sha256(pretest_path),
        "dataset": dataset_statistics,
        "information_boundary": {
            "graph": "direct masks over canonical observed undirected edges",
            "architecture": "frozen D-011 grammar",
            "labels": "training labels fit weights; validation labels select candidates; test labels locked until final evaluation",
            "fitness": "validation cross-entropy only",
        },
        "budget": {
            "conditions": config.search.conditions,
            "expected_candidate_evaluations": len(config.search.conditions) * len(config.search.search_seeds) * config.search.candidate_budget,
            "completed_candidate_evaluations": sum(run["evaluations_completed"] for run in runs),
            "final_retrains": len(final_records),
        },
        "search_runs": runs,
        "search_aggregate": _aggregate_search(runs),
        "final_evaluations": final_records,
        "final_aggregate": _aggregate_final(final_records) if final_records else None,
        "environment": collect_environment(),
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    lock_handle.close()
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search/cora_joint_search.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run five tiny no-test searches.")
    parser.add_argument("--resume", help="Resume a full run from an existing directory.")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_joint_search_config(arguments.config)
    output = run_experiment(
        config,
        arguments.config,
        smoke=arguments.smoke,
        resume_directory=arguments.resume,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
