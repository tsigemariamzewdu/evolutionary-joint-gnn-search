"""Run Phase 7 topology-aware Pareto search and fidelity analysis."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from joint_gnn_search.config import (
    ResourceAwareExperimentConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_resource_aware_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_cost,
    iter_architecture_specs,
)
from joint_gnn_search.search.joint import JointSpec, baseline_architecture
from joint_gnn_search.search.resource_aware import (
    pareto_evolution,
    pareto_random_search,
)
from joint_gnn_search.sparsification.edges import unique_undirected_edges
from joint_gnn_search.sparsification.representations import (
    DirectMaskSpec,
    EdgeScoreComponents,
    decode_direct,
)
from joint_gnn_search.sparsification.topology_aware import (
    preservation_priority,
    random_topology_mask,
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

DatasetLoader = Callable[[Any], tuple[Any, dict[str, Any]]]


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
    margin = (
        float(student_t.ppf(0.975, count - 1)) * sd / math.sqrt(count)
        if count > 1
        else 0.0
    )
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


def _candidate_seed(search_seed: int, specification: JointSpec, suffix: str = "") -> int:
    payload = f"{search_seed}:{specification.key}:{suffix}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _spec_from_payload(payload: dict[str, Any]) -> JointSpec:
    return JointSpec(
        DirectMaskSpec(tuple(bool(value) for value in payload["graph_mask"])),
        ArchitectureSpec.decode(tuple(payload["architecture_encoding"])),
    )


def _smoke_config(config: ResourceAwareExperimentConfig) -> ResourceAwareExperimentConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        candidate_training=replace(config.candidate_training, max_epochs=2, patience=2),
        final_training=replace(config.final_training, max_epochs=2, patience=2),
        search=replace(
            config.search,
            search_seeds=[config.search.search_seeds[0]],
            candidate_budget=8,
            population_size=4,
            final_evaluation_seeds=[config.search.final_evaluation_seeds[0]],
            fidelity_sample_size=4,
            low_fidelity_epochs=1,
            high_fidelity_epochs=2,
        ),
        evaluation=replace(config.evaluation, inference_warmup=1, inference_repeats=2),
    )


def _aggregate_search(runs: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    groups = sorted({(run["constraint"], run["method"]) for run in runs})
    for constraint, method in groups:
        subset = [
            run
            for run in runs
            if run["constraint"] == constraint and run["method"] == method
        ]
        output[f"{constraint}:{method}"] = {
            "runs": len(subset),
            "hypervolume": _summary(run["hypervolume"] for run in subset),
            "pareto_front_size": _summary(len(run["pareto_front"]) for run in subset),
            "selected_validation_loss": _summary(
                run["selected_compromise"]["objectives"][0] for run in subset
            ),
            "selected_retained_edge_ratio": _summary(
                run["selected_compromise"]["objectives"][1] for run in subset
            ),
            "selected_normalized_message_cost": _summary(
                run["selected_compromise"]["objectives"][2] for run in subset
            ),
            "search_wall_time_seconds": _summary(
                run["search_wall_time_seconds"] for run in subset
            ),
            "candidate_failures": sum(
                item["status"] != "completed"
                for run in subset
                for item in run["evaluations"]
            ),
        }
    return output


def _aggregate_final(records: list[dict[str, Any]]) -> dict[str, Any]:
    paths = {
        "test_accuracy": ("locked_test_metrics", "accuracy"),
        "test_macro_f1": ("locked_test_metrics", "macro_f1"),
        "validation_accuracy": ("fit", "frozen_validation_metrics", "accuracy"),
        "retained_edge_ratio": ("graph_metrics", "retained_edge_ratio"),
        "trainable_parameters": ("cost", "trainable_parameters"),
        "normalized_message_cost": ("normalized_message_cost",),
        "inference_milliseconds": ("inference_latency", "median_milliseconds"),
    }
    output = {}
    groups = sorted({(record["constraint"], record["method"]) for record in records})
    for constraint, method in groups:
        subset = [
            record
            for record in records
            if record["constraint"] == constraint and record["method"] == method
        ]
        summaries = {}
        for metric, path in paths.items():
            by_outer: dict[int, list[float]] = defaultdict(list)
            for record in subset:
                current: Any = record
                for part in path:
                    current = current[part]
                by_outer[int(record["search_seed"])].append(float(current))
            summaries[metric] = _summary(
                statistics.fmean(values) for values in by_outer.values()
            )
        output[f"{constraint}:{method}"] = {
            "retraining_records": len(subset),
            "outer_seed_marginal_summary": summaries,
        }
    return output


def _fidelity_study(
    config: ResourceAwareExperimentConfig,
    data: Any,
    dataset_statistics: dict[str, Any],
    unique_edges: torch.Tensor,
    priority: torch.Tensor,
    train_indices: torch.Tensor,
    train_targets: torch.Tensor,
    validation_indices: torch.Tensor,
    validation_targets: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    rng = random.Random(config.search.fidelity_seed)
    space = list(iter_architecture_specs())
    specifications = []
    for _ in range(config.search.fidelity_sample_size):
        graph = random_topology_mask(
            unique_edges,
            data.num_nodes,
            priority,
            0.7,
            config.search.maximum_retention,
            rng,
        ).specification
        specifications.append(JointSpec(graph, rng.choice(space)))
    records = []
    losses: dict[str, list[float]] = {"low": [], "high": []}
    for index, specification in enumerate(specifications):
        graph = decode_direct(
            specification.graph, unique_edges, data.num_nodes
        ).edge_index.to(device)
        entry = {
            "sample_index": index,
            "specification": specification.to_dict(),
            "test_metric_evaluations": 0,
        }
        seed = _candidate_seed(config.search.fidelity_seed, specification, "fidelity")
        fidelities = (
            ("low", config.search.low_fidelity_epochs),
            ("high", config.search.high_fidelity_epochs),
        )
        for label, epochs in fidelities:
            configure_reproducibility(seed, config.deterministic, config.num_threads)
            model = ConfigurableGNN(
                data.num_features,
                dataset_statistics["num_classes"],
                specification.architecture,
            ).to(device)
            fidelity_config = SearchTrainingConfig(
                config.candidate_training.learning_rate,
                config.candidate_training.weight_decay,
                epochs,
                epochs,
                config.candidate_training.min_delta,
            )
            fit = fit_with_validation(
                model,
                data.x,
                graph,
                train_indices,
                train_targets,
                validation_indices,
                validation_targets,
                dataset_statistics["num_classes"],
                _training_config(fidelity_config, seed),
            )
            entry[label] = {"epochs": epochs, "model_seed": seed, "fit": fit.to_dict()}
            losses[label].append(fit.best_validation_loss)
        records.append(entry)
    correlation = spearmanr(losses["low"], losses["high"])
    top_count = max(1, math.ceil(len(records) / 4))
    low_top = set(
        sorted(range(len(records)), key=lambda index: losses["low"][index])[
            :top_count
        ]
    )
    high_top = set(
        sorted(range(len(records)), key=lambda index: losses["high"][index])[
            :top_count
        ]
    )
    return {
        "sample_size": len(records),
        "sampling_seed": config.search.fidelity_seed,
        "low_epochs": config.search.low_fidelity_epochs,
        "high_epochs": config.search.high_fidelity_epochs,
        "spearman_rho": float(correlation.statistic),
        "spearman_pvalue_descriptive": float(correlation.pvalue),
        "top_quartile_count": top_count,
        "top_quartile_overlap": len(low_top & high_top),
        "records": records,
        "test_metrics_used": False,
    }


def run_experiment(
    config: ResourceAwareExperimentConfig,
    config_path: str | Path,
    smoke: bool = False,
    resume_directory: str | Path | None = None,
    dataset_loader: DatasetLoader = load_cora,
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
                "schema_version": "phase7-v1",
                "config": config.to_dict(),
                "source_config": str(config_path),
                "source_config_sha256": _sha256(config_path),
                "protocol_mode": "smoke_no_test" if smoke else "locked_full",
            },
        )

    data, dataset_statistics = dataset_loader(config.dataset)
    data = data.to(device)
    unique_edges = unique_undirected_edges(data.edge_index)
    components = EdgeScoreComponents.build(unique_edges, data.x, data.num_nodes)
    priority = preservation_priority(components)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    baseline_specification = baseline_architecture()
    baseline_model = ConfigurableGNN(
        data.num_features,
        dataset_statistics["num_classes"],
        baseline_specification,
    ).to(device)
    baseline_messages = architecture_cost(
        baseline_model,
        baseline_specification,
        int(data.edge_index.shape[1]),
        data.num_nodes,
    )["directed_edge_messages"]
    reference = tuple(float(value) for value in config.search.hypervolume_reference)

    def evaluator(specification: JointSpec, search_seed: int) -> dict[str, Any]:
        sparse = decode_direct(specification.graph, unique_edges, data.num_nodes)
        graph_edges = sparse.edge_index.to(device)
        seed = _candidate_seed(search_seed, specification)
        configure_reproducibility(seed, config.deterministic, config.num_threads)
        model = ConfigurableGNN(
            data.num_features,
            dataset_statistics["num_classes"],
            specification.architecture,
        ).to(device)
        graph_metrics = graph_structure_metrics(
            graph_edges, data.num_nodes, unique_edges.shape[0]
        )
        cost = architecture_cost(
            model,
            specification.architecture,
            int(graph_edges.shape[1]),
            data.num_nodes,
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
                _training_config(config.candidate_training, seed),
            )
            normalized_messages = cost["directed_edge_messages"] / baseline_messages
            return {
                "status": "completed",
                "fitness": fit.best_validation_loss,
                "objectives": [
                    fit.best_validation_loss,
                    graph_metrics["retained_edge_ratio"],
                    normalized_messages,
                ],
                "candidate_model_seed": seed,
                "fit": fit.to_dict(),
                "graph_metrics": graph_metrics,
                "cost": cost,
                "normalized_message_cost": normalized_messages,
                "test_metric_evaluations": 0,
            }
        except Exception as error:
            return {
                "status": "failed",
                "fitness": 1e30,
                "objectives": [
                    1e30,
                    graph_metrics["retained_edge_ratio"],
                    1e30,
                ],
                "candidate_model_seed": seed,
                "graph_metrics": graph_metrics,
                "cost": cost,
                "error_type": type(error).__name__,
                "error": str(error),
                "test_metric_evaluations": 0,
            }

    runs = []
    constraints = dict(zip(config.search.constraint_names, config.search.minimum_retentions))
    for constraint, minimum_retention in constraints.items():
        for method in config.search.methods:
            for search_seed in config.search.search_seeds:
                run_path = (
                    output_directory
                    / "search_runs"
                    / f"{constraint}_{method}_seed{search_seed}.json"
                )
                if run_path.exists():
                    run = json.loads(run_path.read_text(encoding="utf-8"))
                    if run["evaluations_completed"] != config.search.candidate_budget:
                        raise ValueError(f"Incomplete search artifact: {run_path}")
                    runs.append(run)
                    continue

                def evaluate(
                    specification: JointSpec, seed: int = search_seed
                ) -> dict[str, Any]:
                    return evaluator(specification, seed)

                options = {
                    "evaluator": evaluate,
                    "constraint": constraint,
                    "unique_edges": unique_edges,
                    "num_nodes": data.num_nodes,
                    "priority": priority,
                    "minimum_retention": minimum_retention,
                    "maximum_retention": config.search.maximum_retention,
                    "reference": reference,
                    "seed": search_seed,
                    "budget": config.search.candidate_budget,
                }
                before = time.perf_counter()
                if method == "pareto_evolution":
                    outcome = pareto_evolution(
                        **options,
                        population_size=config.search.population_size,
                        crossover_probability=config.search.crossover_probability,
                        architecture_mutation_probability=(
                            config.search.architecture_mutation_probability
                        ),
                        swap_fraction=config.search.swap_fraction,
                    )
                elif method == "pareto_random":
                    outcome = pareto_random_search(**options)
                else:
                    raise ValueError(f"Unknown Phase 7 method: {method}")
                run = outcome.to_dict()
                run["search_wall_time_seconds"] = time.perf_counter() - before
                runs.append(run)
                write_json_atomic(run_path, run)
                print(
                    f"Completed {constraint} {method} seed {search_seed}: "
                    f"{len(outcome.evaluations)}/{config.search.candidate_budget}",
                    flush=True,
                )

    fidelity_path = output_directory / "fidelity_study.json"
    if fidelity_path.exists():
        fidelity = json.loads(fidelity_path.read_text(encoding="utf-8"))
    else:
        fidelity = _fidelity_study(
            config,
            data,
            dataset_statistics,
            unique_edges,
            priority,
            train_indices,
            train_targets,
            validation_indices,
            validation_targets,
            device,
        )
        write_json_atomic(fidelity_path, fidelity)

    selected_compromises = [
        {
            "constraint": run["constraint"],
            "method": run["method"],
            "search_seed": run["seed"],
            "specification": run["selected_compromise"]["specification"],
            "objectives": run["selected_compromise"]["objectives"],
            "encoding_signature": run["selected_compromise"][
                "encoding_signature"
            ],
        }
        for run in runs
    ]
    pretest = {
        "schema_version": "phase7-pretest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_config_sha256": _sha256(config_path),
        "test_metrics_used_for_search": False,
        "baseline_directed_messages": baseline_messages,
        "selected_compromises": selected_compromises,
    }
    pretest_path = output_directory / "pretest_selection.json"
    if pretest_path.exists():
        existing = json.loads(pretest_path.read_text(encoding="utf-8"))
        if existing["selected_compromises"] != pretest["selected_compromises"]:
            raise ValueError("Existing frozen selections differ from search results.")
    else:
        write_json_atomic(pretest_path, pretest)

    final_records = []
    if not smoke:
        test_indices, test_targets = _supervision(data, "test")
        for run in runs:
            specification = _spec_from_payload(run["selected_compromise"]["specification"])
            sparse = decode_direct(specification.graph, unique_edges, data.num_nodes)
            graph_edges = sparse.edge_index.to(device)
            for evaluation_seed in config.search.final_evaluation_seeds:
                final_name = (
                    f"{run['constraint']}_{run['method']}_search{run['seed']}"
                    f"_eval{evaluation_seed}.json"
                )
                final_path = output_directory / "final_evaluations" / final_name
                if final_path.exists():
                    final_records.append(
                        json.loads(final_path.read_text(encoding="utf-8"))
                    )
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
                cost = architecture_cost(
                    model,
                    specification.architecture,
                    int(graph_edges.shape[1]),
                    data.num_nodes,
                )
                record = {
                    "constraint": run["constraint"],
                    "method": run["method"],
                    "search_seed": run["seed"],
                    "evaluation_seed": evaluation_seed,
                    "specification": run["selected_compromise"]["specification"],
                    "search_objectives": run["selected_compromise"]["objectives"],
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
                        graph_edges, data.num_nodes, unique_edges.shape[0]
                    ),
                    "cost": cost,
                    "normalized_message_cost": (
                        cost["directed_edge_messages"] / baseline_messages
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
    expected_candidates = (
        len(config.search.methods)
        * len(constraints)
        * len(config.search.search_seeds)
        * config.search.candidate_budget
    )
    manifest = {
        "schema_version": "phase7-v1",
        "experiment_id": output_directory.name,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "test_metrics_used_for_search": False,
        "pretest_selection_sha256": _sha256(pretest_path),
        "dataset": dataset_statistics,
        "baseline_directed_messages": baseline_messages,
        "objectives": [
            "validation_loss",
            "retained_edge_ratio",
            "normalized_directed_message_cost",
        ],
        "hypervolume_reference": reference,
        "budget": {
            "expected_candidate_evaluations": expected_candidates,
            "completed_candidate_evaluations": sum(
                run["evaluations_completed"] for run in runs
            ),
            "fidelity_fits": config.search.fidelity_sample_size * 2,
            "final_retrains": len(final_records),
        },
        "search_runs": runs,
        "search_aggregate": _aggregate_search(runs),
        "fidelity_study": fidelity,
        "final_evaluations": final_records,
        "final_aggregate": _aggregate_final(final_records) if final_records else None,
        "environment": collect_environment(),
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    lock_handle.close()
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search/cora_resource_aware_search.yaml")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run tiny Pareto searches and fidelity checks without test access.",
    )
    parser.add_argument("--resume", help="Resume a full run from an existing directory.")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_resource_aware_config(arguments.config)
    output = run_experiment(
        config,
        arguments.config,
        smoke=arguments.smoke,
        resume_directory=arguments.resume,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
