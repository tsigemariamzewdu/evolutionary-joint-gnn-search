"""Run matched Phase 5 graph-only evolutionary and random searches."""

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
    GraphSearchExperimentConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_graph_search_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.gcn import GCN
from joint_gnn_search.search.graph import evolutionary_graph_search, random_graph_search
from joint_gnn_search.sparsification.edges import unique_undirected_edges
from joint_gnn_search.sparsification.representations import (
    CompactGraphSpec,
    DirectMaskSpec,
    EdgeScoreComponents,
    decode_compact,
    decode_direct,
)
from joint_gnn_search.training.reproducibility import configure_reproducibility, resolve_device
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


def _summary(values: Iterable[float]) -> dict[str, Any]:
    observations = [float(value) for value in values]
    count = len(observations)
    if not count:
        raise ValueError("Cannot summarize an empty sequence.")
    mean = statistics.fmean(observations)
    sd = statistics.stdev(observations) if count > 1 else 0.0
    margin = float(student_t.ppf(0.975, count - 1)) * sd / math.sqrt(count) if count > 1 else 0.0
    return {"count": count, "mean": mean, "sample_standard_deviation": sd, "confidence_interval_95": [mean - margin, mean + margin], "minimum": min(observations), "maximum": max(observations)}


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.nonzero(getattr(data, f"{split}_mask"), as_tuple=False).flatten()
    return indices, data.y[indices]


def _training_config(config: SearchTrainingConfig, seed: int) -> TrainingConfig:
    return TrainingConfig(config.learning_rate, config.weight_decay, config.max_epochs, config.patience, config.min_delta, [seed])


def _candidate_seed(search_seed: int, representation: str, encoding: tuple[int, ...]) -> int:
    digest = hashlib.sha256(f"{search_seed}:{representation}:{encoding}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _spec_from_record(record: dict[str, Any]) -> DirectMaskSpec | CompactGraphSpec:
    payload = record["specification"]
    if payload["representation"] == "direct":
        return DirectMaskSpec(tuple(bool(value) for value in payload["mask"]))
    return CompactGraphSpec(*payload["weights"], payload["retention_ratio"])


def _smoke_config(config: GraphSearchExperimentConfig) -> GraphSearchExperimentConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        candidate_training=replace(config.candidate_training, max_epochs=2, patience=2),
        final_training=replace(config.final_training, max_epochs=2, patience=2),
        search=replace(config.search, search_seeds=[config.search.search_seeds[0]], candidate_budget=8, population_size=4, elite_count=1, tournament_size=2, final_evaluation_seeds=[config.search.final_evaluation_seeds[0]]),
        evaluation=replace(config.evaluation, inference_warmup=1, inference_repeats=2),
    )


def _aggregate_search(runs: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for representation in ("direct", "compact"):
        for method in ("evolution", "random"):
            group = [run for run in runs if run["representation"] == representation and run["method"] == method]
            key = f"{representation}:{method}"
            output[key] = {
                "runs": len(group),
                "best_validation_loss": _summary(run["best"]["fitness"] for run in group),
                "best_retained_edge_ratio": _summary(run["best"]["graph_metrics"]["retained_edge_ratio"] for run in group),
                "search_wall_time_seconds": _summary(run["search_wall_time_seconds"] for run in group),
                "duplicate_proposals": _summary(run["duplicate_proposals"] for run in group),
                "candidate_failures": sum(item["status"] != "completed" for run in group for item in run["evaluations"]),
            }
    return output


def _aggregate_final(records: list[dict[str, Any]]) -> dict[str, Any]:
    metric_paths = {
        "test_accuracy": ("locked_test_metrics", "accuracy"),
        "test_macro_f1": ("locked_test_metrics", "macro_f1"),
        "validation_accuracy": ("fit", "frozen_validation_metrics", "accuracy"),
        "retained_edge_ratio": ("graph_metrics", "retained_edge_ratio"),
        "isolated_nodes": ("graph_metrics", "isolated_nodes"),
        "inference_milliseconds": ("inference_latency", "median_milliseconds"),
    }
    output = {}
    for representation in ("direct", "compact"):
        for method in ("evolution", "random"):
            group = [record for record in records if record["representation"] == representation and record["method"] == method]
            summaries = {}
            for metric, path in metric_paths.items():
                by_outer: dict[int, list[float]] = defaultdict(list)
                for record in group:
                    current: Any = record
                    for part in path:
                        current = current[part]
                    by_outer[int(record["search_seed"])].append(float(current))
                summaries[metric] = _summary(statistics.fmean(values) for values in by_outer.values())
            output[f"{representation}:{method}"] = {"retraining_records": len(group), "outer_seed_marginal_summary": summaries}
    return output


def run_experiment(
    config: GraphSearchExperimentConfig,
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
    output_directory = Path(resume_directory) if resume_directory else Path(config.output.root) / f"{config.experiment_name}_{_timestamp()}"
    output_directory.mkdir(parents=True, exist_ok=bool(resume_directory))
    lock_handle = (output_directory / ".run.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_handle.close()
        raise RuntimeError(f"Another process is writing to {output_directory}.") from error

    resolved_path = output_directory / "resolved_config.json"
    resolved = {"schema_version": "phase5-v1", "config": config.to_dict(), "source_config": str(config_path), "source_config_sha256": _sha256(config_path), "protocol_mode": "smoke_no_test" if smoke else "locked_full"}
    if not resolved_path.exists():
        write_json_atomic(resolved_path, resolved)

    data, dataset_statistics = load_cora(config.dataset)
    data = data.to(device)
    original_edges = unique_undirected_edges(data.edge_index)
    components = EdgeScoreComponents.build(original_edges, data.x, data.num_nodes)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    runs: list[dict[str, Any]] = []

    def decode(specification: DirectMaskSpec | CompactGraphSpec):
        if isinstance(specification, DirectMaskSpec):
            return decode_direct(specification, original_edges, data.num_nodes)
        return decode_compact(specification, original_edges, components, data.num_nodes)

    for representation in config.search.representations:
        for method in config.search.methods:
            for search_seed in config.search.search_seeds:
                run_path = output_directory / "search_runs" / f"{representation}_{method}_seed{search_seed}.json"
                if run_path.exists():
                    run = json.loads(run_path.read_text(encoding="utf-8"))
                    if run["evaluations_completed"] != config.search.candidate_budget:
                        raise ValueError(f"Incomplete search artifact: {run_path}")
                    runs.append(run)
                    continue

                def evaluator(specification: DirectMaskSpec | CompactGraphSpec) -> dict[str, Any]:
                    sparse = decode(specification)
                    seed = _candidate_seed(search_seed, representation, specification.encoding)
                    configure_reproducibility(seed, config.deterministic, config.num_threads)
                    model = GCN(data.num_features, dataset_statistics["num_classes"], config.model).to(device)
                    metrics = graph_structure_metrics(sparse.edge_index, data.num_nodes, original_edges.shape[0])
                    try:
                        fit = fit_with_validation(model, data.x, sparse.edge_index.to(device), train_indices, train_targets, validation_indices, validation_targets, dataset_statistics["num_classes"], _training_config(config.candidate_training, seed))
                        return {"status": "completed", "fitness": fit.best_validation_loss, "candidate_model_seed": seed, "fit": fit.to_dict(), "graph_metrics": metrics, "test_metric_evaluations": 0}
                    except Exception as error:
                        return {"status": "failed", "fitness": 1e30, "candidate_model_seed": seed, "graph_metrics": metrics, "error_type": type(error).__name__, "error": str(error), "test_metric_evaluations": 0}

                before = time.perf_counter()
                options = dict(evaluator=evaluator, representation=representation, edge_count=original_edges.shape[0], seed=search_seed, budget=config.search.candidate_budget)
                if method == "evolution":
                    outcome = evolutionary_graph_search(**options, population_size=config.search.population_size, elite_count=config.search.elite_count, tournament_size=config.search.tournament_size, crossover_probability=config.search.crossover_probability, mutation_probability=config.search.mutation_probability, direct_mutation_probability=config.search.direct_mutation_probability)
                else:
                    outcome = random_graph_search(**options)
                run = outcome.to_dict()
                run["search_wall_time_seconds"] = time.perf_counter() - before
                runs.append(run)
                write_json_atomic(run_path, run)
                print(f"Completed {representation} {method} seed {search_seed}: {len(outcome.evaluations)}/{config.search.candidate_budget}", flush=True)

    pretest = {
        "schema_version": "phase5-pretest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_config_sha256": _sha256(config_path),
        "test_metrics_used_for_search": False,
        "selected_graphs": [{"representation": run["representation"], "method": run["method"], "search_seed": run["seed"], "specification": run["best"]["specification"], "fitness": run["best"]["fitness"], "graph_metrics": run["best"]["graph_metrics"]} for run in runs],
    }
    pretest_path = output_directory / "pretest_selection.json"
    if pretest_path.exists():
        existing = json.loads(pretest_path.read_text(encoding="utf-8"))
        if existing["selected_graphs"] != pretest["selected_graphs"]:
            raise ValueError("Existing frozen graph selections differ from search results.")
    else:
        write_json_atomic(pretest_path, pretest)

    final_records = []
    if not smoke:
        test_indices, test_targets = _supervision(data, "test")
        for run in runs:
            specification = _spec_from_record(run["best"])
            sparse = decode(specification)
            graph_edges = sparse.edge_index.to(device)
            for evaluation_seed in config.search.final_evaluation_seeds:
                final_path = output_directory / "final_evaluations" / f"{run['representation']}_{run['method']}_search{run['seed']}_eval{evaluation_seed}.json"
                if final_path.exists():
                    final_records.append(json.loads(final_path.read_text(encoding="utf-8")))
                    continue
                configure_reproducibility(evaluation_seed, config.deterministic, config.num_threads)
                model = GCN(data.num_features, dataset_statistics["num_classes"], config.model).to(device)
                fit = fit_with_validation(model, data.x, graph_edges, train_indices, train_targets, validation_indices, validation_targets, dataset_statistics["num_classes"], _training_config(config.final_training, evaluation_seed))
                record = {
                    "representation": run["representation"], "method": run["method"], "search_seed": run["seed"], "evaluation_seed": evaluation_seed,
                    "specification": run["best"]["specification"], "search_fitness": run["best"]["fitness"], "fit": fit.to_dict(),
                    "locked_test_metrics": evaluate_supervision(model, data.x, graph_edges, test_indices, test_targets, dataset_statistics["num_classes"]),
                    "test_metric_evaluations": 1, "graph_metrics": graph_structure_metrics(graph_edges, data.num_nodes, original_edges.shape[0]),
                    "parameter_count": parameter_count(model), "inference_latency": measure_inference_latency(model, data.x, graph_edges, config.evaluation.inference_warmup, config.evaluation.inference_repeats),
                }
                final_records.append(record)
                write_json_atomic(final_path, record)

    completed_at = datetime.now(timezone.utc)
    manifest = {
        "schema_version": "phase5-v1", "experiment_id": output_directory.name,
        "started_at_utc": started_at.isoformat(), "completed_at_utc": completed_at.isoformat(), "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "test_metrics_used_for_search": False, "pretest_selection_sha256": _sha256(pretest_path), "dataset": dataset_statistics,
        "information_boundary": {"features": "all-node row-normalized features, transductive and label-free", "topology": "full observed topology for candidate construction", "labels": "training labels fit weights; validation labels select candidates; test labels locked until final evaluation", "isolated_nodes": "allowed and measured; no connectivity repair"},
        "budget": {"expected_candidate_evaluations": len(config.search.representations) * len(config.search.methods) * len(config.search.search_seeds) * config.search.candidate_budget, "completed_candidate_evaluations": sum(run["evaluations_completed"] for run in runs), "final_retrains": len(final_records)},
        "search_runs": runs, "search_aggregate": _aggregate_search(runs), "final_evaluations": final_records, "final_aggregate": _aggregate_final(final_records) if final_records else None,
        "environment": collect_environment(),
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    lock_handle.close()
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search/cora_graph_search.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run four tiny no-test searches.")
    parser.add_argument("--resume", help="Resume a full run from an existing directory.")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_graph_search_config(arguments.config)
    output = run_experiment(config, arguments.config, smoke=arguments.smoke, resume_directory=arguments.resume)
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
