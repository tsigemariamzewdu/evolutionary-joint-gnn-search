"""Run the matched Phase 4 evolutionary and random architecture searches."""

from __future__ import annotations

import argparse
import fcntl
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
    ArchitectureSearchExperimentConfig,
    SearchTrainingConfig,
    TrainingConfig,
    load_architecture_search_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_cost,
)
from joint_gnn_search.search.architecture import evolutionary_search, random_search
from joint_gnn_search.training.reproducibility import (
    configure_reproducibility,
    resolve_device,
)
from joint_gnn_search.training.trainer import (
    evaluate_supervision,
    fit_with_validation,
    measure_inference_latency,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, f"{split}_mask")
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return indices, data.y[indices]


def _training_config(
    config: SearchTrainingConfig, seed: int
) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_epochs=config.max_epochs,
        patience=config.patience,
        min_delta=config.min_delta,
        seeds=[seed],
    )


def _candidate_seed(search_seed: int, encoding: tuple[int, ...]) -> int:
    payload = f"{search_seed}:" + ",".join(str(value) for value in encoding)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _summary(values: Iterable[float]) -> dict[str, Any]:
    observations = [float(value) for value in values]
    if not observations:
        raise ValueError("Cannot summarize an empty sequence.")
    count = len(observations)
    mean = float(statistics.fmean(observations))
    sample_sd = float(statistics.stdev(observations)) if count > 1 else 0.0
    margin = (
        float(student_t.ppf(0.975, count - 1)) * sample_sd / math.sqrt(count)
        if count > 1
        else 0.0
    )
    return {
        "count": count,
        "mean": mean,
        "sample_standard_deviation": sample_sd,
        "confidence_interval_95": [mean - margin, mean + margin],
        "minimum": min(observations),
        "maximum": max(observations),
    }


def _smoke_config(
    config: ArchitectureSearchExperimentConfig,
) -> ArchitectureSearchExperimentConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        candidate_training=replace(
            config.candidate_training, max_epochs=2, patience=2
        ),
        final_training=replace(config.final_training, max_epochs=2, patience=2),
        search=replace(
            config.search,
            search_seeds=[config.search.search_seeds[0]],
            candidate_budget=12,
            population_size=4,
            elite_count=1,
            tournament_size=2,
            final_evaluation_seeds=[config.search.final_evaluation_seeds[0]],
        ),
        evaluation=replace(config.evaluation, inference_warmup=1, inference_repeats=2),
    )


def _aggregate_search(search_runs: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in ("evolution", "random"):
        group = [run for run in search_runs if run["method"] == method]
        output[method] = {
            "runs": len(group),
            "best_validation_loss": _summary(
                run["best"]["fitness"] for run in group
            ),
            "search_wall_time_seconds": _summary(
                run["search_wall_time_seconds"] for run in group
            ),
            "candidate_epochs": _summary(
                sum(
                    record["fit"]["epochs_completed"]
                    for record in run["evaluations"]
                    if record["status"] == "completed"
                )
                for run in group
            ),
            "duplicate_proposals": _summary(
                run["duplicate_proposals"] for run in group
            ),
            "cache_hits": _summary(run["cache_hits"] for run in group),
            "repaired_proposals": _summary(
                run["repaired_proposals"] for run in group
            ),
            "candidate_failures": sum(
                record["status"] != "completed"
                for run in group
                for record in run["evaluations"]
            ),
        }
    return output


FINAL_METRICS = {
    "validation_loss": ("fit", "frozen_validation_metrics", "loss"),
    "validation_accuracy": ("fit", "frozen_validation_metrics", "accuracy"),
    "validation_macro_f1": ("fit", "frozen_validation_metrics", "macro_f1"),
    "test_loss": ("locked_test_metrics", "loss"),
    "test_accuracy": ("locked_test_metrics", "accuracy"),
    "test_macro_f1": ("locked_test_metrics", "macro_f1"),
    "training_wall_time_seconds": ("fit", "training_wall_time_seconds"),
    "inference_median_milliseconds": ("inference_latency", "median_milliseconds"),
    "trainable_parameters": ("cost", "trainable_parameters"),
    "directed_edge_messages": ("cost", "directed_edge_messages"),
}


def _value(record: dict[str, Any], path: tuple[str, ...]) -> float:
    current: Any = record
    for key in path:
        current = current[key]
    return float(current)


def _aggregate_final(final_records: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    outer_values: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for method in ("evolution", "random"):
        method_records = [record for record in final_records if record["method"] == method]
        for metric, path in FINAL_METRICS.items():
            by_search_seed: dict[int, list[float]] = defaultdict(list)
            for record in method_records:
                by_search_seed[int(record["search_seed"])].append(_value(record, path))
            for search_seed, values in by_search_seed.items():
                outer_values[method][metric][search_seed] = statistics.fmean(values)
        aggregate[method] = {
            "selected_search_runs": len({record["search_seed"] for record in method_records}),
            "retraining_records": len(method_records),
            "primary_uncertainty_unit": (
                "three outer search-seed means after averaging three final retrains"
            ),
            "outer_seed_marginal_summary": {
                metric: _summary(values.values())
                for metric, values in outer_values[method].items()
            },
        }

    paired: dict[str, Any] = {}
    for metric in FINAL_METRICS:
        differences = [
            outer_values["evolution"][metric][seed]
            - outer_values["random"][metric][seed]
            for seed in sorted(outer_values["evolution"][metric])
        ]
        paired[metric] = _summary(differences)
    aggregate["paired_evolution_minus_random"] = paired
    return aggregate


def run_experiment(
    config: ArchitectureSearchExperimentConfig,
    config_path: str | Path,
    smoke: bool = False,
    resume_directory: str | Path | None = None,
) -> Path:
    """Run all matched searches, then locked final evaluation unless smoke."""

    if smoke and resume_directory is not None:
        raise ValueError("A smoke run cannot resume a full experiment.")
    if smoke:
        config = _smoke_config(config)
    device = resolve_device(config.device)
    protocol_mode = "search_smoke_no_test" if smoke else "locked_full_search"
    if resume_directory is None:
        experiment_id = f"{config.experiment_name}_{_timestamp()}"
        output_directory = Path(config.output.root) / experiment_id
        output_directory.mkdir(parents=True, exist_ok=False)
        started_at = datetime.now(timezone.utc)
        write_json_atomic(
            output_directory / "resolved_config.json",
            {
                "schema_version": "phase4-v1",
                "created_at_utc": started_at.isoformat(),
                "protocol_mode": protocol_mode,
                "source_config": str(config_path),
                "source_config_sha256": _sha256(config_path),
                "config": config.to_dict(),
            },
        )
    else:
        output_directory = Path(resume_directory)
        resolved_path = output_directory / "resolved_config.json"
        if not resolved_path.is_file():
            raise ValueError("Resume directory has no resolved_config.json.")
        import json

        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        if resolved["protocol_mode"] != "locked_full_search":
            raise ValueError("Only a locked full search can be resumed.")
        if resolved["source_config_sha256"] != _sha256(config_path):
            raise ValueError("Current source config differs from the interrupted run.")
        if resolved["config"] != config.to_dict():
            raise ValueError("Resolved config differs from the interrupted run.")
        experiment_id = output_directory.name
        if "created_at_utc" in resolved:
            started_at = datetime.fromisoformat(resolved["created_at_utc"])
        else:
            started_at = datetime.fromtimestamp(
                resolved_path.stat().st_mtime, tz=timezone.utc
            )
    lock_handle = (output_directory / ".run.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_handle.close()
        raise RuntimeError(
            f"Another process is already writing to {output_directory}."
        ) from error
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(f"pid={__import__('os').getpid()}\n")
    lock_handle.flush()

    data, dataset_statistics = load_cora(config.dataset)
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    search_runs: list[dict[str, Any]] = []

    for method in config.search.methods:
        for search_seed in config.search.search_seeds:
            run_path = Path("search_runs") / f"{method}_seed{search_seed}.json"
            existing_path = output_directory / run_path
            if existing_path.is_file():
                import json

                run_record = json.loads(existing_path.read_text(encoding="utf-8"))
                if (
                    run_record["method"] != method
                    or run_record["seed"] != search_seed
                    or run_record["evaluations_completed"]
                    != config.search.candidate_budget
                    or any(
                        record["test_metric_evaluations"] != 0
                        for record in run_record["evaluations"]
                    )
                ):
                    raise ValueError(f"Invalid completed search artifact: {existing_path}")
                search_runs.append(run_record)
                print(
                    f"Resumed completed {method} seed {search_seed}: "
                    f"{run_record['evaluations_completed']}/{config.search.candidate_budget} candidates",
                    flush=True,
                )
                continue

            def evaluator(specification: ArchitectureSpec) -> dict[str, Any]:
                model_seed = _candidate_seed(search_seed, specification.encode())
                configure_reproducibility(
                    model_seed, config.deterministic, config.num_threads
                )
                model = ConfigurableGNN(
                    in_channels=data.num_features,
                    out_channels=dataset_statistics["num_classes"],
                    specification=specification,
                ).to(device)
                try:
                    fit = fit_with_validation(
                        model=model,
                        x=data.x,
                        edge_index=data.edge_index,
                        train_indices=train_indices,
                        train_targets=train_targets,
                        validation_indices=validation_indices,
                        validation_targets=validation_targets,
                        num_classes=dataset_statistics["num_classes"],
                        config=_training_config(config.candidate_training, model_seed),
                    )
                    return {
                        "status": "completed",
                        "fitness": fit.best_validation_loss,
                        "candidate_model_seed": model_seed,
                        "fit": fit.to_dict(),
                        "cost": architecture_cost(
                            model,
                            specification,
                            stored_directed_edges=int(data.edge_index.shape[1]),
                            num_nodes=data.num_nodes,
                        ),
                        "test_metric_evaluations": 0,
                    }
                except Exception as error:
                    return {
                        "status": "failed",
                        "fitness": 1e30,
                        "candidate_model_seed": model_seed,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "test_metric_evaluations": 0,
                    }

            search_started = time.perf_counter()
            if method == "evolution":
                outcome = evolutionary_search(
                    evaluator,
                    seed=search_seed,
                    budget=config.search.candidate_budget,
                    population_size=config.search.population_size,
                    elite_count=config.search.elite_count,
                    tournament_size=config.search.tournament_size,
                    crossover_probability=config.search.crossover_probability,
                    mutation_probability=config.search.mutation_probability,
                )
            else:
                outcome = random_search(
                    evaluator,
                    seed=search_seed,
                    budget=config.search.candidate_budget,
                )
            run_record = outcome.to_dict()
            run_record["search_wall_time_seconds"] = time.perf_counter() - search_started
            search_runs.append(run_record)
            write_json_atomic(output_directory / run_path, run_record)
            print(
                f"Completed {method} seed {search_seed}: "
                f"{len(outcome.evaluations)}/{config.search.candidate_budget} candidates",
                flush=True,
            )

    pretest_payload = {
        "schema_version": "phase4-pretest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_config_sha256": _sha256(config_path),
        "test_metrics_used_for_search": False,
        "search_runs_completed": len(search_runs),
        "selected_architectures": [
            {
                "method": run["method"],
                "search_seed": run["seed"],
                "encoding": run["best"]["encoding"],
                "specification": run["best"]["specification"],
                "fitness": run["best"]["fitness"],
            }
            for run in search_runs
        ],
    }
    pretest_path = output_directory / "pretest_selection.json"
    if pretest_path.is_file():
        import json

        existing_pretest = json.loads(pretest_path.read_text(encoding="utf-8"))
        if existing_pretest["selected_architectures"] != pretest_payload["selected_architectures"]:
            raise ValueError("Existing pre-test selection differs from resumed searches.")
    else:
        write_json_atomic(pretest_path, pretest_payload)
    pretest_sha256 = _sha256(pretest_path)

    final_records: list[dict[str, Any]] = []
    if not smoke:
        for run in search_runs:
            specification = ArchitectureSpec.decode(tuple(run["best"]["encoding"]))
            for evaluation_seed in config.search.final_evaluation_seeds:
                record_path = Path("final_evaluations") / (
                    f"{run['method']}_search{run['seed']}_eval{evaluation_seed}.json"
                )
                existing_path = output_directory / record_path
                if existing_path.is_file():
                    import json

                    existing_record = json.loads(
                        existing_path.read_text(encoding="utf-8")
                    )
                    if (
                        existing_record["encoding"] != list(specification.encode())
                        or existing_record["test_metric_evaluations"] != 1
                    ):
                        raise ValueError(
                            f"Invalid completed final-evaluation artifact: {existing_path}"
                        )
                    final_records.append(existing_record)
                    continue
                configure_reproducibility(
                    evaluation_seed, config.deterministic, config.num_threads
                )
                model = ConfigurableGNN(
                    in_channels=data.num_features,
                    out_channels=dataset_statistics["num_classes"],
                    specification=specification,
                ).to(device)
                fit = fit_with_validation(
                    model=model,
                    x=data.x,
                    edge_index=data.edge_index,
                    train_indices=train_indices,
                    train_targets=train_targets,
                    validation_indices=validation_indices,
                    validation_targets=validation_targets,
                    num_classes=dataset_statistics["num_classes"],
                    config=_training_config(config.final_training, evaluation_seed),
                )
                test_indices, test_targets = _supervision(data, "test")
                locked_test_metrics = evaluate_supervision(
                    model,
                    data.x,
                    data.edge_index,
                    test_indices,
                    test_targets,
                    dataset_statistics["num_classes"],
                )
                record = {
                    "method": run["method"],
                    "search_seed": run["seed"],
                    "evaluation_seed": evaluation_seed,
                    "encoding": specification.encode(),
                    "specification": specification.to_dict(),
                    "search_fitness": run["best"]["fitness"],
                    "fit": fit.to_dict(),
                    "locked_test_metrics": locked_test_metrics,
                    "test_metric_evaluations": 1,
                    "cost": architecture_cost(
                        model,
                        specification,
                        stored_directed_edges=int(data.edge_index.shape[1]),
                        num_nodes=data.num_nodes,
                    ),
                    "inference_latency": measure_inference_latency(
                        model,
                        data.x,
                        data.edge_index,
                        config.evaluation.inference_warmup,
                        config.evaluation.inference_repeats,
                    ),
                }
                final_records.append(record)
                write_json_atomic(output_directory / record_path, record)

    completed_at = datetime.now(timezone.utc)
    manifest = {
        "schema_version": "phase4-v1",
        "experiment_id": experiment_id,
        "protocol_mode": protocol_mode,
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "test_metrics_used_for_search": False,
        "test_metric_evaluations_per_final_retrain": 0 if smoke else 1,
        "pretest_selection_sha256": pretest_sha256,
        "dataset": dataset_statistics,
        "search_grid": {
            "methods": config.search.methods,
            "search_seeds": config.search.search_seeds,
            "candidate_budget_per_method_seed": config.search.candidate_budget,
            "expected_candidate_evaluations": (
                len(config.search.methods)
                * len(config.search.search_seeds)
                * config.search.candidate_budget
            ),
            "completed_candidate_evaluations": sum(
                run["evaluations_completed"] for run in search_runs
            ),
        },
        "search_runs": search_runs,
        "search_aggregate": _aggregate_search(search_runs),
        "final_evaluations": final_records,
        "final_aggregate": _aggregate_final(final_records) if final_records else None,
        "environment": collect_environment(),
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/search/cora_architecture_search.yaml",
        help="Path to the frozen Phase 4 configuration.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two 12-candidate searches at two epochs without test access.",
    )
    parser.add_argument(
        "--resume",
        help="Resume an interrupted full run from its existing result directory.",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_architecture_search_config(arguments.config)
    output_directory = run_experiment(
        config,
        arguments.config,
        smoke=arguments.smoke,
        resume_directory=arguments.resume,
    )
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
