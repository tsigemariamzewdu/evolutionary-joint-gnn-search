"""Command-line orchestration for the approved Phase 1 Cora baseline."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from joint_gnn_search.config import BaselineConfig, load_config
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.models.gcn import GCN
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

DatasetLoader = Callable[[Any], tuple[Any, dict[str, Any]]]


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _supervision(data: Any, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, f"{split}_mask")
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return indices, data.y[indices]


def _mean_and_sample_std(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "sample_standard_deviation": (
            float(statistics.stdev(values)) if len(values) > 1 else 0.0
        ),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
    }


def _aggregate(records: list[dict[str, Any]], include_test: bool) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "runs": len(records),
        "best_epoch": _mean_and_sample_std(
            [float(record["fit"]["best_epoch"]) for record in records]
        ),
        "validation_accuracy": _mean_and_sample_std(
            [record["fit"]["frozen_validation_metrics"]["accuracy"] for record in records]
        ),
        "validation_macro_f1": _mean_and_sample_std(
            [record["fit"]["frozen_validation_metrics"]["macro_f1"] for record in records]
        ),
        "training_wall_time_seconds": _mean_and_sample_std(
            [record["fit"]["training_wall_time_seconds"] for record in records]
        ),
        "inference_median_milliseconds": _mean_and_sample_std(
            [record["inference_latency"]["median_milliseconds"] for record in records]
        ),
    }
    if include_test:
        summary["test_accuracy"] = _mean_and_sample_std(
            [record["locked_test_metrics"]["accuracy"] for record in records]
        )
        summary["test_macro_f1"] = _mean_and_sample_std(
            [record["locked_test_metrics"]["macro_f1"] for record in records]
        )
    return summary


def _smoke_config(config: BaselineConfig) -> BaselineConfig:
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_smoke",
        training=replace(
            config.training,
            max_epochs=min(2, config.training.max_epochs),
            patience=min(2, config.training.patience),
            seeds=[config.training.seeds[0]],
        ),
        evaluation=replace(
            config.evaluation,
            inference_warmup=min(1, config.evaluation.inference_warmup),
            inference_repeats=min(2, config.evaluation.inference_repeats),
        ),
    )


def run_experiment(
    config: BaselineConfig,
    config_path: str | Path,
    smoke: bool = False,
    dataset_loader: DatasetLoader = load_cora,
) -> Path:
    """Run the baseline and return the generated result directory."""

    if smoke:
        config = _smoke_config(config)
    device = resolve_device(config.device)
    experiment_id = f"{config.experiment_name}_{_timestamp()}"
    output_directory = Path(config.output.root) / experiment_id
    output_directory.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc).isoformat()

    write_json_atomic(
        output_directory / "resolved_config.json",
        {
            "config": config.to_dict(),
            "source_config": str(config_path),
            "source_config_sha256": _sha256(config_path),
            "protocol_mode": "smoke_training_only" if smoke else "locked_full_baseline",
        },
    )

    data, dataset_statistics = dataset_loader(config.dataset)
    data = data.to(device)
    train_indices, train_targets = _supervision(data, "train")
    validation_indices, validation_targets = _supervision(data, "val")
    records: list[dict[str, Any]] = []

    for seed in config.training.seeds:
        configure_reproducibility(seed, config.deterministic, config.num_threads)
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
            edge_index=data.edge_index,
            train_indices=train_indices,
            train_targets=train_targets,
            validation_indices=validation_indices,
            validation_targets=validation_targets,
            num_classes=dataset_statistics["num_classes"],
            config=config.training,
        )

        record: dict[str, Any] = {
            "seed": seed,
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
                data.edge_index,
                test_indices,
                test_targets,
                dataset_statistics["num_classes"],
            )
            record["test_metric_evaluations"] = 1

        record["inference_latency"] = measure_inference_latency(
            model,
            data.x,
            data.edge_index,
            config.evaluation.inference_warmup,
            config.evaluation.inference_repeats,
        )
        record["cuda_peak_memory_bytes"] = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        if config.output.save_checkpoint:
            checkpoint_path = output_directory / f"seed_{seed}_checkpoint.pt"
            torch.save(model.state_dict(), checkpoint_path)
            record["checkpoint"] = str(checkpoint_path)

        records.append(record)
        write_json_atomic(output_directory / f"seed_{seed}.json", record)

    completed_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "experiment_id": experiment_id,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "protocol_mode": "smoke_training_only" if smoke else "locked_full_baseline",
        "test_metrics_used_for_training_or_selection": False,
        "test_metric_evaluations_per_seed": 0 if smoke else 1,
        "dataset": dataset_statistics,
        "summary": _aggregate(records, include_test=not smoke),
        "environment": collect_environment(),
        "seed_result_files": [f"seed_{seed}.json" for seed in config.training.seeds],
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/baseline/cora_gcn.yaml",
        help="Path to the YAML experiment configuration.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two training epochs with one seed and do not access test metrics.",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_config(arguments.config)
    output_directory = run_experiment(config, arguments.config, smoke=arguments.smoke)
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
