"""Exhaustively validate the frozen Phase 3 architecture grammar on Cora."""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from joint_gnn_search.config import (
    ArchitectureValidationConfig,
    load_architecture_validation_config,
)
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.experiments.reporting import collect_environment, write_json_atomic
from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_cost,
    architecture_space_cardinality,
    iter_architecture_specs,
)
from joint_gnn_search.training.reproducibility import (
    configure_reproducibility,
    resolve_device,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _smoke_specifications() -> list[ArchitectureSpec]:
    return [
        ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False),
        ArchitectureSpec(("sage", "sage"), 32, 0.3, False),
        ArchitectureSpec(("gat", "gat"), 64, 0.0, False),
        ArchitectureSpec(("gcn", "sage", "gat"), 32, 0.3, True),
        ArchitectureSpec(("gat", "gcn", "sage", "gat"), 16, 0.5, True),
    ]


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "sample_standard_deviation": (
            float(statistics.stdev(values)) if len(values) > 1 else 0.0
        ),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
    }


def run_validation(
    config: ArchitectureValidationConfig,
    config_path: str | Path,
    smoke: bool = False,
) -> Path:
    """Run one training-label forward/backward pass for every selected spec."""

    device = resolve_device(config.device)
    specifications = (
        _smoke_specifications() if smoke else list(iter_architecture_specs())
    )
    if not smoke and len(specifications) != config.expected_specifications:
        raise RuntimeError("Enumerated architecture count does not match the frozen config.")
    if not smoke and architecture_space_cardinality() != len(specifications):
        raise RuntimeError("Architecture cardinality formula and enumeration disagree.")

    suffix = "_smoke" if smoke else ""
    experiment_id = f"{config.experiment_name}{suffix}_{_timestamp()}"
    output_directory = Path(config.output.root) / experiment_id
    output_directory.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc)
    configure_reproducibility(config.seed, config.deterministic, config.num_threads)
    data, dataset_statistics = load_cora(config.dataset)
    data = data.to(device)
    train_indices = torch.nonzero(data.train_mask, as_tuple=False).flatten()
    train_targets = data.y[train_indices]
    records: list[dict[str, Any]] = []

    for index, specification in enumerate(specifications, start=1):
        record: dict[str, Any] = {
            "index": index,
            "specification": specification.to_dict(),
            "encoding": specification.encode(),
            "status": "started",
        }
        operation_started = time.perf_counter()
        try:
            model = ConfigurableGNN(
                in_channels=data.num_features,
                out_channels=dataset_statistics["num_classes"],
                specification=specification,
            ).to(device)
            model.train()
            logits = model(data.x, data.edge_index)
            loss = torch.nn.functional.cross_entropy(
                logits[train_indices], train_targets
            )
            loss.backward()
            if logits.shape != (data.num_nodes, dataset_statistics["num_classes"]):
                raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite output or loss.")
            if any(parameter.grad is None for parameter in model.parameters()):
                raise RuntimeError("At least one trainable parameter has no gradient.")
            record.update(
                {
                    "status": "passed",
                    "loss": float(loss.detach()),
                    "output_shape": list(logits.shape),
                    "cost": architecture_cost(
                        model,
                        specification,
                        stored_directed_edges=int(data.edge_index.shape[1]),
                        num_nodes=data.num_nodes,
                    ),
                }
            )
        except Exception as error:  # Preserve every failure in the audit artifact.
            record.update(
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        record["forward_backward_wall_time_seconds"] = (
            time.perf_counter() - operation_started
        )
        records.append(record)
        if index % 100 == 0 or index == len(specifications):
            print(f"Validated {index}/{len(specifications)} architectures", flush=True)
            write_json_atomic(
                output_directory / "progress.json",
                {
                    "schema_version": "phase3-validation-v1",
                    "completed": index,
                    "expected": len(specifications),
                    "records": records,
                },
            )

    completed_at = datetime.now(timezone.utc)
    passed = [record for record in records if record["status"] == "passed"]
    failed = [record for record in records if record["status"] == "failed"]
    timings = [record["forward_backward_wall_time_seconds"] for record in records]
    parameters = [record["cost"]["trainable_parameters"] for record in passed]
    edge_messages = [record["cost"]["directed_edge_messages"] for record in passed]
    manifest = {
        "schema_version": "phase3-validation-v1",
        "experiment_id": experiment_id,
        "protocol_mode": "representative_smoke" if smoke else "exhaustive_full_space",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "elapsed_wall_time_seconds": (completed_at - started_at).total_seconds(),
        "source_config": str(config_path),
        "source_config_sha256": _sha256(config_path),
        "config": config.to_dict(),
        "dataset": dataset_statistics,
        "information_boundary": {
            "labels_used": "training labels only for one backward-pass loss",
            "validation_labels_or_metrics_used": False,
            "test_labels_or_metrics_used": False,
        },
        "architecture_space_cardinality": architecture_space_cardinality(),
        "selected_specifications": len(specifications),
        "passed": len(passed),
        "failed": len(failed),
        "timing_seconds": _summary(timings),
        "trainable_parameters": _summary([float(value) for value in parameters]),
        "directed_edge_messages": _summary([float(value) for value in edge_messages]),
        "records": records,
        "environment": collect_environment(),
    }
    write_json_atomic(output_directory / "manifest.json", manifest)
    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(specifications)} architectures failed; "
            f"see {output_directory / 'manifest.json'}."
        )
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/architecture/cora_space_validation.yaml",
        help="Path to the Phase 3 validation configuration.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Validate five representative architectures instead of all 2,025.",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_architecture_validation_config(arguments.config)
    output_directory = run_validation(config, arguments.config, smoke=arguments.smoke)
    print(f"Results written to {output_directory}")


if __name__ == "__main__":
    main()
