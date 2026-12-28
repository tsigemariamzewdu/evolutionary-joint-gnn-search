"""Run the frozen comparative grid as restartable one-seed subprocesses."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from joint_gnn_search.config import (
    load_connectivity_ablation_config,
    load_resubmission_baseline_config,
)
from joint_gnn_search.experiments.analyze_resubmission import (
    ABLATION_CONDITIONS,
    FULL_METHODS,
    RETENTION_RATIOS,
    SEEDS,
    SPARSE_METHODS,
    _discover_cells,
)


SEEDS = tuple(range(3101, 3131))  # thirty-run replication; see docs/THIRTY_RUN_REPLICATION_PROTOCOL.md

@dataclass(frozen=True)
class GridTask:
    kind: str
    dataset: str
    label: str
    retention_ratio: float | None
    seed: int

    @property
    def key(self) -> tuple[str, str, float | None]:
        return self.dataset, self.label, self.retention_ratio


def grid_tasks(dataset: str, part: str) -> list[GridTask]:
    tasks = []
    if part in {"baselines", "all"}:
        for method in FULL_METHODS:
            tasks.extend(
                GridTask("baseline", dataset, method, None, seed) for seed in SEEDS
            )
        for method in SPARSE_METHODS:
            for retention in RETENTION_RATIOS:
                tasks.extend(
                    GridTask("baseline", dataset, method, retention, seed)
                    for seed in SEEDS
                )
    if part in {"ablation", "all"}:
        for condition in ABLATION_CONDITIONS:
            tasks.extend(
                GridTask("ablation", dataset, condition, 0.7, seed)
                for seed in SEEDS
            )
        tasks.extend(
            GridTask("ablation", dataset, "full_repaired_joint", 0.9, seed)
            for seed in SEEDS
        )
    return tasks


def _completed_seeds(
    root: Path,
    kind: str,
) -> dict[tuple[str, str, float | None], set[int]]:
    cells, _ = _discover_cells(root, kind)
    return {
        key: {
            seed
            for seed, record in records.items()
            if record.get("test_metric_evaluations") == 1
            and "locked_test_metrics" in record
        }
        for key, records in cells.items()
    }


def _command(
    task: GridTask,
    baseline_config: Path,
    ablation_config: Path,
) -> list[str]:
    if task.kind == "baseline":
        command = [
            sys.executable,
            "-m",
            "joint_gnn_search.experiments.resubmission_baselines",
            "--config",
            str(baseline_config),
            "--dataset",
            task.dataset,
            "--method",
            task.label,
            "--seed",
            str(task.seed),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "joint_gnn_search.experiments.resubmission_ablation",
            "--config",
            str(ablation_config),
            "--dataset",
            task.dataset,
            "--condition",
            task.label,
            "--seed",
            str(task.seed),
        ]
    if task.retention_ratio is not None:
        command.extend(("--retention", str(task.retention_ratio)))
    return command


def run_grid(
    dataset: str,
    part: str,
    baseline_config_path: Path,
    ablation_config_path: Path,
    dry_run: bool,
) -> tuple[int, int]:
    baseline_config = load_resubmission_baseline_config(baseline_config_path)
    ablation_config = load_connectivity_ablation_config(ablation_config_path)
    completed = {
        "baseline": _completed_seeds(
            Path(baseline_config.output.root), "baseline"
        ),
        "ablation": _completed_seeds(
            Path(ablation_config.output.root), "ablation"
        ),
    }
    pending = [
        task
        for task in grid_tasks(dataset, part)
        if task.seed not in completed[task.kind].get(task.key, set())
    ]
    skipped = len(grid_tasks(dataset, part)) - len(pending)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    for index, task in enumerate(pending, start=1):
        command = _command(task, baseline_config_path, ablation_config_path)
        print(
            f"[{index}/{len(pending)}] {task.kind} {task.dataset} "
            f"{task.label} retention={task.retention_ratio} seed={task.seed}",
            flush=True,
        )
        print(" ".join(command), flush=True)
        if not dry_run:
            subprocess.run(command, check=True, env=environment)
    return len(pending), skipped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["Cora", "CiteSeer", "PubMed", "Flickr"],
    )
    parser.add_argument(
        "--part",
        choices=["baselines", "ablation", "all"],
        default="all",
    )
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=Path("configs/evaluation/baselines.yaml"),
    )
    parser.add_argument(
        "--ablation-config",
        type=Path,
        default=Path("configs/evaluation/connectivity_ablation.yaml"),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    pending, skipped = run_grid(
        arguments.dataset,
        arguments.part,
        arguments.baseline_config,
        arguments.ablation_config,
        arguments.dry_run,
    )
    mode = "listed" if arguments.dry_run else "completed"
    print(f"Grid {mode}: {pending} pending tasks; {skipped} already complete.")


if __name__ == "__main__":
    main()
