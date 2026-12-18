"""Run the restartable 330-task D-022 revision grid."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from joint_gnn_search.config import load_revision_guide_config


@dataclass(frozen=True)
class RevisionTask:
    dataset: str
    condition: str
    guidance: str
    retention_ratio: float
    seed: int

    @property
    def key(self) -> tuple[str, str, str, float]:
        return self.dataset, self.condition, self.guidance, self.retention_ratio


def revision_tasks(dataset: str, part: str, seeds: list[int]) -> list[RevisionTask]:
    tasks: list[RevisionTask] = []
    if part in {"component", "all"}:
        for condition in (
            "architecture_only",
            "sparsification_only",
            "joint_without_repair",
            "full_repaired_joint",
        ):
            tasks.extend(
                RevisionTask(dataset, condition, "ga", 0.7, seed) for seed in seeds
            )
        tasks.extend(
            RevisionTask(dataset, "full_repaired_joint", "ga", 0.9, seed)
            for seed in seeds
        )
    if part in {"hybrid", "all"} and dataset == "Flickr":
        for guidance in ("ga", "aco"):
            tasks.extend(
                RevisionTask(
                    dataset,
                    "full_repaired_joint",
                    guidance,
                    0.2,
                    seed,
                )
                for seed in seeds
            )
    return tasks


def _completed_seeds(root: Path) -> dict[tuple[str, str, str, float], set[int]]:
    completed: dict[tuple[str, str, str, float], set[int]] = {}
    for path in root.glob("*/seed_*.json"):
        if path.name.endswith("_pretest.json") or "_smoke_" in path.parent.name:
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            record.get("decision") != "D-022"
            or record.get("test_metric_evaluations") != 1
            or "locked_test_metrics" not in record
        ):
            continue
        key = (
            str(record["dataset"]),
            str(record["condition"]),
            str(record["guidance"]),
            float(record["retention_ratio"]),
        )
        completed.setdefault(key, set()).add(int(record["search_seed"]))
    return completed


def _command(task: RevisionTask, config_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "joint_gnn_search.experiments.phase2_revision",
        "--config",
        str(config_path),
        "--dataset",
        task.dataset,
        "--condition",
        task.condition,
        "--guidance",
        task.guidance,
        "--retention",
        str(task.retention_ratio),
        "--seed",
        str(task.seed),
    ]


def run_grid(
    dataset: str,
    part: str,
    config_path: Path,
    selected_seeds: list[int] | None,
    jobs: int,
    dry_run: bool,
) -> tuple[int, int]:
    config = load_revision_guide_config(config_path)
    seeds = list(config.protocol.search_seeds if selected_seeds is None else selected_seeds)
    if not seeds or any(seed not in config.protocol.search_seeds for seed in seeds):
        raise ValueError("Grid seeds must be a non-empty subset of 3101--3115.")
    all_tasks = revision_tasks(dataset, part, seeds)
    completed = _completed_seeds(Path(config.output.root))
    pending = [
        task
        for task in all_tasks
        if task.seed not in completed.get(task.key, set())
    ]
    skipped = len(all_tasks) - len(pending)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    for index, task in enumerate(pending, start=1):
        command = _command(task, config_path)
        print(
            f"[{index}/{len(pending)}] revision {task.dataset} {task.condition} "
            f"guidance={task.guidance} retention={task.retention_ratio} seed={task.seed}",
            flush=True,
        )
        print(" ".join(command), flush=True)
    if dry_run:
        return len(pending), skipped

    def execute(task: RevisionTask) -> RevisionTask:
        subprocess.run(_command(task, config_path), check=True, env=environment)
        return task

    if jobs == 1:
        for task in pending:
            execute(task)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = {executor.submit(execute, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    future.result()
                except Exception:
                    for other in futures:
                        other.cancel()
                    raise RuntimeError(
                        f"Revision task failed: {task.dataset} {task.condition} "
                        f"{task.guidance} r={task.retention_ratio} seed={task.seed}"
                    )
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
        choices=["component", "hybrid", "all"],
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation/phase2_revision.yaml"),
    )
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.jobs < 1:
        raise ValueError("--jobs must be at least one.")
    pending, skipped = run_grid(
        arguments.dataset,
        arguments.part,
        arguments.config,
        arguments.seed,
        arguments.jobs,
        arguments.dry_run,
    )
    mode = "listed" if arguments.dry_run else "completed"
    print(f"Revision grid {mode}: {pending} pending tasks; {skipped} already complete.")


if __name__ == "__main__":
    main()
