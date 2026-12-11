"""Aggregate the frozen comparative runs and generate statistical tables."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from joint_gnn_search.experiments.reporting import write_json_atomic
from joint_gnn_search.metrics.statistics import (
    PairedWilcoxonResult,
    apply_holm_outcomes,
    paired_wilcoxon,
)

DATASETS = ("Cora", "CiteSeer", "PubMed", "Flickr")
RETENTION_RATIOS = (0.7, 0.9)
SEEDS = tuple(range(3101, 3116))
FULL_METHODS = ("full_gcn", "full_gat", "full_sage")
SPARSE_METHODS = ("random_pruning", "dropedge", "ugs")
ABLATION_CONDITIONS = (
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
)
SEED_FILE = re.compile(r"seed_(\d+)\.json$")

CellKey = tuple[str, str, float | None]
MetricReader = Callable[[dict[str, Any]], float]


def _mean_sd(values: Iterable[float]) -> dict[str, float | int]:
    sample = [float(value) for value in values]
    if not sample:
        raise ValueError("Cannot summarize an empty sample.")
    return {
        "count": len(sample),
        "mean": float(statistics.fmean(sample)),
        "sample_standard_deviation": (
            float(statistics.stdev(sample)) if len(sample) > 1 else 0.0
        ),
    }


def _read_records(directory: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob("seed_*.json")):
        match = SEED_FILE.fullmatch(path.name)
        if match is None:
            continue
        seed = int(match.group(1))
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("seed", record.get("search_seed")) != seed:
            raise ValueError(f"Seed mismatch in {path}.")
        if seed in records:
            raise ValueError(f"Duplicate seed {seed} in {directory}.")
        records[seed] = record
    return records


def _discover_cells(
    root: Path,
    kind: str,
) -> tuple[dict[CellKey, dict[int, dict[str, Any]]], list[str]]:
    cells: dict[CellKey, dict[int, dict[str, Any]]] = {}
    skipped = []
    if not root.exists():
        return cells, [f"missing root: {root}"]
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_mode") != "locked_test_once":
            skipped.append(str(manifest_path.parent))
            continue
        dataset = manifest["dataset"]["name"]
        if kind == "baseline":
            label = manifest["method"]
        elif kind == "ablation":
            label = manifest["condition"]
        else:
            raise ValueError(f"Unknown result kind: {kind}")
        retention = manifest.get("retention_ratio")
        key: CellKey = (
            str(dataset),
            str(label),
            None if retention is None else float(retention),
        )
        records = _read_records(manifest_path.parent)
        if kind == "ablation":
            for seed, record in records.items():
                if record.get("final_seed") != seed:
                    raise ValueError(f"Unpaired final seed in {manifest_path.parent}.")
                observed_macs = record["macs"]["message_passing_macs"]
                if observed_macs > record["message_passing_mac_budget"]:
                    raise ValueError(
                        f"MAC budget violation for seed {seed} in "
                        f"{manifest_path.parent}."
                    )
        existing = cells.setdefault(key, {})
        overlap = set(existing) & set(records)
        if overlap:
            raise ValueError(
                f"Duplicate completed seeds {sorted(overlap)} found for {key}; "
                "move superseded reruns out of the selected analysis root."
            )
        existing.update(records)
    return cells, skipped


def _required_keys() -> tuple[set[CellKey], set[CellKey]]:
    baselines: set[CellKey] = set()
    ablations: set[CellKey] = set()
    for dataset in DATASETS:
        baselines.update((dataset, method, None) for method in FULL_METHODS)
        baselines.update(
            (dataset, method, retention)
            for method in SPARSE_METHODS
            for retention in RETENTION_RATIOS
        )
        ablations.update((dataset, condition, 0.7) for condition in ABLATION_CONDITIONS)
        ablations.add((dataset, "full_repaired_joint", 0.9))
    return baselines, ablations


def _cell_complete(records: dict[int, dict[str, Any]]) -> bool:
    return tuple(sorted(records)) == SEEDS and all(
        record.get("test_metric_evaluations") == 1
        and "locked_test_metrics" in record
        for record in records.values()
    )


def _completeness(
    cells: dict[CellKey, dict[int, dict[str, Any]]],
    required: set[CellKey],
) -> list[dict[str, Any]]:
    output = []
    for key in sorted(required, key=repr):
        records = cells.get(key, {})
        observed = sorted(records)
        output.append(
            {
                "dataset": key[0],
                "method_or_condition": key[1],
                "retention_ratio": key[2],
                "observed_seeds": observed,
                "missing_seeds": sorted(set(SEEDS) - set(observed)),
                "unexpected_seeds": sorted(set(observed) - set(SEEDS)),
                "complete": _cell_complete(records),
            }
        )
    return output


def _metric_readers(kind: str) -> dict[str, MetricReader]:
    common: dict[str, MetricReader] = {
        "test_accuracy": lambda record: record["locked_test_metrics"]["accuracy"],
        "test_macro_f1": lambda record: record["locked_test_metrics"]["macro_f1"],
        "dirichlet_energy": lambda record: record["normalized_dirichlet_energy"],
    }
    if kind == "baseline":
        return {
            **common,
            "training_edge_retention": lambda record: record[
                "training_retention_ratio"
            ],
            "inference_edge_retention": lambda record: record["graph"][
                "retained_edge_ratio"
            ],
            "training_message_passing_macs": lambda record: record["training_macs"][
                "message_passing_macs"
            ],
            "inference_message_passing_macs": lambda record: record[
                "inference_macs"
            ]["message_passing_macs"],
            "nonzero_parameters": lambda record: record["nonzero_parameters"],
        }
    return {
        **common,
        "training_edge_retention": lambda record: record["graph"][
            "retained_edge_ratio"
        ],
        "inference_edge_retention": lambda record: record["graph"][
            "retained_edge_ratio"
        ],
        "training_message_passing_macs": lambda record: record["macs"][
            "message_passing_macs"
        ],
        "inference_message_passing_macs": lambda record: record["macs"][
            "message_passing_macs"
        ],
        "nonzero_parameters": lambda record: record["trainable_parameters"],
    }


def _summaries(
    cells: dict[CellKey, dict[int, dict[str, Any]]],
    kind: str,
) -> list[dict[str, Any]]:
    readers = _metric_readers(kind)
    output = []
    for key in sorted(cells, key=repr):
        records = cells[key]
        if not _cell_complete(records):
            continue
        row: dict[str, Any] = {
            "dataset": key[0],
            "method_or_condition": key[1],
            "retention_ratio": key[2],
            "source": kind,
        }
        for metric, reader in readers.items():
            row[metric] = _mean_sd(reader(records[seed]) for seed in SEEDS)
        output.append(row)
    return output


def _paired_accuracy(
    proposed: dict[int, dict[str, Any]],
    comparator: dict[int, dict[str, Any]],
) -> PairedWilcoxonResult:
    return paired_wilcoxon(
        [proposed[seed]["locked_test_metrics"]["accuracy"] for seed in SEEDS],
        [comparator[seed]["locked_test_metrics"]["accuracy"] for seed in SEEDS],
    )


def _baseline_tests(
    baselines: dict[CellKey, dict[int, dict[str, Any]]],
    ablations: dict[CellKey, dict[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output = []
    incomplete = []
    for dataset in DATASETS:
        for retention in RETENTION_RATIOS:
            proposed_key = (dataset, "full_repaired_joint", retention)
            comparator_keys = [
                *((dataset, method, None) for method in FULL_METHODS),
                *((dataset, method, retention) for method in SPARSE_METHODS),
            ]
            proposed = ablations.get(proposed_key, {})
            if not _cell_complete(proposed) or any(
                not _cell_complete(baselines.get(key, {}))
                for key in comparator_keys
            ):
                incomplete.append(
                    {
                        "dataset": dataset,
                        "retention_ratio": retention,
                        "reason": "Holm family requires the proposed and all six comparator cells.",
                    }
                )
                continue
            raw = [
                _paired_accuracy(proposed, baselines[key])
                for key in comparator_keys
            ]
            adjusted = apply_holm_outcomes(raw)
            for key, result in zip(comparator_keys, adjusted):
                output.append(
                    {
                        "dataset": dataset,
                        "retention_ratio": retention,
                        "proposed": "full_repaired_joint",
                        "comparator": key[1],
                        **result.to_dict(),
                    }
                )
    return output, incomplete


def _ablation_tests(
    ablations: dict[CellKey, dict[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output = []
    incomplete = []
    comparators = ABLATION_CONDITIONS[:-1]
    for dataset in DATASETS:
        proposed = ablations.get((dataset, "full_repaired_joint", 0.7), {})
        comparator_keys = [(dataset, condition, 0.7) for condition in comparators]
        if not _cell_complete(proposed) or any(
            not _cell_complete(ablations.get(key, {})) for key in comparator_keys
        ):
            incomplete.append(
                {
                    "dataset": dataset,
                    "retention_ratio": 0.7,
                    "reason": "Holm family requires all four ablation rows.",
                }
            )
            continue
        raw = [_paired_accuracy(proposed, ablations[key]) for key in comparator_keys]
        adjusted = apply_holm_outcomes(raw)
        for key, result in zip(comparator_keys, adjusted):
            output.append(
                {
                    "dataset": dataset,
                    "retention_ratio": 0.7,
                    "proposed": "full_repaired_joint",
                    "comparator": key[1],
                    **result.to_dict(),
                }
            )
    return output, incomplete


def _aggregate_wtl(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, Counter[str]] = {}
    for test in tests:
        counts.setdefault(test["comparator"], Counter())[test["outcome"]] += 1
    return [
        {
            "comparator": comparator,
            "win": counter["+"],
            "tie": counter["="],
            "loss": counter["-"],
        }
        for comparator, counter in sorted(counts.items())
    ]


def _mean_sd_text(summary: dict[str, Any], scale: float = 1.0) -> str:
    return (
        f"{scale * summary['mean']:.3f} ± "
        f"{scale * summary['sample_standard_deviation']:.3f}"
    )


def _summary_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Dataset | Method/condition | Budget | Accuracy (%) | Edge retention train/infer (%) | MP MACs train/infer | Dirichlet energy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda value: repr((value["dataset"], value["retention_ratio"], value["method_or_condition"]))):
        budget = "full" if row["retention_ratio"] is None else f"{100 * row['retention_ratio']:.0f}%"
        train_retention = row["training_edge_retention"]["mean"] * 100
        inference_retention = row["inference_edge_retention"]["mean"] * 100
        train_macs = row["training_message_passing_macs"]["mean"]
        inference_macs = row["inference_message_passing_macs"]["mean"]
        lines.append(
            "| {dataset} | {method} | {budget} | {accuracy} | {train_retention:.2f}/{inference_retention:.2f} | {train_macs:.0f}/{inference_macs:.0f} | {energy} |".format(
                dataset=row["dataset"],
                method=row["method_or_condition"],
                budget=budget,
                accuracy=_mean_sd_text(row["test_accuracy"], 100.0),
                train_retention=train_retention,
                inference_retention=inference_retention,
                train_macs=train_macs,
                inference_macs=inference_macs,
                energy=_mean_sd_text(row["dirichlet_energy"]),
            )
        )
    return lines


def _test_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Dataset | Budget | Comparator | p | Holm p | Median Δ accuracy (pp) | Rank-biserial | +/=/- |",
        "|---|---:|---|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {100 * row['retention_ratio']:.0f}% | {row['comparator']} | "
            f"{row['p_value']:.6g} | {row['adjusted_p_value']:.6g} | "
            f"{100 * row['median_difference']:.3f} | {row['rank_biserial']:.3f} | {row['outcome']} |"
        )
    return lines


def _wtl_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["| Comparator | Win | Tie | Loss |", "|---|---:|---:|---:|"]
    lines.extend(
        f"| {row['comparator']} | {row['win']} | {row['tie']} | {row['loss']} |"
        for row in rows
    )
    return lines


def _markdown(report: dict[str, Any]) -> str:
    summary_rows = report["baseline_summaries"] + report["ablation_summaries"]
    sections = [
        "# Comparative Evaluation Results",
        "",
        "Generated only from locked-test cells. Accuracy is mean ± sample SD over 15 paired seeds. `+` favors the repaired joint method after Holm correction, `-` favors the comparator, and `=` is not significant at 0.05.",
        "",
        "## Outcome and efficiency table",
        "",
        *_summary_table(summary_rows),
        "",
        "## Strong-baseline paired Wilcoxon tests",
        "",
        *_test_table(report["baseline_tests"]),
        "",
        "## Strong-baseline Win/Tie/Loss",
        "",
        *_wtl_table(report["baseline_win_tie_loss"]),
        "",
        "## Component-ablation paired Wilcoxon tests",
        "",
        *_test_table(report["ablation_tests"]),
        "",
        "## Component-ablation Win/Tie/Loss",
        "",
        *_wtl_table(report["ablation_win_tie_loss"]),
        "",
        "## Completeness",
        "",
        f"Complete baseline cells: {sum(row['complete'] for row in report['baseline_completeness'])}/{len(report['baseline_completeness'])}.",
        f"Complete ablation cells: {sum(row['complete'] for row in report['ablation_completeness'])}/{len(report['ablation_completeness'])}.",
    ]
    return "\n".join(sections) + "\n"


def analyze(
    baseline_root: Path,
    ablation_root: Path,
    output_root: Path,
    allow_incomplete: bool,
) -> Path:
    baselines, skipped_baselines = _discover_cells(baseline_root, "baseline")
    ablations, skipped_ablations = _discover_cells(ablation_root, "ablation")
    required_baselines, required_ablations = _required_keys()
    baseline_completeness = _completeness(baselines, required_baselines)
    ablation_completeness = _completeness(ablations, required_ablations)
    incomplete = [
        row
        for row in baseline_completeness + ablation_completeness
        if not row["complete"]
    ]
    if incomplete and not allow_incomplete:
        raise RuntimeError(
            f"The frozen grid has {len(incomplete)} incomplete cells. "
            "Use --allow-incomplete only for a progress report."
        )

    baseline_tests, incomplete_baseline_families = _baseline_tests(
        baselines, ablations
    )
    ablation_tests, incomplete_ablation_families = _ablation_tests(ablations)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_status": "incomplete_progress_report" if incomplete else "complete",
        "paired_seeds": list(SEEDS),
        "baseline_root": str(baseline_root),
        "ablation_root": str(ablation_root),
        "skipped_smoke_directories": skipped_baselines + skipped_ablations,
        "baseline_completeness": baseline_completeness,
        "ablation_completeness": ablation_completeness,
        "baseline_summaries": _summaries(baselines, "baseline"),
        "ablation_summaries": _summaries(ablations, "ablation"),
        "baseline_tests": baseline_tests,
        "ablation_tests": ablation_tests,
        "baseline_incomplete_test_families": incomplete_baseline_families,
        "ablation_incomplete_test_families": incomplete_ablation_families,
        "baseline_win_tie_loss": _aggregate_wtl(baseline_tests),
        "ablation_win_tie_loss": _aggregate_wtl(ablation_tests),
    }
    output_directory = output_root / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output_directory / "analysis.json", report)
    (output_directory / "tables.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    return output_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=Path("results/evaluation_baselines"),
    )
    parser.add_argument(
        "--ablation-root",
        type=Path,
        default=Path("results/evaluation_ablation"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/comparative_analysis"),
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    output = analyze(
        arguments.baseline_root,
        arguments.ablation_root,
        arguments.output_root,
        arguments.allow_incomplete,
    )
    print(f"Analysis written to {output}")


if __name__ == "__main__":
    main()
