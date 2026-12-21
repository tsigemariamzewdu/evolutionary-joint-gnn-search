"""Predeclared aggregation and paired tests for the D-022 revision study."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from joint_gnn_search.experiments.analyze_resubmission import (
    FULL_METHODS,
    SPARSE_METHODS,
    _discover_cells,
)
from joint_gnn_search.experiments.reporting import (
    create_unique_output_directory,
    write_json_atomic,
)
from joint_gnn_search.metrics.statistics import (
    apply_holm_outcomes,
    paired_wilcoxon,
)


DATASETS = ("Cora", "CiteSeer", "PubMed", "Flickr")
SEEDS = tuple(range(3101, 3116))
CONDITIONS = (
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
)
RETENTIONS = (0.7, 0.9)
RevisionKey = tuple[str, str, str, float]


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


def _required_keys() -> set[RevisionKey]:
    required: set[RevisionKey] = set()
    for dataset in DATASETS:
        required.update((dataset, condition, "ga", 0.7) for condition in CONDITIONS)
        required.add((dataset, "full_repaired_joint", "ga", 0.9))
    required.update(
        {
            ("Flickr", "full_repaired_joint", "ga", 0.2),
            ("Flickr", "full_repaired_joint", "aco", 0.2),
        }
    )
    return required


def _discover_revision(
    root: Path,
) -> tuple[dict[RevisionKey, dict[int, dict[str, Any]]], list[str]]:
    cells: dict[RevisionKey, dict[int, dict[str, Any]]] = {}
    skipped: list[str] = []
    if not root.exists():
        return cells, [f"missing root: {root}"]
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_mode") != "locked_test_once":
            skipped.append(str(manifest_path.parent))
            continue
        key: RevisionKey = (
            str(manifest["dataset"]["name"]),
            str(manifest["condition"]),
            str(manifest["guidance"]),
            float(manifest["retention_ratio"]),
        )
        records: dict[int, dict[str, Any]] = {}
        for path in sorted(manifest_path.parent.glob("seed_*.json")):
            if path.name.endswith("_pretest.json"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            seed = int(record["search_seed"])
            if seed in records:
                raise ValueError(f"Duplicate seed {seed} in {manifest_path.parent}.")
            if record.get("decision") != "D-022" or record.get("final_seed") != seed:
                raise ValueError(f"Invalid D-022 pairing in {path}.")
            if record["guide_macs"] > record["guide_mac_reference"]:
                raise ValueError(f"Guide MAC ceiling violated in {path}.")
            if record["cosine_backbone_edges"] and (
                record["graph"]["isolated_nodes"]
                > record["original_graph"]["isolated_nodes"]
            ):
                raise ValueError(f"Revision created additional isolated nodes in {path}.")
            if record["cosine_backbone_edges"] and (
                record["graph"]["connected_components"]
                != record["original_graph"]["connected_components"]
            ):
                raise ValueError(f"Cosine forest failed to preserve components in {path}.")
            records[seed] = record
        existing = cells.setdefault(key, {})
        overlap = set(existing) & set(records)
        if overlap:
            raise ValueError(f"Duplicate completed seeds {sorted(overlap)} for {key}.")
        existing.update(records)
    return cells, skipped


def _complete(records: dict[int, dict[str, Any]]) -> bool:
    return tuple(sorted(records)) == SEEDS and all(
        record.get("test_metric_evaluations") == 1
        and "locked_test_metrics" in record
        for record in records.values()
    )


def _completeness(
    cells: dict[RevisionKey, dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    output = []
    for key in sorted(_required_keys(), key=repr):
        records = cells.get(key, {})
        output.append(
            {
                "dataset": key[0],
                "condition": key[1],
                "guidance": key[2],
                "retention_ratio": key[3],
                "observed_seeds": sorted(records),
                "missing_seeds": sorted(set(SEEDS) - set(records)),
                "complete": _complete(records),
            }
        )
    return output


def _summaries(
    cells: dict[RevisionKey, dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    output = []
    for key in sorted(cells, key=repr):
        records = cells[key]
        if not _complete(records):
            continue
        row: dict[str, Any] = {
            "dataset": key[0],
            "condition": key[1],
            "guidance": key[2],
            "retention_ratio": key[3],
        }
        readers = {
            "test_accuracy": lambda value: value["locked_test_metrics"]["accuracy"],
            "test_macro_f1": lambda value: value["locked_test_metrics"]["macro_f1"],
            "retained_edge_ratio": lambda value: value["graph"]["retained_edge_ratio"],
            "guide_macs": lambda value: value["guide_macs"],
            "message_passing_macs": lambda value: value["macs"]["message_passing_macs"],
            "dirichlet_energy": lambda value: value["normalized_dirichlet_energy"],
            "isolated_nodes": lambda value: value["graph"]["isolated_nodes"],
        }
        for name, reader in readers.items():
            row[name] = _mean_sd(reader(records[seed]) for seed in SEEDS)
        output.append(row)
    return output


def _paired(
    proposed: dict[int, dict[str, Any]],
    comparator: dict[int, dict[str, Any]],
):
    return paired_wilcoxon(
        [proposed[seed]["locked_test_metrics"]["accuracy"] for seed in SEEDS],
        [comparator[seed]["locked_test_metrics"]["accuracy"] for seed in SEEDS],
    )


def _baseline_tests(
    baselines: dict[tuple[str, str, float | None], dict[int, dict[str, Any]]],
    revisions: dict[RevisionKey, dict[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for retention in RETENTIONS:
            proposed = revisions.get(
                (dataset, "full_repaired_joint", "ga", retention), {}
            )
            comparator_keys = [
                *((dataset, method, None) for method in FULL_METHODS),
                *((dataset, method, retention) for method in SPARSE_METHODS),
            ]
            if not _complete(proposed) or any(
                not _complete(baselines.get(key, {})) for key in comparator_keys
            ):
                incomplete.append(
                    {
                        "dataset": dataset,
                        "retention_ratio": retention,
                        "reason": "Requires revised method and all six baseline cells.",
                    }
                )
                continue
            adjusted = apply_holm_outcomes(
                [_paired(proposed, baselines[key]) for key in comparator_keys]
            )
            for key, result in zip(comparator_keys, adjusted):
                output.append(
                    {
                        "dataset": dataset,
                        "retention_ratio": retention,
                        "proposed": "cosine_pareto_joint",
                        "comparator": key[1],
                        **result.to_dict(),
                    }
                )
    return output, incomplete


def _component_tests(
    revisions: dict[RevisionKey, dict[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    comparators = CONDITIONS[:-1]
    for dataset in DATASETS:
        proposed = revisions.get(
            (dataset, "full_repaired_joint", "ga", 0.7), {}
        )
        keys = [(dataset, condition, "ga", 0.7) for condition in comparators]
        if not _complete(proposed) or any(
            not _complete(revisions.get(key, {})) for key in keys
        ):
            incomplete.append(
                {
                    "dataset": dataset,
                    "reason": "Requires all four revised component rows.",
                }
            )
            continue
        adjusted = apply_holm_outcomes(
            [_paired(proposed, revisions[key]) for key in keys]
        )
        for key, result in zip(keys, adjusted):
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


def _aco_test(
    revisions: dict[RevisionKey, dict[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ga = revisions.get(("Flickr", "full_repaired_joint", "ga", 0.2), {})
    aco = revisions.get(("Flickr", "full_repaired_joint", "aco", 0.2), {})
    if not _complete(ga) or not _complete(aco):
        return [], [
            {
                "dataset": "Flickr",
                "retention_ratio": 0.2,
                "reason": "Requires all 15 paired GA and GA+ACO outcomes.",
            }
        ]
    result = apply_holm_outcomes([_paired(aco, ga)])[0]
    return [
        {
            "dataset": "Flickr",
            "retention_ratio": 0.2,
            "proposed": "ga_aco",
            "comparator": "ga",
            **result.to_dict(),
        }
    ], []


def _wtl(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, Counter[str]] = {}
    for test in tests:
        counts.setdefault(test["comparator"], Counter())[test["outcome"]] += 1
    return [
        {
            "comparator": comparator,
            "win": count["+"],
            "tie": count["="],
            "loss": count["-"],
        }
        for comparator, count in sorted(counts.items())
    ]


def _mean_sd_text(summary: dict[str, Any], scale: float = 1.0) -> str:
    return (
        f"{scale * summary['mean']:.3f} ± "
        f"{scale * summary['sample_standard_deviation']:.3f}"
    )


def _summary_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Dataset | Condition | Guidance | Retention | Accuracy (%) | Protocol MACs (M), mean ± SD | Audit MP MACs (M), mean ± SD | Isolated nodes |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['condition']} | {row['guidance']} | "
            f"{100 * row['retention_ratio']:.0f}% | "
            f"{_mean_sd_text(row['test_accuracy'], 100)} | "
            f"{_mean_sd_text(row['guide_macs'], 1e-6)} | "
            f"{_mean_sd_text(row['message_passing_macs'], 1e-6)} | "
            f"{row['isolated_nodes']['mean']:.2f} |"
        )
    return lines


def _test_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Dataset | Retention | Comparator | p | Holm p | Median delta (pp) | Rank-biserial | +/=/- |",
        "|---|---:|---|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {100 * row['retention_ratio']:.0f}% | "
            f"{row['comparator']} | {row['p_value']:.6g} | "
            f"{row['adjusted_p_value']:.6g} | "
            f"{100 * row['median_difference']:.3f} | "
            f"{row['rank_biserial']:.3f} | {row['outcome']} |"
        )
    return lines


def _markdown(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Phase 2 Revision-Guide Results",
            "",
            "Generated only from completed D-022 locked-test cells. Positive outcomes favor the method named as proposed; all tests are paired, two-sided Wilcoxon tests with Pratt zero handling.",
            "",
            "## Revised method and component outcomes",
            "",
            *_summary_table(report["revision_summaries"]),
            "",
            "## Revised method versus six strong baselines",
            "",
            *_test_table(report["baseline_tests"]),
            "",
            "## Revised component ablation",
            "",
            *_test_table(report["component_tests"]),
            "",
            "## Flickr 80%-sparsity ACO ablation",
            "",
            *_test_table(report["aco_tests"]),
            "",
            "## Feasibility boundary",
            "",
            "The cosine maximum spanning forest limits maximum sparsity to 50.17% on Cora, 36.53% on CiteSeer, 55.52% on PubMed, and 80.16% on Flickr. The requested 90% sparsity is infeasible on all four datasets without dropping protected observed edges or inventing new edges.",
            "",
            "## Completeness",
            "",
            f"Complete revision cells: {sum(row['complete'] for row in report['revision_completeness'])}/{len(report['revision_completeness'])}.",
        ]
    ) + "\n"


def analyze(
    baseline_root: Path,
    revision_root: Path,
    output_root: Path,
    allow_incomplete: bool,
) -> Path:
    baselines, skipped_baselines = _discover_cells(baseline_root, "baseline")
    revisions, skipped_revisions = _discover_revision(revision_root)
    completeness = _completeness(revisions)
    incomplete = [row for row in completeness if not row["complete"]]
    if incomplete and not allow_incomplete:
        raise RuntimeError(
            f"The D-022 grid has {len(incomplete)} incomplete cells. "
            "Use --allow-incomplete only for a progress report."
        )
    baseline_tests, baseline_incomplete = _baseline_tests(baselines, revisions)
    component_tests, component_incomplete = _component_tests(revisions)
    aco_tests, aco_incomplete = _aco_test(revisions)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_status": "incomplete_progress_report" if incomplete else "complete",
        "paired_seeds": list(SEEDS),
        "baseline_root": str(baseline_root),
        "revision_root": str(revision_root),
        "skipped_directories": skipped_baselines + skipped_revisions,
        "revision_completeness": completeness,
        "revision_summaries": _summaries(revisions),
        "baseline_tests": baseline_tests,
        "component_tests": component_tests,
        "aco_tests": aco_tests,
        "baseline_incomplete_test_families": baseline_incomplete,
        "component_incomplete_test_families": component_incomplete,
        "aco_incomplete_test_families": aco_incomplete,
        "baseline_win_tie_loss": _wtl(baseline_tests),
        "component_win_tie_loss": _wtl(component_tests),
    }
    output = create_unique_output_directory(
        output_root,
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    write_json_atomic(output / "analysis.json", report)
    (output / "tables.md").write_text(_markdown(report), encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=Path("results/evaluation_baselines"),
    )
    parser.add_argument(
        "--revision-root",
        type=Path,
        default=Path("results/phase2_revision"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/phase2_revision_analysis"),
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    output = analyze(
        arguments.baseline_root,
        arguments.revision_root,
        arguments.output_root,
        arguments.allow_incomplete,
    )
    print(f"Analysis written to {output}")


if __name__ == "__main__":
    main()
