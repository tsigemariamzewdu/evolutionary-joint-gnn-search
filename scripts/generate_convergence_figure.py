"""Generate the paper's validation-only search discovery curves."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


DATASETS = ("Cora", "CiteSeer", "PubMed", "Flickr")
SEEDS = tuple(range(3101, 3116))


def _records(root: Path) -> dict[str, dict[int, dict]]:
    cells: dict[str, dict[int, dict]] = {dataset: {} for dataset in DATASETS}
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset = str(manifest["dataset"]["name"])
        if (
            manifest.get("protocol_mode") != "locked_test_once"
            or dataset not in cells
            or manifest.get("condition") != "full_repaired_joint"
            or manifest.get("guidance") != "ga"
            or float(manifest.get("retention_ratio", -1)) != 0.7
        ):
            continue
        for path in sorted(manifest_path.parent.glob("seed_*.json")):
            if path.name.endswith("_pretest.json"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("decision") != "D-022":
                continue
            seed = int(record["search_seed"])
            if seed in cells[dataset]:
                raise ValueError(f"Duplicate {dataset} seed {seed}.")
            cells[dataset][seed] = record
    for dataset, records in cells.items():
        if tuple(sorted(records)) != SEEDS:
            raise ValueError(f"{dataset} does not contain the 15 required seeds.")
    return cells


def _summaries(records: dict[str, dict[int, dict]]) -> dict[str, list[tuple]]:
    output: dict[str, list[tuple]] = {}
    for dataset, seeded in records.items():
        values: dict[int, list[float]] = {}
        for seed in SEEDS:
            for point in seeded[seed]["search"]["trace"]:
                completed = int(point["evaluations_completed"])
                values.setdefault(completed, []).append(
                    100.0 * float(point["best_validation_accuracy"])
                )
        output[dataset] = []
        for completed in sorted(values):
            sample = values[completed]
            if len(sample) != len(SEEDS):
                raise ValueError(
                    f"{dataset} evaluation {completed} has {len(sample)} seeds."
                )
            output[dataset].append(
                (
                    completed,
                    statistics.fmean(sample),
                    statistics.stdev(sample),
                )
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results/phase2_revision"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/figures/search_convergence.svg"),
    )
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "svg.hashsalt": "cosine-pareto-convergence",
        }
    )
    colors = {
        "Cora": "#2563eb",
        "CiteSeer": "#ea580c",
        "PubMed": "#15803d",
        "Flickr": "#7e22ce",
    }
    summaries = _summaries(_records(args.results_root))
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 5.9), constrained_layout=True)
    for axis, dataset in zip(axes.flat, DATASETS):
        rows = summaries[dataset]
        x = [row[0] for row in rows]
        mean = [row[1] for row in rows]
        sd = [row[2] for row in rows]
        lower = [value - spread for value, spread in zip(mean, sd)]
        upper = [value + spread for value, spread in zip(mean, sd)]
        color = colors[dataset]
        axis.fill_between(x, lower, upper, color=color, alpha=0.15, linewidth=0)
        axis.plot(x, mean, color=color, marker="o", linewidth=2.1, markersize=4.5)
        axis.set_title(dataset, loc="left", fontweight="bold")
        axis.set_xticks(x)
        axis.grid(axis="y", color="#cbd5e1", linewidth=0.7, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        padding = max(0.5, 0.12 * (max(upper) - min(lower)))
        axis.set_ylim(min(lower) - padding, max(upper) + padding)
        axis.annotate(
            f"{mean[-1]:.2f}%",
            (x[-1], mean[-1]),
            xytext=(-5, 8),
            textcoords="offset points",
            ha="right",
            color=color,
            fontweight="bold",
        )
    figure.suptitle(
        "Repaired joint GA continues discovering stronger validation candidates",
        fontsize=13,
        fontweight="bold",
    )
    figure.supxlabel("Unique candidates evaluated")
    figure.supylabel("Best validation accuracy observed so far (%)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
