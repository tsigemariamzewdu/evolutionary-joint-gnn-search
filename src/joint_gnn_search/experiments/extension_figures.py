"""Create vector figures from verified records with a CSV for every panel."""

from __future__ import annotations

import statistics
from collections import defaultdict

from joint_gnn_search.experiments.extension_records import write_csv

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#332288", "#56B4E9", "#555555")


def create_figures(root, rows, points, candidates, convergence, pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.right": False, "axes.spines.top": False})

    def label(name):
        return name.replace("_", " ")

    def by_method(data):
        groups = defaultdict(list)
        for row in data:
            groups[row["method"]].append(row)
        return sorted(groups.items())

    def save(figure, axis, filename, data, *, legend=False):
        if legend:
            axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
        figure.savefig(directory / f"{filename}.pdf", bbox_inches="tight")
        figure.savefig(directory / f"{filename}.svg", bbox_inches="tight")
        write_csv(directory / f"{filename}.csv", data)
        plt.close(figure)

    groups = sorted({(r["tier"], r["dataset"], r["budget_retention"]) for r in rows})
    for tier, dataset, retain in groups:
        def subset(data):
            return [r for r in data if (r["tier"], r["dataset"], r["budget_retention"]) == (tier, dataset, retain)]

        seeds = subset(rows)
        stem = f"tier{tier}_{dataset.lower()}_r{retain:g}"
        split = seeds[0]["accuracy_split"].capitalize()
        title = f"{dataset} | {split} | target retention {retain:.0%}"
        present = by_method(seeds)
        colors = {method: COLORS[i % len(COLORS)] for i, (method, _) in enumerate(present)}

        for suffix, metric, xlabel, ymetric, ylabel in (
            ("retention", "edge_retention_pct", "Inference edges retained (%)", "accuracy_pct", f"{split} accuracy (%)"),
            ("connectivity", "edge_retention_pct", "Inference edges retained (%)", "new_isolates", "New isolated nodes"),
            ("costs", "teacher_seconds", "Teacher training per seed (s)", "search_seconds", "Search per seed (s)"),
        ):
            data = [r for r in seeds if r.get(metric) is not None and r.get(ymetric) is not None]
            if not data:
                continue
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            for method, samples in by_method(data):
                ax.scatter([r[metric] for r in samples], [r[ymetric] for r in samples], label=label(method),
                           color=colors[method], s=28, marker="o", alpha=0.75)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            save(fig, ax, f"{stem}_{suffix}", [{k: r[k] for k in ("method", "seed", metric, ymetric)} for r in data],
                 legend=True)

        result = subset(points)
        if result:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            for method, samples in by_method(result):
                partial = [r for r in samples if r["point"] != "method_mean"]
                ax.scatter([x["operator_v1"] / 1e6 for x in partial], [x["accuracy_pct"] for x in partial],
                           color=colors[method], alpha=0.15, s=22)
                means = [r for r in samples if r["point"] == "method_mean"]
                for row in means:
                    ax.scatter(row["operator_v1"] / 1e6, row["accuracy_pct"],
                               marker="D" if row["nondominated_among_available"] else "o",
                               color=colors[method], s=42, label=label(method))
            ax.set(title=title, xlabel="Operator inference estimate (million MACs)", ylabel=f"{split} accuracy (%)")
            save(fig, ax, f"{stem}_pareto", result, legend=any(r["point"] == "method_mean" for r in result))

        fig, ax = plt.subplots(figsize=(8, max(3, min(8, 1.6 + 0.33 * len(present)))), layout="constrained")
        ax.boxplot([[r["accuracy_pct"] for r in rs] for _, rs in present], orientation="horizontal")
        ax.set_yticks(range(1, len(present) + 1), [label(method) for method, _ in present])
        ax.set(title=title, xlabel=f"{split} accuracy (%)")
        save(fig, ax, f"{stem}_accuracy_distribution",
             [{k: r[k] for k in ("method", "seed", "accuracy_pct")} for r in seeds])

        pareto_candidates = subset(candidates)
        if pareto_candidates:
            first_seed = min(r["seed"] for r in pareto_candidates)
            data = [r for r in pareto_candidates if r["seed"] == first_seed]
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            for method, samples in by_method(data):
                ax.scatter([r["operator_v1"] / 1e6 for r in samples], [r["validation_accuracy_pct"] for r in samples],
                           color=colors[method], alpha=0.22, label=label(method))
                front = [r for r in samples if r["on_validation_front"]]
                ax.scatter([r["operator_v1"] / 1e6 for r in front], [r["validation_accuracy_pct"] for r in front],
                           marker="x", color=colors[method], s=42)
            ax.set(title=f"{dataset} | Validation candidates, seed {first_seed}",
                   xlabel="Operator inference estimate (million MACs)", ylabel="Validation accuracy (%)")
            save(fig, ax, f"{stem}_validation_fronts", data, legend=True)

        tracks = subset(convergence)
        for cost in sorted({r["selection_cost_definition"] for r in tracks}):
            by_cost = [r for r in tracks if r["selection_cost_definition"] == cost]
            for field, ylabel in (("best_accuracy", "Best validation accuracy (%)"),
                                  ("hypervolume", "Validation hypervolume")):
                factor = 100 if field == "best_accuracy" else 1
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                for method, samples in by_method(by_cost):
                    step = defaultdict(list)
                    for row in samples:
                        step[row["evaluations"]].append(row[field] * factor)
                    horizon = sorted(step)
                    ax.plot(horizon, [statistics.fmean(step[x]) for x in horizon],
                            color=colors[method], label=label(method))
                    if any(len(y) > 1 for y in step.values()):
                        error = [statistics.stdev(step[x]) if len(step[x]) > 1 else 0 for x in horizon]
                        mean = [statistics.fmean(step[x]) for x in horizon]
                        ax.fill_between(horizon, [x - s for x, s in zip(mean, error)],
                                        [x + s for x, s in zip(mean, error)], color=colors[method], alpha=0.10)
                ax.set(title=f"{dataset} | {label(cost)}", xlabel="Unique candidate evaluations", ylabel=ylabel)
                save(fig, ax, f"{stem}_{cost}_{field}", by_cost, legend=True)

        acc_pairs = [r for r in subset(pairs) if r["metric"] == "accuracy_pct"]
        operator_pairs = {(r["proposed"], r["comparator"], r["family"], r["seed"]): r
                          for r in subset(pairs) if r["metric"] == "operator_v1"}
        if acc_pairs:
            matches = defaultdict(list)
            for row in acc_pairs:
                matches[(row["proposed"], row["comparator"])].append(row)
            fig, ax = plt.subplots(figsize=(8, max(3, 1.5 + 0.35 * len(matches))), layout="constrained")
            ax.boxplot([[r["difference_favoring_proposed"] for r in samples] for samples in matches.values()],
                       orientation="horizontal")
            ax.set_yticks(range(1, len(matches) + 1), [f"{label(a)} vs {label(b)}" for a, b in matches])
            ax.axvline(0, color="#555555", linewidth=0.8)
            ax.set(title=f"{dataset} | Paired accuracy differences", xlabel="Proposed − comparator (percentage points)")
            save(fig, ax, f"{stem}_paired_accuracy", acc_pairs)
            savings = []
            for row in acc_pairs:
                key = tuple(row[k] for k in ("proposed", "comparator", "family", "seed"))
                cost_row = operator_pairs.get(key)
                if cost_row and cost_row["comparator_value"] > 0:
                    savings.append({**row, "operator_savings_pct": (
                        100 * cost_row["difference_favoring_proposed"] / cost_row["comparator_value"])})
            if savings:
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                ax.scatter([r["operator_savings_pct"] for r in savings],
                           [r["difference_favoring_proposed"] for r in savings], alpha=0.35, color=COLORS[0])
                ax.axvline(0, color="#555555", linewidth=0.8)
                ax.axhline(0, color="#555555", linewidth=0.8)
                ax.set(title=f"{dataset} | Paired resource trade-off",
                       xlabel="Operator MAC reduction (%)", ylabel="Accuracy change (percentage points)")
                save(fig, ax, f"{stem}_compute_tradeoff", savings)
