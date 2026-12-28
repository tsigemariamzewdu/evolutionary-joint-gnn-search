"""Audit and package a completed validation-only Cora pilot."""

from __future__ import annotations

import argparse
import itertools
import statistics as st
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from joint_gnn_search.experiments.extension_analysis import (
    compact, dominates, pareto, search_rows,
)
from joint_gnn_search.experiments.extension_fit import load_graph
from joint_gnn_search.experiments.extension_protocol import PILOT_OUTPUT, ROOT, fingerprint, load_config, plan
from joint_gnn_search.experiments.extension_records import read_json, verify_boundary, verify_record, write_csv, write_json
from joint_gnn_search.experiments.extension_search import edge_scores

CONFIG = ROOT / "configs/extension/cora_real_pilot_v1.yaml"
METHOD_LABELS = {
    "tuned_gcn": "Tuned full GCN",
    "cosine_joint_operator": "Cosine evolution",
    "learned_ranked_forest": "Learned ranking + fixed GCN",
    "learned_fixed_graph_architecture": "Learned ranking + architecture search",
    "learned_joint_random": "Learned random joint search",
    "learned_forest_joint_nsga2": "Learned NSGA-II joint search",
}
TUNED, COSINE, RANKED, FIXED, RANDOM, LEARNED = METHOD_LABELS
def arch_label(architecture):
    operators = "–".join(operator.upper() for operator in architecture["operators"])
    residual = ", residual" if architecture["residual"] else ""
    return f"{operators} ({architecture['hidden_channels']}, d={architecture['dropout']:g}{residual})"


def load_verified(output, config):
    manifest = read_json(output / "manifest.json")
    identity = manifest["identity"]
    if identity["configuration_id"] != fingerprint(config):
        raise ValueError("Pilot configuration differs from the recorded run manifest")
    jobs = plan(config)
    expected = {job.key for job in jobs}
    if present := {path.stem for path in (output / "runs").glob("*.json")} - expected:
        raise ValueError(f"Unexpected seed records in pilot directory: {sorted(present)}")
    records, missing = [], []
    for job in jobs:
        path = output / "runs" / f"{job.key}.json"
        if not path.exists():
            missing.append(job.key)
            continue
        record = read_json(path)
        marker = output / "test-boundary" / path.name
        if not verify_record(record, job, identity) or not verify_boundary(marker, record, job):
            raise ValueError(f"Failed seed or validation-only boundary verification: {job.key}")
        records.append(record)
    if not records:
        raise ValueError("The pilot has no verified seed outcomes")
    if len({(r["dataset_id"], r["split_id"]) for r in records}) != 1:
        raise ValueError("Pilot records disagree about Cora dataset or split")
    return records, missing, manifest


def seed_rows(records):
    rows = []
    for record in records:
        row = compact(record)
        search = record["search"]
        tuning = record["tuning"]
        arch = row["architecture"]
        row.update({"architecture_label": arch_label(arch), "hidden_dimension": arch["hidden_channels"],
                    "layers": len(arch["operators"]), "selected_candidate_validation_pct": None,
                    "best_candidate_validation_pct": None, "selection_gap_pp": None, "minimum_cost_candidate": None,
                    "minimum_candidate_operator_macs": None, "validation_hypervolume": None,
                    "unique_candidate_architectures": 0, "unique_optional_masks": None,
                    "mean_pairwise_mask_hamming_fraction": None, "candidate_fits_this_job": 0,
                    "full_validation_front": [], "selection_reason": "Fixed GCN on the top-ranked protected graph"})
        if search:
            archive = search["archive"]
            selected = next(c for c in archive if c["encoding_signature"] == search["selected"])
            cheapest = next(c for c in archive if c["encoding_signature"] == search["minimum_cost"])
            best = search["validation_trace"][-1]["best_accuracy"]
            optional_count = row["original_edges"] - len(search["forests"])
            masks = [np.unpackbits(np.frombuffer(bytes.fromhex(c["optional_mask_hex"]), dtype=np.uint8),
                                   count=optional_count) for c in archive]
            row.update({"selected_candidate_validation_pct": 100 * selected["validation_accuracy"],
                        "best_candidate_validation_pct": 100 * best,
                        "selection_gap_pp": 100 * (best - selected["validation_accuracy"]),
                        "minimum_cost_candidate": cheapest["encoding_signature"],
                        "minimum_candidate_operator_macs": cheapest["objectives"][1],
                        "validation_hypervolume": search["validation_trace"][-1]["hypervolume"],
                        "unique_candidate_architectures": len({fingerprint(c["architecture"]) for c in archive}),
                        "unique_optional_masks": len({c["optional_mask_hex"] for c in archive}),
                        "mean_pairwise_mask_hamming_fraction": st.fmean(
                            np.mean(a != b) for a, b in itertools.combinations(masks, 2)),
                        "candidate_fits_this_job": len(archive), "full_validation_front": search["front"],
                        "selection_reason": "Lowest operator MACs on the validation front within 0.5 pp of its best accuracy"})
        elif tuning:
            archive = tuning["archive"]
            chosen = archive[tuning["selected_index"]]
            best = max(c["validation_accuracy"] for c in archive)
            row.update({"selected_candidate_validation_pct": 100 * chosen["validation_accuracy"],
                        "best_candidate_validation_pct": 100 * best,
                        "selection_gap_pp": 100 * (best - chosen["validation_accuracy"]),
                        "unique_candidate_architectures": len({fingerprint(c["architecture"]) for c in archive}),
                        "candidate_fits_this_job": 0 if tuning["cache_hit"] else len(archive),
                        "selection_reason": "Lowest operator MACs within 0.5 pp of the best tuned validation accuracy"})
        rows.append(row)
    return rows


def method_summary(rows, jobs):
    result = []
    for method, label in METHOD_LABELS.items():
        data = [r for r in rows if r["method"] == method]
        if not data:
            continue
        scores = [r["validation_accuracy_pct"] for r in data]
        expected = sum(job.method == method for job in jobs)
        item = {**{k: data[0][k] for k in ("tier", "stage", "dataset", "budget_retention")},
                "method": method, "label": label, "seeds": len(scores), "expected_seeds": expected,
                "status": "complete_group" if len(scores) == expected else "partial_group",
                "accuracy_pct_mean": st.fmean(scores), "accuracy_pct_sd": st.stdev(scores) if len(scores) > 1 else None,
                "operator_v1_mean": st.fmean(r["operator_v1"] for r in data),
                "edge_retention_pct_mean": st.fmean(r["edge_retention_pct"] for r in data),
                "total_seconds_mean": st.fmean(r["total_seconds"] for r in data),
                "new_isolates_max": max(r["new_isolates"] for r in data),
                "selected_architectures": [r["architecture_label"] for r in data]}
        result.append(item)
    for row in result:
        this = (row["accuracy_pct_mean"], row["operator_v1_mean"])
        row["dominated_by_means"] = [
            other["label"] for other in result if other["status"] == row["status"] == "complete_group"
            and dominates((other["accuracy_pct_mean"], other["operator_v1_mean"]), this)
        ]
        row["pareto_status"] = ("partial" if row["status"] != "complete_group" else
                                "dominated" if row["dominated_by_means"] else "nondominated")
    return result


def teacher_diagnostics(records, output):
    graph, _ = load_graph("Cora")
    probabilities_by_id = {}
    for record in records:
        method = record["job"]["method"]
        teacher = record["teacher"]
        required = method in {RANKED, FIXED, RANDOM, LEARNED}
        if bool(teacher) != required:
            raise ValueError(f"Unexpected teacher access for {method}")
        if teacher:
            teacher_id = teacher["teacher_artifact_id"]
            seed = record["job"]["seed"]
            previous = probabilities_by_id.setdefault(seed, teacher_id)
            if previous != teacher_id:
                raise ValueError(f"Teacher cache is inconsistent for seed {seed}")
    idx, labels = graph.validation
    known = torch.full((graph.nodes,), -1, dtype=torch.long)
    known[idx] = labels
    pairs = graph.edges
    endpoints = known[pairs]
    both = (endpoints >= 0).all(dim=1)
    agree = (endpoints[both, 0] == endpoints[both, 1]).numpy()
    cosine = edge_scores("cosine", pairs, graph.features, 0).numpy()
    output_rows = []
    for seed, teacher_id in sorted(probabilities_by_id.items()):
        with np.load(output / "teacher-cache" / f"{teacher_id}.npz", allow_pickle=False) as cache:
            probs = torch.from_numpy(cache["probabilities"])
        scores = edge_scores("teacher", pairs, graph.features, seed, probs).numpy()
        labeled_scores = scores[both.numpy()]
        n_pos, n_neg = int(agree.sum()), int((~agree).sum())
        auc = ((rankdata(labeled_scores)[agree].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
               if n_pos and n_neg else None)
        output_rows.append({"seed": seed, "teacher_id": teacher_id,
                            "teacher_validation_accuracy_pct": 100 * float((probs[idx].argmax(1) == labels).float().mean()),
                            "teacher_validation_majority_pct": 100 * int(torch.bincount(labels).max()) / len(labels),
                            "mean_teacher_confidence": float(probs.max(dim=1).values.mean()),
                            "score_sd_all_edges": float(scores.std(ddof=1)), "score_p05": float(np.quantile(scores, 0.05)),
                            "score_p50": float(np.quantile(scores, 0.5)), "score_p95": float(np.quantile(scores, 0.95)),
                            "spearman_with_cosine": float(spearmanr(cosine, scores).statistic),
                            "validation_edge_same_class_auroc": float(auc) if auc is not None else None,
                            "validation_edges_same_class": n_pos, "validation_edges_different_class": n_neg})
    return output_rows


def runtime_projection(records):
    searches = [r for r in records if r["search"]]
    tuned = next((r for r in records if r["tuning"] and not r["tuning"]["cache_hit"]), None)
    teachers = [r for r in records if r["teacher"] and not r["teacher"]["cache_hit"]]
    if not searches or tuned is None or not teachers:
        return []
    candidate = [c for r in searches for c in r["search"]["archive"]] + tuned["tuning"]["archive"]
    fit = {
        "candidate_observed": st.fmean(c["training_seconds"] for c in candidate),
        "candidate_epoch": sum(c["training_seconds"] for c in candidate) / sum(c["epochs"] for c in candidate),
        "teacher_observed": st.fmean(r["teacher"]["training_seconds"] for r in teachers),
        "teacher_epoch": sum(r["teacher"]["training_seconds"] for r in teachers) /
        sum(min(100, r["teacher"]["best_epoch"] + 15) for r in teachers),
        "final_observed": st.fmean(r["training_seconds"] for r in records),
        "final_epoch": sum(r["training_seconds"] for r in records) / sum(r["fit"]["epochs_completed"] for r in records),
    }
    forecast = []
    for n in (15, 30):
        total = 200 + 304 * n
        observed = (160 * n + 40) * fit["candidate_observed"] + n * (
            6 * fit["final_observed"] + fit["teacher_observed"])
        overlap_max = 60 * (160 * n + 40) * fit["candidate_epoch"] + 200 * n * (
            6 * fit["final_epoch"] + fit["teacher_epoch"])
        extended = (287 * n + 200) * fit["candidate_observed"] + n * (
            16 * fit["final_observed"] + fit["teacher_observed"])
        extended_max = 60 * (287 * n + 200) * fit["candidate_epoch"] + 200 * n * (
            16 * fit["final_epoch"] + fit["teacher_epoch"])
        forecast.append({"confirmation_plan": f"Cora full {n} seeds", "jobs": 16 * n, "total_fit_operations": total,
                         "overlap_method_fit_count": 40 + 167 * n,
                         "fit_operations_on_unmeasured_methods": total - (40 + 167 * n),
                         "overlap_observed_epoch_hours": observed / 3600,
                         "overlap_epoch_cap_scenario_hours": overlap_max / 3600,
                         "full_equal_fit_pace_scenario_hours": extended / 3600,
                         "full_epoch_cap_equal_pace_scenario_hours": extended_max / 3600,
                         "interpretation": "Local CPU serial training only. Full-plan scenarios assume unmeasured fits, including UGS, have the same unit pace as measured pilot fits. Confirm on the Mac; these are neither measured finish times nor bounds."})
    return forecast


def comparisons(rows):
    keys = {(r["method"], r["seed"]): r for r in rows}
    results = []
    for method in (COSINE, RANKED, FIXED, RANDOM, TUNED):
        seeds = sorted({seed for candidate, seed in keys if candidate == LEARNED and (method, seed) in keys})
        for seed in seeds:
            left, right = keys[LEARNED, seed], keys[method, seed]
            results.append({"method": LEARNED, "comparator": method, "seed": seed,
                            "learned_validation_accuracy_pct": left["validation_accuracy_pct"],
                            "comparator_validation_accuracy_pct": right["validation_accuracy_pct"],
                            "accuracy_delta_pp": left["validation_accuracy_pct"] - right["validation_accuracy_pct"],
                            "learned_operator_macs": left["operator_v1"], "comparator_operator_macs": right["operator_v1"],
                            "mac_reduction_pct": 100 * (1 - left["operator_v1"] / right["operator_v1"]),
                            "comparator_dominates": dominates((right["validation_accuracy_pct"], right["operator_v1"]),
                                                              (left["validation_accuracy_pct"], left["operator_v1"]))})
    return results


def figures(directory, points, candidates, traces):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    colors = dict(zip(METHOD_LABELS, ("#252525", "#E69F00", "#009E73", "#56B4E9", "#CC79A7", "#0072B2")))

    def save(fig, name, data):
        fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{name}.svg", bbox_inches="tight")
        write_csv(directory / f"{name}.csv", data)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    for method, label in METHOD_LABELS.items():
        sampled = [p for p in points if p["method"] == method and p["point"] != "method_mean"]
        summarized = [p for p in points if p["method"] == method and p["point"] == "method_mean"]
        ax.scatter([p["operator_v1"] / 1e6 for p in sampled], [p["accuracy_pct"] for p in sampled],
                   color=colors[method], alpha=0.32, label=label if not summarized and sampled else None)
        for mean in summarized:
            ax.scatter(mean["operator_v1"] / 1e6, mean["accuracy_pct"], color=colors[method], s=90,
                       edgecolor="white", linewidth=0.6, label=label,
                       marker="D" if mean["nondominated_among_available"] else "o")
    ax.set(title="Cora validation accuracy and inference cost",
           xlabel="Operator inference MACs (millions)", ylabel="Validation accuracy (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    save(fig, "validation_accuracy_vs_inference_macs", points)

    comparison = [r for r in traces if r["method"] in {LEARNED, RANDOM}]
    if comparison:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        for ax, metric, factor, ylabel in zip(axes, ("best_accuracy", "hypervolume"), (100, 1),
                                              ("Best validation accuracy (%)", "Validation hypervolume")):
            for method in (LEARNED, RANDOM):
                current = [r for r in comparison if r["method"] == method]
                if not current:
                    continue
                steps = sorted({r["evaluations"] for r in current})
                values = [[r[metric] * factor for r in current if r["evaluations"] == step] for step in steps]
                means = np.array([st.fmean(v) for v in values])
                sd = np.array([st.stdev(v) if len(v) > 1 else 0 for v in values])
                ax.plot(steps, means, color=colors[method], label=METHOD_LABELS[method])
                ax.fill_between(steps, means - sd, means + sd, color=colors[method], alpha=0.13)
            ax.set(xlabel="Unique candidates evaluated", ylabel=ylabel)
        axes[0].legend(frameon=False, loc="lower right", fontsize=8)
        save(fig, "evolution_vs_random_convergence", comparison)

    seeds = sorted({r["seed"] for r in candidates})
    if seeds:
        fig, axes = plt.subplots(1, len(seeds), figsize=(3.8 * len(seeds), 4.0), squeeze=False,
                                 sharex=True, sharey=True, layout="constrained")
        for index, (ax, seed) in enumerate(zip(axes[0], seeds)):
            for method, label in METHOD_LABELS.items():
                data = [r for r in candidates if r["seed"] == seed and r["method"] == method]
                for label_rows, marker, alpha in ((data, "o", 0.24),
                                                 ([r for r in data if r["on_validation_front"]], "x", 0.9),
                                                 ([r for r in data if r["selected"]], "D", 0.85)):
                    if label_rows:
                        ax.scatter([r["operator_v1"] / 1e6 for r in label_rows],
                                   [r["validation_accuracy_pct"] for r in label_rows], marker=marker,
                                   color=colors[method], alpha=alpha,
                                   label=label if marker == "x" and index == len(seeds) - 1 else None)
            ax.set(title=f"Seed {seed}", xlabel="Operator MACs (millions)")
        axes[0, 0].set_ylabel("Candidate validation accuracy (%)")
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
        save(fig, "candidate_validation_pareto_fronts", candidates)


def render_summary(aggregates, rows, pairs, score_rows, runtime, missing):
    summary = ["# Cora real-data development pilot", "",
               "Validation only. No test outcomes or confirmatory significance tests were generated.", "",
               "| Method | Mean validation | SD (pp) | Mean MACs (M) | Mean retention | Mean wall seconds | New isolates (max) | Pareto mean |",
               "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in aggregates:
        sd = f"{row['accuracy_pct_sd']:.2f}" if row["accuracy_pct_sd"] is not None else "—"
        summary.append(f"| {row['label']} | {row['accuracy_pct_mean']:.2f}% | {sd} | {row['operator_v1_mean']/1e6:.2f} | "
                       f"{row['edge_retention_pct_mean']:.2f}% | {row['total_seconds_mean']:.2f} | "
                       f"{row['new_isolates_max']} | {row['pareto_status']} |")
    summary += ["", "## Seed-level outcomes", "",
                "| Seed | Method | Validation | MACs (M) | Edges | Seconds | Selected architecture |",
                "|---:|---|---:|---:|---:|---:|---|"]
    for row in sorted(rows, key=lambda r: (r["seed"], tuple(METHOD_LABELS).index(r["method"]))):
        summary.append(f"| {row['seed']} | {METHOD_LABELS[row['method']]} | {row['validation_accuracy_pct']:.2f}% | "
                       f"{row['operator_v1']/1e6:.2f} | {row['inference_edges']} | {row['total_seconds']:.2f} | "
                       f"{row['architecture_label']} |")
    summary += ["", "## Paired validation and computation", "",
                "Deltas favoring NSGA-II are positive. Each value is descriptive.", "",
                "| Compared against | Accuracy deltas (pp) | Mean accuracy delta (pp) | MAC savings by seed | Seeds dominated by comparator |",
                "|---|---|---:|---|---:|"]
    for name in (COSINE, RANKED, FIXED, RANDOM, TUNED):
        items = [r for r in pairs if r["comparator"] == name]
        if not items:
            continue
        accuracy = ", ".join(f"{r['accuracy_delta_pp']:+.2f}" for r in items)
        cost = ", ".join(f"{r['mac_reduction_pct']:+.1f}%" for r in items)
        summary.append(f"| {METHOD_LABELS[name]} | {accuracy} | {st.fmean(r['accuracy_delta_pp'] for r in items):+.2f} | "
                       f"{cost} | {sum(r['comparator_dominates'] for r in items)}/{len(items)} |")
    protected = [r for r in rows if r["method"] != TUNED]
    summary += ["", f"Protected runs verified: {len(protected)}. "
                f"Component-count changes: {sum(bool(r['extra_components']) for r in protected)}. "
                f"Runs adding isolated nodes: {sum(bool(r['new_isolates']) for r in protected)}.",
                "", "## Search and teacher diagnostics", ""]
    for method in (COSINE, FIXED, RANDOM, LEARNED):
        items = sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
        if items:
            arch = ", ".join(str(r["unique_candidate_architectures"]) for r in items)
            mask = ", ".join(str(r["unique_optional_masks"]) for r in items)
            gap = ", ".join(f"{r['selection_gap_pp']:.2f}" for r in items)
            summary.append(f"- **{METHOD_LABELS[method]}**. Distinct architectures by seed: {arch}. "
                           f"Distinct decoded optional masks: {mask}. Best-to-selected candidate accuracy gaps: {gap} pp.")
    for score in score_rows:
        auc = score["validation_edge_same_class_auroc"]
        auc_text = f"{auc:.3f}" if auc is not None else "unavailable"
        summary.append(f"- **Teacher {score['seed']}**. Validation accuracy {score['teacher_validation_accuracy_pct']:.2f}%, "
                       f"score SD {score['score_sd_all_edges']:.3f}, cosine rank correlation {score['spearman_with_cosine']:.3f}, "
                       f"validation endpoint label agreement AUROC {auc_text}.")
    summary += ["", "## Confirmation runtime scenarios", "",
                "Local CPU serial training-time extrapolations from measured epochs. These do not estimate Mac throughput. "
                "The full-workload extrapolation applies the observed pilot unit rates to unmeasured methods including UGS. "
                "It excludes external overhead and should be replaced with method-specific Mac measurements.", "",
                "| Plan | Training operations | Unmeasured-method operations | Observed-epoch projection | Epoch-cap pace scenario |",
                "|---|---:|---:|---:|---:|"]
    for row in runtime:
        summary.append(f"| {row['confirmation_plan']} | {row['total_fit_operations']} | "
                       f"{row['fit_operations_on_unmeasured_methods']} | {row['full_equal_fit_pace_scenario_hours']:.2f} h | "
                       f"{row['full_epoch_cap_equal_pace_scenario_hours']:.2f} h |")
    if missing:
        summary += ["", f"Unfinished planned seed records: {len(missing)}. Missing identifiers are in `coverage.json`."]
    return "\n".join(summary) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT_OUTPUT)
    parser.add_argument("--discussion", type=Path, help="Append a Markdown scientific interpretation")
    args = parser.parse_args()
    config = load_config(CONFIG)
    records, missing, manifest = load_verified(args.output, config)
    rows = seed_rows(records)
    aggregates = method_summary(rows, plan(config))
    points, relations = pareto(rows, aggregates)
    candidate, trajectories = search_rows(records)
    measures = {(r["job"]["method"], r["job"]["seed"], c["evaluation"]): c
                for r in records if r["search"] for c in r["search"]["archive"]}
    for row in candidate:
        details = measures[row["method"], row["seed"], row["evaluation"]]
        row.update({k: details[k] for k in ("optional_mask_hex", "epochs", "best_epoch", "training_seconds")})
    tuning = next((record["tuning"] for record in records if record["tuning"]), None)
    tuning_archive = [{**row, "selected": index == tuning["selected_index"], "grid_index": index + 1}
                      for index, row in enumerate(tuning["archive"])] if tuning else []
    scores = teacher_diagnostics(records, args.output)
    runtime = runtime_projection(records)
    pairs = comparisons(rows)
    tables = {"seed_level_results": rows, "aggregate_results": aggregates, "candidate_archive": candidate,
              "pareto_points": points, "pareto_dominance": relations, "runtime_estimates": runtime,
              "accuracy_and_cost_comparison": pairs, "candidate_history": trajectories, "teacher_diagnostics": scores,
              "tuning_archive": tuning_archive}
    for name, data in tables.items():
        write_csv(args.output / f"{name}.csv", data)
    write_json(args.output / "coverage.json", {"planned": len(plan(config)), "completed": len(records),
                                               "missing": missing, "test_label_evaluations": 0})
    config_directory = args.output / "resolved_configs"
    write_json(config_directory / "run_manifest.json", manifest)
    (config_directory / CONFIG.name).write_bytes(CONFIG.read_bytes())
    figures(args.output / "figures", points, candidate, trajectories)
    summary = render_summary(aggregates, rows, pairs, scores, runtime, missing)
    if args.discussion:
        summary += "\n" + args.discussion.read_text()
    (args.output / "pilot_summary.md").write_text(summary)
    print(args.output / "pilot_summary.md")


if __name__ == "__main__":
    main()
