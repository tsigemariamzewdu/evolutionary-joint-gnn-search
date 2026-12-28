"""Verified seed analysis and portable publication evidence for the extension."""

from __future__ import annotations

import hashlib
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from joint_gnn_search.experiments.extension_protocol import DATASETS, FAMILIES, METHODS, RETENTIONS, ROOT, feasibility, matrix_rows
from joint_gnn_search.experiments.extension_records import atomic_bytes, read_json, write_csv, write_json
from joint_gnn_search.metrics.statistics import apply_holm_outcomes, paired_wilcoxon

GROUP = ("tier", "stage", "dataset", "budget_retention")
UGS_METHODS = frozenset(name for name, method in METHODS.items() if method.graph == "ugs")


def grouping(row, fields=GROUP):
    return tuple(row[field] for field in fields)


def compact(record):
    job = record["job"]
    method = record["method"]
    metrics = record["test"] or record["validation"]
    teacher, search, tuning = (record.get(k) or {} for k in ("teacher", "search", "tuning"))
    cost = record["cost"]
    return {**job, "split_id": record["split_id"], "dataset_id": record["dataset_id"],
            "selection_cost_definition": method["cost"], "preprocessing": record["dataset_provenance"]["preprocessing"],
            "accuracy_pct": metrics["accuracy"] * 100, "validation_accuracy_pct": record["validation"]["accuracy"] * 100,
            "test_accuracy_pct": record["test"]["accuracy"] * 100 if record["test"] else None,
            "accuracy_split": "test" if job["stage"] == "locked" else "validation",
            "macro_f1": metrics["macro_f1"], "loss": metrics["loss"], "target_histogram": metrics["target_histogram"],
            "prediction_histogram": metrics["prediction_histogram"], "prediction_hash": metrics["prediction_hash"],
            "prediction_entropy_nats": metrics["prediction_entropy_nats"],
            "mean_softmax_entropy_nats": metrics["mean_softmax_entropy_nats"],
            "unique_predicted_classes": metrics["unique_predicted_classes"],
            "majority_accuracy_pct": metrics["majority_accuracy"] * 100, "warnings": metrics["warnings"].copy(),
            "feature_statistics": record["features"], "best_epoch": record["fit"]["best_epoch"],
            "epochs_completed": record["fit"]["epochs_completed"],
            "training_loss": record["fit"]["frozen_train_metrics"]["loss"],
            "architecture": record["selection"]["architecture"], "selector": record["selection"]["selector"],
            "selected_graph_hash": record["selection"]["edge_hash"], "ceiling": record["selection"]["ceiling"],
            "passed_ceiling": record["selection"]["cost"] <= record["selection"]["ceiling"],
            "edge_retention_pct": record["graph"]["retained_edge_ratio"] * 100,
            "test_reads": record["test_reads"], "original_edges": record["baseline_graph"]["unique_undirected_edges"],
            "inference_edges": record["graph"]["unique_undirected_edges"], "training_edges": record["training_edges"],
            "training_graph_operator_v1": record["training_graph_cost"]["operator_v1"], **cost,
            "parameter_count": record["parameter_count"], "retained_ugs_weights": record["retained_ugs_weights"],
            "dirichlet_energy": record["dirichlet_energy"], "isolated_nodes": record["graph"]["isolated_nodes"],
            "new_isolates": record["graph"]["new_isolates"], "components": record["graph"]["connected_components"],
            "extra_components": record["graph"]["extra_components"], "teacher_id": teacher.get("teacher_artifact_id"),
            "teacher_seconds": teacher.get("training_seconds"), "teacher_cache_hit": teacher.get("cache_hit"),
            "scoring_seconds": record["scoring_seconds"], "search_seconds": search.get("seconds"),
            "tuning_seconds": tuning.get("seconds"), "tuning_cache_hit": tuning.get("cache_hit"),
            "validation_evaluations": (search or tuning).get("unique_evaluations", 0),
            "training_seconds": record["training_seconds"], "total_seconds": record["total_seconds"],
            "inference_median_ms": (record.get("latency") or {}).get("median_ms"),
            **(record.get("memory") or {"process_lifetime_max_rss_bytes": None, "cuda_peak_allocated_bytes": None})}


def add_warnings(rows):
    by_method = defaultdict(list)
    for row in rows:
        by_method[grouping(row) + (row["method"],)].append(row)
    for group in by_method.values():
        patterns = Counter(row["prediction_hash"] for row in group)
        accuracies = Counter(row["accuracy_pct"] for row in group)
        for row in group:
            if row["accuracy_pct"] <= row["majority_accuracy_pct"] + 1e-12:
                row["warnings"].append("at_or_below_majority_accuracy")
            if patterns[row["prediction_hash"]] > 1:
                row["warnings"].append("identical_predictions_across_seeds")
            if len(group) > 1 and accuracies[row["accuracy_pct"]] == len(group):
                row["warnings"].append("identical_accuracy_across_group")


def pareto_inputs(rows, aggregates):
    """Withhold an entire UGS stratum from the frontier if a seed collapses."""
    fields = GROUP + ("method",)
    collapsed = {grouping(row, fields) for row in rows
                 if row["method"] in UGS_METHODS and row["unique_predicted_classes"] <= 1}
    exclusions = [{**dict(zip(fields, key)), "reason": "single_class_ugs_seed"}
                  for key in sorted(collapsed)]
    return ([r for r in rows if grouping(r, fields) not in collapsed],
            [r for r in aggregates if grouping(r, fields) not in collapsed], exclusions)


def aggregate(rows, jobs, states):
    expected, observed = defaultdict(set), defaultdict(list)
    attempted = defaultdict(set)
    keys = GROUP + ("method",)
    for job in jobs:
        if job.status == "feasible":
            expected[grouping(job.to_dict(), keys)].add(job.seed)
    for row in rows:
        observed[grouping(row, keys)].append(row)
    for row in states:
        if row["state"] in {"complete", "failed", "invalid", "blocked_test_boundary"}:
            attempted[grouping(row, keys)].add(row["seed"])
    metrics = ("accuracy_pct", "validation_accuracy_pct", "edge_retention_pct", "operator_v1", "protocol_v1",
               "dirichlet_energy", "new_isolates", "components", "extra_components", "parameter_count",
               "training_seconds", "teacher_seconds", "search_seconds", "inference_median_ms", "total_seconds",
               "process_lifetime_max_rss_bytes", "cuda_peak_allocated_bytes")
    output = []
    for key, seeds in sorted(expected.items()):
        values = observed[key]
        item = {**dict(zip(keys, key)), "seeds": len(values), "expected_seeds": len(seeds),
                "attempted_seeds": len(attempted[key]), "accuracy_split": "test" if key[1] == "locked" else "validation",
                "status": "complete_group" if {v["seed"] for v in values} == seeds
                else "partial_group" if values else "no_verified_seeds"}
        for field in metrics:
            numbers = [row[field] for row in values if row[field] is not None]
            if numbers:
                item[f"{field}_mean"] = statistics.fmean(numbers)
                item[f"{field}_sd"] = statistics.stdev(numbers) if len(numbers) > 1 else None
                item[f"{field}_median"] = statistics.median(numbers)
        output.append(item)
    return output


def bootstrap_interval(delta):
    rng = np.random.default_rng(21086)
    sampled = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
    return np.quantile(sampled, (0.025, 0.975)).tolist()


def comparisons(rows, jobs):
    expected, keyed = defaultdict(set), {}
    for job in jobs:
        if job.stage == "locked" and job.status == "feasible":
            expected[grouping(job.to_dict()) + (job.method,)].add(job.seed)
    for row in rows:
        if row["stage"] != "locked":
            continue
        key = grouping(row) + (row["method"], row["seed"])
        if key in keyed:
            raise ValueError(f"Duplicate confirmatory outcome: {key}")
        keyed[key] = row
    results, pairs = [], []
    for group in sorted({key[:-1] for key in expected}):
        for family, definitions in FAMILIES.items():
            for metric, sign in (("accuracy_pct", 1), ("operator_v1", -1)):
                pending = []
                for left, right in definitions:
                    a, b = expected[group + (left,)], expected[group + (right,)]
                    if not a or not b:
                        continue
                    wanted = a | b
                    pair_rows = []
                    for seed in sorted(a & b):
                        first = keyed.get(group + (left, seed))
                        second = keyed.get(group + (right, seed))
                        if not first or not second:
                            continue
                        if any(first[k] != second[k] for k in ("dataset_id", "split_id", "preprocessing")):
                            continue
                        pair_rows.append((seed, first, second))
                    complete = len(wanted) >= 15 and len(pair_rows) == len(wanted)
                    suspect = family == "local_ugs" and any(
                        two.get("unique_predicted_classes", 0) <= 1 for _, _, two in pair_rows
                    )
                    header = {**dict(zip(GROUP, group)), "family": family, "metric": metric,
                              "proposed": left, "comparator": right, "expected_pairs": len(wanted),
                              "matched_pairs": len(pair_rows), "status": "unavailable", "outcome": None,
                              "baseline_diagnostic_review_required": suspect}
                    if complete and not suspect:
                        proposal = [sign * one[metric] for _, one, _ in pair_rows]
                        comparator = [sign * two[metric] for _, _, two in pair_rows]
                        delta = np.asarray(proposal) - comparator
                        hypothesis = paired_wilcoxon(proposal, comparator)
                        low, high = bootstrap_interval(delta)
                        header |= {"mean_difference_favoring_proposed": float(delta.mean()), "ci95_low": low,
                                   "ci95_high": high, "all_within_own_ceiling": all(
                                       a_["passed_ceiling"] and b_["passed_ceiling"] for _, a_, b_ in pair_rows),
                                   "search_budget_proposed": pair_rows[0][1]["search_budget"],
                                   "search_budget_comparator": pair_rows[0][2]["search_budget"]}
                        pairs.extend({**dict(zip(GROUP, group)), "family": family, "metric": metric,
                                      "proposed": left, "comparator": right, "seed": seed,
                                      "proposed_value": one[metric], "comparator_value": two[metric],
                                      "difference_favoring_proposed": sign * (one[metric] - two[metric])}
                                     for seed, one, two in pair_rows)
                    else:
                        hypothesis = None
                    pending.append((header, hypothesis))
                if pending and all(test is not None for _, test in pending):
                    adjusted = apply_holm_outcomes([test for _, test in pending])
                    results.extend({**info, **test.to_dict(), "status": "corrected"}
                                   for (info, _), test in zip(pending, adjusted))
                else:
                    results.extend(info | {"status": "family_incomplete" if test else
                                           "baseline_diagnostic_review_required" if info["baseline_diagnostic_review_required"]
                                           else "unavailable",
                                           "p_value": test.p_value if test else None}
                                   for info, test in pending)
    return results, pairs


def dominates(first, second):
    return (first[0] >= second[0] and first[1] <= second[1]
            and (first[0] > second[0] or first[1] < second[1]))


def pareto(rows, aggregates):
    points, relations = [], []
    eligible = {grouping(a) + (a["method"],) for a in aggregates if a["status"] == "complete_group"}
    groups = defaultdict(list)
    for row in rows:
        groups[grouping(row) + (row["seed"],)].append((row["method"], row["accuracy_pct"], row["operator_v1"],
                                                      row["dataset_id"], row["split_id"]))
    for row in aggregates:
        if grouping(row) + (row["method"],) in eligible:
            groups[grouping(row) + ("method_mean",)].append((row["method"], row["accuracy_pct_mean"],
                                                            row["operator_v1_mean"], None, None))
    denominators = Counter()
    for key, items in groups.items():
        if len({(item[3], item[4]) for item in items}) > 1:
            continue
        for method, acc, macs, _, _ in items:
            nondominated = True
            for other, other_acc, other_macs, _, _ in items:
                if method == other:
                    continue
                worse = dominates((other_acc, other_macs), (acc, macs))
                nondominated = nondominated and not worse
                if key[-1] != "method_mean":
                    relation = (key[:-1], other, method)
                    denominators[relation + ("compared",)] += 1
                    denominators[relation + ("dominates",)] += int(worse)
            points.append({**dict(zip(GROUP, key[:-1])), "point": key[-1], "method": method,
                           "accuracy_pct": acc, "operator_v1": macs, "nondominated_among_available": nondominated})
    for (key, first, second, criterion), count in sorted(denominators.items()):
        if criterion == "compared":
            wins = denominators[(key, first, second, "dominates")]
            relations.append({**dict(zip(GROUP, key)), "dominant_method": first, "other_method": second,
                              "matched_seeds": count, "dominant_seeds": wins, "dominance_frequency": wins / count})
    return points, relations


def search_rows(records):
    candidates, trajectories = [], []
    for record in records:
        job = record["job"]
        search = record.get("search")
        if search is None:
            continue
        metadata = {**job, "selection_cost_definition": record["selection"]["cost_definition"],
                    "ceiling": search["ceiling"]}
        front = set(search["front"])
        for row in search["archive"]:
            candidates.append({**metadata, "signature": row["encoding_signature"], "evaluation": row["evaluation"],
                               "on_validation_front": row["encoding_signature"] in front,
                               "selected": row["encoding_signature"] == search["selected"],
                               "architecture": row["architecture"], "validation_accuracy_pct": 100 * row["validation_accuracy"],
                               "validation_loss": row["validation_loss"], "estimated_selection_cost": row["objectives"][1],
                               **row["cost_breakdown"]})
        for row in search["validation_trace"]:
            trajectories.append({**metadata, **row})
    return candidates, trajectories


def claim_report(rows, results, points, relations):
    out = ["# Claim verification", "", "Fresh seeds reuse previously examined public test splits.",
           "A result marked = is nonsignificant under the specified tests. Equivalence requires a separate design.", ""]
    for item in ("ugs_local_nonnegative_v1", "ugs_local_raw_v1"):
        data = [r for r in rows if r["method"] == item]
        warnings = sum(bool(r["warnings"]) for r in data)
        out.append(f"- **{item}**. {len(data)} verified diagnostic rows, {warnings} with warnings. "
                   "Inspect feature scale, predicted histograms, numerical failures and official-reference provenance.")
    for family in FAMILIES:
        cases = [r for r in results if r["family"] == family]
        wins = [r for r in cases if r["outcome"] == "+"]
        out.append(f"- **{family}**. {sum(r['status'] == 'corrected' for r in cases)} corrected tests, "
                   f"{len(wins)} directional wins across the named metrics. "
                   + ("Inspect the exact pairs, adjusted p-values and effect sizes." if cases else "Unavailable."))
    proposed = [r for r in points if r["stage"] == "locked" and r["point"] == "method_mean"
                and r["method"] == "learned_forest_joint_nsga2"]
    out.append(f"- **Mean Pareto position**. {sum(r['nondominated_among_available'] for r in proposed)} "
               f"of {len(proposed)} complete proposed groups are nondominated among available methods.")
    gcn = [r for r in relations if r["stage"] == "locked" and r["dominant_method"] == "tuned_gcn"]
    out.append(f"- **Tuned GCN dominance**. {len(gcn)} pairwise summaries. See matched-seed dominance frequencies.")
    protected = [r for r in rows if METHODS[r["method"]].graph in {"forest", "fixed_forest"}]
    violations = sum(bool(r["new_isolates"] or r["extra_components"]) for r in protected)
    out.append(f"- **Connectivity**. {violations} violations among {len(protected)} verified protected runs.")
    latency = sum(r["inference_median_ms"] is not None for r in rows)
    out.append(f"- **Measured latency**. {latency} seed results with synchronized timings. "
               "Any speed or memory advantage requires the same hardware and matching measurement conditions.")
    return "\n".join(out) + "\n"


def latex_table(directory, summaries):
    def escape(value):
        return str(value).replace("_", r"\_").replace("%", r"\%")

    rows = ["% Complete locked groups only. Operator MACs are theoretical.",
            r"\begin{tabular}{llrrrr}", r"\hline",
            r"Dataset & Method & Seeds & Accuracy (\%) & Edge retention (\%) & Op. MACs (M) \\",
            r"\hline"]
    for item in summaries:
        if item["stage"] != "locked" or item["status"] != "complete_group":
            continue
        rows.append(f"{escape(item['dataset'])} & {escape(item['method'])} & {item['seeds']} & "
                    f"${item['accuracy_pct_mean']:.2f} \\pm {item.get('accuracy_pct_sd', 0):.2f}$ & "
                    f"{item['edge_retention_pct_mean']:.2f} & {item['operator_v1_mean'] / 1e6:.2f} " + r"\\")
    rows.extend([r"\hline", r"\end{tabular}"])
    atomic_bytes(directory / "tables/locked_results.tex", ("\n".join(rows) + "\n").encode())


def package_evidence(root, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists() or archive.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a new archive path outside the analysis directory")
    files = [file for file in sorted(root.rglob("*")) if file.is_file()]
    checksums = "".join(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.relative_to(root).as_posix()}\n"
                        for file in files)
    prefix = Path("GROUP16_FINAL_EVIDENCE")
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix=".extension-evidence-") as temporary:
        candidate = Path(temporary) / archive.name
        with zipfile.ZipFile(candidate, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for file in files:
                bundle.write(file, prefix / file.relative_to(root))
            bundle.writestr((prefix / "CHECKSUMS.sha256").as_posix(), checksums)
        with zipfile.ZipFile(candidate) as bundle:
            if bundle.testzip():
                raise ValueError("Evidence archive failed integrity check")
        archive.hardlink_to(candidate)


def analyze(command, config, jobs, states, output, archive, analysis_config=None):
    from joint_gnn_search.experiments.extension_figures import create_figures

    profile = "standard"
    if analysis_config is not None:
        request = yaml.safe_load(analysis_config.read_text())
        if request != {"profile": "no_ugs"}:
            raise ValueError("The supported analysis profile is 'no_ugs'")
        profile = request["profile"]
    root = output / ("analysis_no_ugs" if profile == "no_ugs" else "analysis")
    manifest = read_json(output / "manifest.json") if (output / "manifest.json").is_file() else {}
    excluded = []
    if profile == "no_ugs":
        excluded = [{**s, "reason": "predeclared_no_ugs_analysis"} for s in states if s["method"] in UGS_METHODS]
        states = [s for s in states if s["method"] not in UGS_METHODS]
        jobs = [j for j in jobs if j.method not in UGS_METHODS]
    records = [read_json(output / "runs" / f"{row['job_id']}.json") for row in states if row["state"] == "complete"]
    for group in {grouping(record["job"]) for record in records}:
        identities = {(r["dataset_id"], r["split_id"]) for r in records if grouping(r["job"]) == group}
        if len(identities) > 1:
            raise ValueError(f"Incompatible dataset artifacts within {group}")
    rows = [compact(record) for record in records]
    add_warnings(rows)
    aggregates = aggregate(rows, jobs, states)
    tests, pairs = comparisons(rows, jobs)
    pareto_rows, pareto_aggregates, exclusions = pareto_inputs(rows, aggregates)
    points, relations = pareto(pareto_rows, pareto_aggregates)
    candidates, convergence = search_rows(records)
    table = {
        "experiment_manifest": matrix_rows(config, jobs), "completed_runs": [s for s in states if s["state"] == "complete"],
        "missing_runs": [s for s in states if s["state"] == "missing" or s["status"] != "feasible"],
        "failed_runs": [s for s in states if s["state"] in {"failed", "invalid", "blocked_test_boundary"}],
        "seed_level_results": rows, "aggregate_metrics": aggregates,
        "baseline_diagnostics": [r for r in rows if METHODS[r["method"]].strategy in {"fixed", "tune", "ugs"}],
        "learned_forest_results": [r for r in rows if METHODS[r["method"]].score == "teacher"],
        "evolutionary_results": [r for r in rows if r["search_seconds"] is not None],
        "random_search_controls": [r for r in rows if METHODS[r["method"]].strategy == "random_search"],
        "ablation_results": [r for r in rows if r["method"] in {
            "architecture_only", "graph_only", "joint_without_repair", "cosine_joint_operator",
            "learned_forest_joint_nsga2", "learned_fixed_graph_architecture", "learned_ranked_forest"}],
        "wilcoxon_results": tests, "corrected_win_tie_loss": [r for r in tests if r["status"] == "corrected"],
        "pareto_points": points, "pareto_dominance": relations, "validation_candidates": candidates,
        "pareto_exclusions": exclusions, "analysis_profile_exclusions": excluded,
        "hypervolume_results": convergence, "paired_differences": pairs,
        "feasibility_limits": [feasibility(name, ratio) for name in DATASETS if name != "Synthetic" for ratio in RETENTIONS],
    }
    subsets = {
        "edge_retention": ("original_edges", "inference_edges", "training_edges", "edge_retention_pct"),
        "mac_accounting": ("operator_v1", "protocol_v1", "dense_macs", "aggregation_mac_equivalents", "attention_macs",
                           "residual_additions", "training_graph_operator_v1", "parameter_count", "retained_ugs_weights"),
        "connectivity_results": ("isolated_nodes", "new_isolates", "components", "extra_components", "dirichlet_energy"),
        "timing_results": ("inference_median_ms", "training_seconds", "total_seconds"),
        "memory_results": ("process_lifetime_max_rss_bytes", "cuda_peak_allocated_bytes"),
        "search_costs": ("search_seconds", "tuning_seconds", "validation_evaluations", "tuning_cache_hit"),
        "teacher_costs": ("teacher_id", "teacher_seconds", "teacher_cache_hit", "scoring_seconds"),
    }
    for name, fields in subsets.items():
        table[name] = [{k: row[k] for k in (*GROUP, "method", "seed", *fields)}
                       for row in rows if any(row[field] is not None for field in fields)]
    for file, values in table.items():
        write_csv(root / f"{file}.csv", values)
    write_json(root / "protocol_summary.json", {"identity": manifest.get("identity"), "configuration": config,
               "analysis_profile": profile, "historical_outcomes_imported": 0,
               "ugs_pareto_exclusion": "Withhold a method group if a verified UGS seed predicts one class.",
               "statistics": "Two-sided paired Wilcoxon (Pratt), Holm by tier/dataset/retention/family/metric.",
               "minimum_pairs": 15, "alpha": 0.05, "test_splits_previously_examined": True,
               "hypervolume": "Validation loss-of-accuracy and cost divided by ceiling, minimization reference (1,1.05).",
               "unavailable_tables": [name for name, data in table.items() if not data]})
    write_json(root / "environment.json", manifest.get("environment", {}))
    write_json(root / "configs/resolved.json", config)
    write_json(root / "provenance/datasets.json",
               {record["dataset_id"]: record["dataset_provenance"] for record in records})
    write_json(root / "provenance/comparison_families.json", FAMILIES)
    claim = claim_report(rows, tests, points, relations)
    claim += f"\nAnalysis profile: {profile}. Pareto diagnostic exclusions: {len(exclusions)} method groups.\n"
    atomic_bytes(root / "claim_verification.md", claim.encode())
    atomic_bytes(root / "baseline_audit.md", (ROOT / "reports/extension_audit.md").read_bytes())
    latex_table(root, aggregates)
    if command in {"figures", "export-paper-artifacts"}:
        create_figures(root, rows, points, candidates, convergence, pairs)
    if command == "export-paper-artifacts":
        if not rows or all(r["dataset"] == "Synthetic" for r in rows):
            raise ValueError("Final paper evidence requires real verified records. Synthetic outputs stay local.")
        archive = archive or output / (
            "GROUP16_FINAL_EVIDENCE_NO_UGS.zip" if profile == "no_ugs" else "GROUP16_FINAL_EVIDENCE.zip"
        )
        if archive.exists():
            raise ValueError(f"Archive already exists: {archive}")
        message = "# Group 16 evidence\n\nSee protocol_summary.json and claim_verification.md for coverage and limitations.\n"
        atomic_bytes(root / "README.md", message.encode())
        package_evidence(root, archive)
        print(archive)
    print(f"{len(rows)} verified seed records, {sum(r['status'] == 'corrected' for r in tests)} corrected tests. {root}")
    return 0
