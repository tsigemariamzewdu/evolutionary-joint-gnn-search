"""Tables, scientific conclusions, and compact evidence for the Cora pilot."""

from __future__ import annotations

import csv
import hashlib
import statistics as st
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from joint_gnn_search.experiments.extension_analysis import dominates
from joint_gnn_search.experiments.extension_records import read_json, write_csv, write_json
from joint_gnn_search.experiments.extension_search import edge_scores, search
from joint_gnn_search.experiments.optimization_fit import ARCH, COSINE, GCN, JOINT, RANDOM, RANK, mask_stats, specification
from joint_gnn_search.experiments.optimization_latency import per_seed_timing
from joint_gnn_search.experiments.optimization_stages import base_choices
from joint_gnn_search.models.architecture import iter_architecture_specs

LABELS = {"accuracy_tuned": "Accuracy-tuned full GCN", "matched_cost": "Cost-matched full GCN",
          "distilled_full": "Distilled small full GCN", "original_cosine": "Original cosine search",
          "original_nsga": "Original learned NSGA-II", "ranked_arch": "Ranked graph + architecture",
          "ranked_arch_kd": "Ranked graph + architecture + KD", "random": "Equal-budget random search",
          "combined": "Combined NSGA-II + KD"}


def average(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return st.fmean(values) if values else None


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def provenance(pilot, row):
    stage, role, seed = row["stage"], row["role"], row["seed"]
    tuning = search_cost = score_construct = teacher = 0.0
    scope = "fixed configuration"
    if stage == "frontier" and role == "accuracy_tuned_full_gcn":
        tuning = read_json(pilot.root / "frontier_tuning.json")["seconds"] / 3
        scope = "new 20-fit tuning sweep apportioned across three seeds"
    old = None
    if stage == "replay":
        old = pilot.prior[role, seed]
    if stage == "combined" and role in {"original_cosine", "original_nsga"}:
        old = pilot.prior[{ "original_cosine": COSINE, "original_nsga": JOINT}[role], seed]
    if stage == "combined" and row.get("reference_role") == "accuracy_tuned_full_gcn":
        tuning = read_json(pilot.root / "frontier_tuning.json")["seconds"] / 3
        scope = "new 20-fit tuning sweep apportioned across three seeds"
    if old:
        search_cost = (old["search"] or {}).get("seconds", 0)
        tuning = (old["tuning"] or {}).get("seconds", 0) / 3
        score_construct = old["scoring_seconds"]
        if old["teacher"]:
            teacher = pilot.teacher(seed)["seconds"]
        scope = "original search/tuning/scoring and exact regenerated final fit"
    else:
        search_cost = row.get("search_seconds", 0)
        score_construct = sum(row.get(k, 0) for k in ("graph_score_seconds", "forest_seconds", "graph_decode_seconds"))
        teacher = row.get("teacher_seconds", 0)
        if stage == "distillation" and row.get("student_role") in {"joint", "ranked_arch"}:
            base = pilot.prior[JOINT if row["student_role"] == "joint" else ARCH, seed]
            search_cost = base["search"]["seconds"]
            if row["student_role"] == "joint":
                score_construct = base["scoring_seconds"]
            teacher = pilot.teacher(seed)["seconds"]
        if stage == "distillation" and row.get("student_role") == "ranked_small":
            teacher = pilot.teacher(seed)["seconds"]
        if stage == "retention" and row.get("layout") in {"nsga_arch", "ranked_arch"}:
            method = JOINT if row["layout"] == "nsga_arch" else ARCH
            search_cost = pilot.prior[method, seed]["search"]["seconds"]
            scope = "original architecture selection plus new ranked graph and final student fit"
    return {"teacher_seconds": teacher, "scoring_and_graph_construction_seconds": score_construct,
            "measured_graph_scoring_seconds": row.get("graph_score_seconds"),
            "measured_forest_construction_seconds": row.get("forest_seconds"),
            "measured_graph_decode_seconds": row.get("graph_decode_seconds"),
            "search_seconds": search_cost, "shared_baseline_tuning_seconds_per_seed": tuning,
            "student_fit_seconds": row["fit_seconds"], "preparation_scope": scope,
            "preparation_seconds": teacher + score_construct + search_cost + tuning + row["fit_seconds"],
            "preparation_reusable": "Fixed graph and fixed trained student; changed graph/features can require rescoring and rebuilding."}


def seed_table(pilot, observations, timings):
    measured = {(r["id"], r["scenario"]): r for r in timings}
    validation_nodes = len(pilot.graph.validation[0])
    rows = []
    for observation in observations:
        s = measured[observation["id"], "prepared"]
        end = measured[observation["id"], "end_to_end"]
        correct = round(observation["validation_accuracy"] * validation_nodes)
        row = {**observation, **provenance(pilot, observation), "validation_pct": 100 * correct / validation_nodes,
               "validation_correct": correct, "validation_nodes": validation_nodes,
               "width": observation["architecture"]["hidden_channels"],
               "depth": len(observation["architecture"]["operators"]),
               "retention": observation["unique_edges"] / len(pilot.graph.edges),
               "median_ms": s["median_ms"], "mean_ms": s["mean_ms"], "latency_sd_ms": s["sd_ms"],
               "p95_ms": s["p95_ms"], "graphs_per_second": s["graphs_per_second"],
               "inference_device": str(pilot.device), "inference_precision": str(pilot.features.dtype),
               "latency_samples_per_seed": s["samples"], "end_to_end_median_ms": end["median_ms"],
               "end_to_end_p95_ms": end["p95_ms"], "end_to_end_samples_per_seed": end["samples"],
               "peak_memory_bytes": None, "memory_note": s["memory_note"]}
        rows.append(row)
    _, _, _, best, cost_matched = base_choices(pilot)
    reference = {r["seed"]: r for r in rows if r["stage"] == "frontier" and r["role"] == best}
    matched = {r["seed"]: r for r in rows if r["stage"] == "frontier" and r["role"] == cost_matched}
    for row in rows:
        ref = reference[row["seed"]]
        delta = row["preparation_seconds"] - ref["preparation_seconds"]
        saved = (ref["median_ms"] - row["median_ms"]) / 1000
        match = matched[row["seed"]]
        matched_saved = (match["median_ms"] - row["median_ms"]) / 1000
        matched_delta = row["preparation_seconds"] - match["preparation_seconds"]
        row.update({"reference_role": best, "delta_accuracy_pp": row["validation_pct"] - ref["validation_pct"],
                    "mac_reduction_pct": 100 * (1 - row["operator_v1"] / ref["operator_v1"]),
                    "latency_reduction_pct": 100 * (1 - row["median_ms"] / ref["median_ms"]),
                    "speedup": ref["median_ms"] / row["median_ms"], "preparation_delta_seconds": delta,
                    "inference_seconds_saved_per_pass": saved,
                    "break_even_passes": max(0, delta) / saved if saved > 0 else None,
                    "cost_matched_reference_role": cost_matched,
                    "cost_matched_speedup": match["median_ms"] / row["median_ms"],
                    "cost_matched_latency_reduction_pct": 100 * (1 - row["median_ms"] / match["median_ms"]),
                    "cost_matched_break_even_passes": max(0, matched_delta) / matched_saved if matched_saved > 0 else None})
    return rows


def aggregate(rows):
    output = []
    for (stage, role), values in groups(rows, ("stage", "role")).items():
        first = values[0]
        data = {"stage": stage, "role": role, "label": LABELS.get(role, role.replace("_", " ")),
                "seeds": len(values), "validation_pct": round(average(values, "validation_pct"), 10),
                "validation_sd_pp": st.stdev(v["validation_pct"] for v in values) if len(values) > 1 else None,
                "architectures": [v["architecture"] for v in sorted(values, key=lambda x: x["seed"])],
                "depths": sorted({v["depth"] for v in values}), "widths": sorted({v["width"] for v in values}),
                "reference_role": first["reference_role"], "temperature": first["temperature"], "kd_weight": first["kd_weight"],
                "student_role": first.get("student_role"), "layout": first.get("layout"),
                "target_retention": first.get("target_retention"), "peak_memory_bytes": None,
                "memory_note": first["memory_note"], "components": sorted({v["components"] for v in values}),
                "new_isolates_max": max(v["new_isolates"] for v in values), **per_seed_timing(values)}
        for field in ("operator_v1", "protocol_v1", "dense_macs", "aggregation_mac_equivalents", "attention_macs",
                      "parameters", "retention", "unique_edges", "best_epoch", "fit_seconds", "end_to_end_median_ms",
                      "teacher_seconds", "scoring_and_graph_construction_seconds", "search_seconds",
                      "shared_baseline_tuning_seconds_per_seed", "preparation_seconds"):
            data[field] = average(values, field)
        data["break_even_passes"] = st.median(v["break_even_passes"] for v in values if v["break_even_passes"] is not None
                                             ) if any(v["break_even_passes"] is not None for v in values) else None
        data["break_even_eligible_seeds"] = sum(v["break_even_passes"] is not None for v in values)
        output.append(data)
    frontier = [r for r in output if r["stage"] == "frontier"]
    full = frontier + [r for r in output if r["retention"] == 1 and r["stage"] == "distillation" and r["kd_weight"] > 0]
    comparison = output
    reference = next(r for r in frontier if r["role"] == rows[0]["reference_role"])
    for row in output:
        key = lambda r, x: (r["validation_pct"], r[x])
        row["pareto_macs"] = not any(dominates(key(r, "operator_v1"), key(row, "operator_v1")) for r in comparison)
        row["pareto_latency"] = not any(dominates(key(r, "median_seed_ms"), key(row, "median_seed_ms")) for r in comparison)
        row["dominated_by_full_gcn_macs"] = any(dominates(key(r, "operator_v1"), key(row, "operator_v1")) for r in full)
        row["dominated_by_full_gcn_latency"] = any(dominates(key(r, "median_seed_ms"), key(row, "median_seed_ms")) for r in full)
        row["delta_accuracy_pp"] = row["validation_pct"] - reference["validation_pct"]
        row["mac_reduction_pct"] = 100 * (1 - row["operator_v1"] / reference["operator_v1"])
        row["latency_reduction_pct"] = 100 * (1 - row["median_seed_ms"] / reference["median_seed_ms"])
        row["speedup"] = reference["median_seed_ms"] / row["median_seed_ms"]
    for row in frontier:
        row["gcn_frontier_macs"] = not any(dominates((other["validation_pct"], other["operator_v1"]),
                                                     (row["validation_pct"], row["operator_v1"])) for other in frontier)
    return output, reference


def kd_comparison(rows):
    values = [r for r in rows if r["stage"] == "distillation"]
    controls = {(r["student_role"], r["seed"]): r for r in values if r["kd_weight"] == 0}
    kd = []
    for row in values:
        control = controls[row["student_role"], row["seed"]]
        if any(control[k] != row[k] for k in ("architecture", "parameters", "operator_v1", "undirected_graph", "optimizer", "schedule")):
            raise ValueError("Distillation changed a downstream model, graph, optimizer or schedule")
        kd.append({**row, "undistilled_accuracy_pct": control["validation_pct"],
                   "distilled_accuracy_pct": row["validation_pct"],
                   "accuracy_gain_pp": row["validation_pct"] - control["validation_pct"],
                   "extra_fit_seconds": row["fit_seconds"] - control["fit_seconds"],
                   "undistilled_median_ms": control["median_ms"]})
    return kd


def audit_old_masks(pilot):
    path = pilot.root / "mask_diversity.csv"
    with path.open() as handle:
        old = list(csv.DictReader(handle))
    archived = {(r["method"], int(r["seed"])): r for r in old if r["stage"] == "replay"}
    full = []
    grammar = list(iter_architecture_specs())
    for (method, seed), row in pilot.prior.items():
        previous = row["search"]
        if previous is None:
            continue
        original = previous["archive"]
        if method == COSINE:
            from joint_gnn_search.experiments.extension_search import MaskSpace

            scores = edge_scores("cosine", pilot.graph.edges, pilot.graph.features, seed)
            space = MaskSpace.build(pilot.graph.edges, pilot.graph.nodes, scores, 0.7, True)
        else:
            space, _, _ = pilot.space(seed, 0.7)
        resumed, _, _ = search(space, grammar, lambda _edges, _arch, i: original[i],
                               lambda arch: pilot.graph.cost(arch, space.target)["operator_v1"],
                               previous["ceiling"], seed, len(original), pilot.pilot,
                               random_search=method == RANDOM, fixed_graph=method == ARCH, track_repair=True)
        if [r["encoding_signature"] for r in resumed["archive"]] != [r["encoding_signature"] for r in original] or (
            resumed["selected"] != previous["selected"]
        ):
            raise ValueError(f"Replayed proposal trace does not match {method}, {seed}")
        record = archived[method, seed]
        full.append({**record, "seed": seed, "retention": 0.7,
                     "optional_jaccard": float(record["optional_jaccard"]),
                     "optional_hamming": float(record["optional_hamming"]),
                     "changed_optional_edges": int(record["changed_optional_edges"]),
                     "repair_reversed_bits": resumed["parent_bits_reversed"],
                     "proposal_bits_corrected_by_repair": resumed["repair_bits"],
                     "repair_bit_note": "Exact proposal replay from stored candidate validation fitness, verified every signature"})
    return full


def candidate_tables(pilot, masks):
    from joint_gnn_search.experiments.optimization_fit import archived_mask

    candidates = []
    surveys = [(method, seed, 0.7, previous["search"], "replay")
               for (method, seed), previous in pilot.prior.items() if previous["search"]]
    for path in sorted((pilot.root / "search").glob("*.json")):
        method, fraction, seed = path.stem.rsplit("_", 2)
        fraction = int(fraction[1:]) / 100
        archive = read_json(path)["archive"]
        surveys.append((method, int(seed), fraction, archive, "new_search"))
        optional = len(pilot.graph.edges) - len(archive["forests"])
        first = archived_mask(archive["archive"][0], optional)
        final = archived_mask(next(r for r in archive["archive"] if r["encoding_signature"] == archive["selected"]), optional)
        masks.append({"stage": "new_search", "method": method, "seed": int(seed), "retention": fraction,
                      **mask_stats(first, final), "unique_evaluations": len(archive["archive"]),
                      "unique_candidate_masks": len({r["optional_mask_hex"] for r in archive["archive"]}),
                      "unique_architectures": len({str(r["architecture"]) for r in archive["archive"]}),
                      "proposals_changed_by_repair": sum(r["changed_masks"] for r in archive["diversity"]),
                      "proposal_bits_corrected_by_repair": archive["repair_bits"],
                      "repair_reversed_bits": archive["parent_bits_reversed"], "proposal_window_diversity": archive["diversity"]})
    for method, seed, retention, search_archive, stage in surveys:
        signatures = {r["encoding_signature"] for r in search_archive["archive"]}
        if len(signatures) != len(search_archive["archive"]) or len(signatures) != pilot.config["candidate_budget"]:
            raise ValueError(f"Candidate budget differs for {method}, {seed}, {retention}")
        for r in search_archive["archive"]:
            if r["cost_breakdown"]["operator_v1"] > search_archive["ceiling"]:
                raise ValueError(f"Invalid operator MAC ceiling for {method}, {seed}, {retention}")
            candidates.append({"stage": stage, "method": method, "seed": seed, "retention": retention,
                               **r, "on_front": r["encoding_signature"] in search_archive["front"],
                               "selected": r["encoding_signature"] == search_archive["selected"]})
    return candidates


def historical_reconciliation(pilot, masks):
    from joint_gnn_search.models.architecture import architecture_macs

    full = len(pilot.graph.edges)
    one = pilot.graph.cost(specification({"operators": ["gcn", "gcn"], "hidden_channels": 16,
                                          "dropout": 0.5, "residual": False}), full)
    selected = pilot.prior[GCN, pilot.config["seeds"][0]]
    spec = specification(selected["selection"]["architecture"])
    older = architecture_macs(spec, full * 2, pilot.graph.nodes, pilot.graph.features.size(1), pilot.graph.classes)
    fixed = pilot.prior[RANK, pilot.config["seeds"][0]]["cost"]
    mutation_rows = "\n".join(
        f"| {r['seed']} | {r['optional_jaccard']:.3f} | {r['optional_hamming']:.3f} | {r['changed_optional_edges']} | "
        f"{r['repair_reversed_bits']} | {r['unique_architectures']} / {r['unique_evaluations']} |"
        for r in masks if r["stage"] == "replay" and r["method"] == JOINT
    )
    return f"""# Historical Cora MAC reconciliation

The 18 previous validation records passed their content-hash and split checks. Selected topology hashes and all 18 validation accuracies reproduced from exact original fit settings. The old artifact contained no trained weights. The three teacher probabilities reproduced from fresh exact fits and were checked before raw logits were cached.

| Configuration | Directed edges before loops | Dense MACs | Aggregation MAC equivalents | Total operator MACs |
|---|---:|---:|---:|---:|
| Full two-layer width-16 GCN reconstruction | {2*full:,} | {one['dense_macs']:,} | {one['aggregation_mac_equivalents']:,} | {one['operator_v1']:,} |
| First-pilot full two-layer width-32 tuned GCN | {2*full:,} | {selected['cost']['dense_macs']:,} | {selected['cost']['aggregation_mac_equivalents']:,} | {selected['cost']['operator_v1']:,} |
| First-pilot ranked width-64 GCN, 70% | 7,390 | {fixed['dense_macs']:,} | {fixed['aggregation_mac_equivalents']:,} | {fixed['operator_v1']:,} |

The width-32 result is identical under the older GCN estimator ({older['reported_total_macs']:,}) and the pilot estimator. GCN has no attention term. The approximately 63M historical figure from supplement page 32 is consistent with width 16. Historical tuning used the guide-MAC feasibility space, 300 trials, seed 5001 and a different selection schedule. Its Cora checkpoint, full tuning JSON and verbatim architecture/optimizer selection were unavailable. Width, especially the input projection from 1,433 features, explains the difference in scale. The source data and full-graph split are the same Cora contracts in both scripts. The 62.70M width-16 row here is a controlled reconstruction, not an assertion of the exact historical selected architecture. Row-normalized features were reused. Edge pruning cuts only the relatively small aggregation term when width stays fixed. The 70%-edge width-64 model retains the large dense transforms.

Layer message counts include one self-loop per node in GCN/GAT and count attention heads separately in selected-architecture rows. The guide proxy is stored separately for every checkpoint.

## Did the old NSGA-II edit the graph?

The initial score-ranked optional mask differs from all three selected optional masks. To recover repair behavior that the first ledger did not track, we replayed all 12 search proposal sequences from saved fitness values and verified every candidate signature and the final selection. Mask changes count bit flips including both deletions and additions. The repair reversal count covers proposal bits changed away from the first parent and then changed back by repair. The existing steady-state diversity windows are recorded separately, rather than treating them as generational replacement.

| Seed | Initial/final optional Jaccard | Normalized Hamming | Optional edges changed | Parent-change bits reversed by repair | Distinct architectures / candidate fits |
|---|---:|---:|---:|---:|---:|
{mutation_rows}
"""


def runtime_projections(pilot, observations):
    previous = [r for r in observations if r["stage"] == "replay"]
    finals = average(previous, "fit_seconds")
    candidate = [c for previous_row in pilot.prior.values() if previous_row["search"] for c in previous_row["search"]["archive"]]
    for search_path in sorted((pilot.root / "search").glob("*.json")):
        candidate.extend(read_json(search_path)["archive"]["archive"])
    c_seconds = average(candidate, "training_seconds")
    teacher = st.fmean(pilot.teacher(s)["seconds"] for s in pilot.config["seeds"])
    results = []
    for seeds in (15, 30):
        for scope, search_fits, finals_per_seed, tuning_fits, unexplored in (
            ("focused four searches, nine final arms", 80, 9, 40, "No UGS; matching Mac re-timing required"),
            ("original full Cora plan", 280, 16, 200, "Plus 7 unmeasured UGS rounds per seed; omitted from known-scope estimate"),
        ):
            total = (seeds * search_fits + tuning_fits) * c_seconds + seeds * (finals_per_seed * finals + teacher)
            results.append({"scope": scope, "seeds": seeds, "candidate_seconds": c_seconds, "final_seconds": finals,
                            "teacher_seconds": teacher, "training_proxy_serial_hours": total / 3600,
                            "final_epoch_cap_double_hours": (total + seeds * (finals_per_seed * finals + teacher)) / 3600,
                            "limitations": unexplored + "; local CPU, observed epoch pace, no latency benchmarking or startup overhead"})
    return results


def figures(root, aggregate_rows, kd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    out = root / "figures"
    out.mkdir(exist_ok=True)
    colors = {"GCN width and tuning controls": "#0072B2", "Sparse development configurations": "#009E73",
              "Combined comparison": "#D55E00", "Distilled full GCN": "#CC79A7"}
    def save(fig, name, rows):
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
        write_csv(out / f"{name}.csv", rows)
        plt.close(fig)

    frontier = [r for r in aggregate_rows if r["stage"] == "frontier"]
    sparse = [r for r in aggregate_rows if r["retention"] < 1 and r["stage"] in
              {"replay", "retention", "distillation", "matched_search"}]
    combined = [r for r in aggregate_rows if r["stage"] == "combined" and r["retention"] < 1]
    full_kd = [r for r in aggregate_rows if r["stage"] == "distillation" and r["retention"] == 1 and r["kd_weight"] > 0]
    plot = [("GCN width and tuning controls", frontier), ("Distilled full GCN", full_kd),
            ("Sparse development configurations", sparse), ("Combined comparison", combined)]
    for field, scale, xlabel, name in (
        ("operator_v1", 1e-6, "Estimated inference MACs (millions)", "accuracy_vs_macs"),
        ("median_seed_ms", 1, "Measured prepared-graph inference (ms)", "accuracy_vs_latency"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
        for label, rows in plot:
            ax.scatter([r[field] * scale for r in rows], [r["validation_pct"] for r in rows],
                       s=29, alpha=0.65, color=colors[label], label=label)
        simple = frontier + full_kd
        front = sorted((r for r in simple if not any(
            dominates((s["validation_pct"], s[field]), (r["validation_pct"], r[field])) for s in simple
        )), key=lambda r: r[field])
        ax.plot([r[field]*scale for r in front], [r["validation_pct"] for r in front],
                color="#0072B2", linewidth=1.1, label="Full-graph GCN frontier")
        ax.set(xlabel=xlabel, ylabel="Validation accuracy (%)", title="Cora development models")
        ax.legend(fontsize=8, frameon=False)
        save(fig, name, [{**r, "figure_group": label} for label, rows in plot for r in rows])

    sweep = [r for r in aggregate_rows if r["stage"] == "retention"]
    palette = ("#0072B2", "#009E73", "#D55E00")
    for field, scale, ylabel, name in (
        ("validation_pct", 1, "Validation accuracy (%)", "retention_vs_accuracy"),
        ("operator_v1", 1e-6, "Estimated inference MACs (millions)", "retention_vs_macs"),
    ):
        fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
        for color, ((label,), rows) in zip(palette, groups(sweep, ("layout",)).items()):
            values = sorted(rows, key=lambda r: r["target_retention"])
            errors = [r["validation_sd_pp"] for r in values] if field == "validation_pct" else None
            ax.errorbar([100*r["target_retention"] for r in values], [r[field]*scale for r in values], yerr=errors,
                        color=color, marker="o", capsize=3, label=label.replace("_", " "))
        ax.set(xlabel="Target edge retention (%)", ylabel=ylabel, title="Fixed architectures and nested learned graphs")
        ax.legend(frameon=False)
        save(fig, name, sweep)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    kd_rows = [r for r in kd if r["kd_weight"] > 0]
    for color, ((label,), rows) in zip((*palette, "#CC79A7"), groups(kd_rows, ("student_role",)).items()):
        ax.scatter([r["undistilled_accuracy_pct"] for r in rows], [r["distilled_accuracy_pct"] for r in rows],
                   color=color, alpha=0.65, s=22, label=label.replace("_", " "))
    low = min(min(r["undistilled_accuracy_pct"], r["distilled_accuracy_pct"]) for r in kd_rows) - 0.2
    high = max(max(r["undistilled_accuracy_pct"], r["distilled_accuracy_pct"]) for r in kd_rows) + 0.2
    ax.plot([low, high], [low, high], color="#777777", linestyle="--")
    ax.set(xlabel="Matched CE validation accuracy (%)", ylabel="Distilled validation accuracy (%)",
           title="Matched-seed distillation results")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "distilled_vs_undistilled", kd_rows)

    final = [r for r in aggregate_rows if r["stage"] == "combined"]
    fig, ax = plt.subplots(figsize=(7.7, 4.8), layout="constrained")
    ax.barh([r["label"] for r in final], [r["delta_accuracy_pp"] for r in final], color="#0072B2")
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set(xlabel="Validation difference from accuracy-tuned GCN (percentage points)", title="Combined development comparison")
    save(fig, "accuracy_difference_from_tuned_gcn", final)

    prep = [r for r in final if r["break_even_passes"] is not None and r["role"] != "accuracy_tuned"]
    if prep:
        fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
        for row in prep:
            ax.scatter(row["preparation_seconds"], row["latency_reduction_pct"], s=43,
                       label=row["label"], alpha=0.85)
        ax.set(xlabel="Mean per-seed preparation cost (s)", ylabel="Prepared inference latency reduction (%)",
               title="Preparation cost and inference savings")
        ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
        save(fig, "preparation_cost_vs_inference_savings", prep)


def conclusions(agg, ref, kd, selection, runtime):
    best = lambda rows: max(rows, key=lambda r: (r["validation_pct"], -r["operator_v1"]))
    sparse = [r for r in agg if r["retention"] < 1 and r["seeds"] == 3]
    full = [r for r in agg if r["stage"] == "frontier" or (r["stage"] == "distillation" and r["retention"] == 1)]
    strongest = best(full)
    by_mac = [r for r in sparse if r["operator_v1"] < ref["operator_v1"]]
    higher_efficient = [r for r in sparse if r["validation_pct"] > strongest["validation_pct"] and (
        r["operator_v1"] < strongest["operator_v1"] or r["median_seed_ms"] < strongest["median_seed_ms"])]
    green_b = [r for r in sparse if r["validation_pct"] >= strongest["validation_pct"] - 0.5
               and r["median_seed_ms"] <= 0.8 * strongest["median_seed_ms"] and not r["dominated_by_full_gcn_latency"]]
    yellow_a = [r for r in sparse if r["validation_pct"] >= strongest["validation_pct"] - 1
                and r["operator_v1"] <= 0.75 * strongest["operator_v1"] and not r["dominated_by_full_gcn_macs"]]
    if higher_efficient:
        verdict, choice = "GREEN A", best(higher_efficient)
    elif green_b:
        verdict, choice = "GREEN B", min(green_b, key=lambda r: r["median_seed_ms"])
    elif yellow_a:
        verdict, choice = "YELLOW A", best(yellow_a)
    elif all(r["dominated_by_full_gcn_macs"] and r["dominated_by_full_gcn_latency"] for r in sparse):
        verdict, choice = "RED", best(sparse)
    else:
        verdict, choice = "YELLOW B", best(by_mac or sparse)
    final = {r["role"]: r for r in agg if r["stage"] == "combined"}
    original = final["original_nsga"]
    combined = final["combined"]
    fixed_kd = final["ranked_arch_kd"]
    same_graph_ce = next((r for r in agg if r["stage"] == "combined_ce"), None)
    reference_match = final["matched_cost"]
    describe = lambda r: (f"{r['label']} [{r['stage']}] at {r['validation_pct']:.2f}% validation, "
                          f"{r['operator_v1']/1e6:.2f}M MACs and {r['median_seed_ms']:.3f} ms")
    def near(pp):
        feasible = [r for r in sparse if r["validation_pct"] >= ref["validation_pct"] - pp]
        if not feasible:
            return "No recorded sparse method met the accuracy band."
        r = min(feasible, key=lambda r: r["median_seed_ms"])
        return f"{describe(r)}, {r['latency_reduction_pct']:+.1f}% prepared-latency reduction."

    kd_groups = groups([r for r in kd if r["kd_weight"] > 0], ("student_role", "temperature", "kd_weight"))
    gains = {}
    for (role, temp, weight), rows in kd_groups.items():
        gains.setdefault(role, []).append((average(rows, "accuracy_gain_pp"), temp, weight))
    effect = {key: max(values) for key, values in gains.items()}
    retention = groups([r for r in agg if r["stage"] == "retention"], ("layout",))
    sweep_lines = []
    for (layout,), rows in retention.items():
        at70 = next(r for r in rows if r["target_retention"] == 0.7)
        winner = best(rows)
        sweep_lines.append(f"- {layout}: {at70['validation_pct']:.2f}% at 70%; best {winner['validation_pct']:.2f}% at "
                           f"{winner['target_retention']:.0%} ({winner['validation_pct']-at70['validation_pct']:+.2f} pp).")
    wins_cost = [r for r in sparse if r["validation_pct"] > ref["validation_pct"] and r["operator_v1"] < ref["operator_v1"]]
    wins_time = [r for r in sparse if r["validation_pct"] > ref["validation_pct"] and r["median_seed_ms"] < ref["median_seed_ms"]]
    f = [r for r in agg if r["stage"] == "matched_search"]
    evo_grid = []
    for ratio in sorted({r["target_retention"] for r in f}):
        items = {r["role"].rsplit("_r", 1)[0]: r for r in f if r["target_retention"] == ratio}
        if JOINT in items and RANDOM in items and ARCH in items:
            evo_grid.append(f"{ratio:.0%}: NSGA-II {items[JOINT]['validation_pct']:.2f}%, "
                            f"random {items[RANDOM]['validation_pct']:.2f}%, ranked architecture {items[ARCH]['validation_pct']:.2f}%")
    saving = combined["break_even_passes"]
    lines = [
        f"# {verdict} — Cora optimization development pilot", "",
        f"**Development trade-off:** {describe(choice)}. The accuracy-selected CE reference was {describe(ref)}. "
        f"The strongest full-graph control across CE and KD was {describe(strongest)}.", "",
        "All outcomes are validation measurements on three development seeds. Each timing sample comes from a frozen trained checkpoint. "
        "The hundreds of forwards per checkpoint measure timing repeatability; the three trained models remain the independent seed units. "
        "The combined result is development-selected and optimistic. No test targets entered fitting, edge selection, validation, or reporting. "
        "The initial loader used PyG's dataset-wide class-count metadata. The loader now derives the same seven classes from training labels alone. "
        "No locked test evaluation or significance testing was run.", "",
        "## The 18 scientific questions", "",
        f"1. **Higher mean validation accuracy.** Best sparse: {describe(best(sparse))}. "
        f"Strongest full-graph control: {strongest['validation_pct']:.2f}%. Sparse minus full: {best(sparse)['validation_pct']-strongest['validation_pct']:+.2f} pp.",
        f"2. **Accuracy and MACs together.** {len(wins_cost)} sparse configuration groups beat the accuracy-tuned CE GCN on both axes. "
        f"{'Best of those: '+describe(best(wins_cost))+'.' if wins_cost else 'No such double win at this reference.'} "
        f"The budget-matched GCN was {describe(reference_match)}.",
        f"3. **Accuracy and prepared latency together.** {len(wins_time)} sparse configuration groups beat the accuracy-tuned CE GCN on both axes. "
        f"{'Best of those: '+describe(best(wins_time))+'.' if wins_time else 'No such double win at this reference.'}",
        f"4. **Best accuracy under the tuned MAC budget.** {describe(best(by_mac)) if by_mac else 'No eligible sparse configuration'}.",
        f"5. **Best latency reduction within 0.5 pp.** {near(0.5)}",
        f"6. **Best latency reduction within 1.0 pp.** {near(1.0)}",
        f"7. **Original 33.2% saving.** The original joint model uses {original['operator_v1']/1e6:.2f}M. It saves "
        f"{original['mac_reduction_pct']:.1f}% against the new tuned model and costs "
        f"{100*(original['operator_v1']/reference_match['operator_v1']-1):.1f}% more than the cost-matched GCN. "
        "The headline against the first 125.30M comparator does not establish a saving against the complete GCN frontier.",
        "8. **Edge retention.** Compare the maximum with 70% while holding student architecture and training fixed.",
        *sweep_lines,
        f"9. **Sparse KD.** The largest mean gain in the joint role was {effect['joint'][0]:+.2f} pp at "
        f"T={effect['joint'][1]}, weight={effect['joint'][2]}; corresponding ranked-small and ranked-with-architecture gains "
        f"were {effect['ranked_small'][0]:+.2f} and {effect['ranked_arch'][0]:+.2f} pp. Graph, parameters and MACs match within each pair.",
        f"10. **Full-graph KD.** Its best mean gain was {effect['small_full'][0]:+.2f} pp at "
        f"T={effect['small_full'][1]}, weight={effect['small_full'][2]}. This is a training effect that simple models can also use.",
        f"11. **Combined versus fixed ranked graph with KD.** Combined {combined['validation_pct']:.2f}% at "
        f"{combined['operator_v1']/1e6:.2f}M and {combined['median_seed_ms']:.3f} ms; matched fixed ranked "
        f"{fixed_kd['validation_pct']:.2f}% at {fixed_kd['operator_v1']/1e6:.2f}M and {fixed_kd['median_seed_ms']:.3f} ms. "
        + (f"On the exact combined graph and architecture, the CE fit reached {same_graph_ce['validation_pct']:.2f}% "
           f"(KD difference {combined['validation_pct']-same_graph_ce['validation_pct']:+.2f} pp)."
           if same_graph_ce else "No same-graph CE diagnostic available."),
        f"12. **Evolution versus random.** Original equal-budget means: {original['validation_pct']:.2f}% versus "
        f"{next(r for r in agg if r['stage']=='replay' and r['role']==RANDOM)['validation_pct']:.2f}%. "
        + ("Matched retention comparisons: " + "; ".join(evo_grid) + "." if evo_grid else
           "The optional additional fixed-retention search grid has no verified completed group in this report."),
        f"13. **Strongest development trade-off under the decision screen.** {describe(choice)}. Actual mean edge retention "
        f"{choice['retention']:.2%}, widths {choice['widths']}, depths {choice['depths']}, T={choice['temperature']}, KD weight={choice['kd_weight']}.",
        "14. **Nondominance.** See pareto_points.csv for complete MAC and latency frontiers. Sparse rows dominated by at least one full GCN "
        f"number {sum(r['dominated_by_full_gcn_macs'] for r in sparse)}/{len(sparse)} on MACs and "
        f"{sum(r['dominated_by_full_gcn_latency'] for r in sparse)}/{len(sparse)} on prepared latency.",
        "    - Representative nondominated sparse MAC points: " + "; ".join(
            describe(r) for r in sorted((s for s in sparse if s["pareto_macs"]), key=lambda r: -r["validation_pct"])[:5]
        ) + ".",
        "    - Representative nondominated sparse latency points: " + "; ".join(
            describe(r) for r in sorted((s for s in sparse if s["pareto_latency"]), key=lambda r: -r["validation_pct"])[:5]
        ) + ".",
        f"15. **MACs versus latency.** The original learned method reduced MACs by {original['mac_reduction_pct']:.1f}% and "
        f"prepared latency by {original['latency_reduction_pct']:.1f}% against the current accuracy-tuned CE GCN. "
        f"For the leading sparse point the end-to-end median was {choice['end_to_end_median_ms']:.3f} ms versus "
        f"{ref['end_to_end_median_ms']:.3f} ms for the accuracy-tuned CE GCN. "
        "Latency depends on the CPU, thread count and implementation.",
        f"16. **Preparation and amortization.** Combined mean preparation was {combined['preparation_seconds']:.2f}s versus "
        f"{final['accuracy_tuned']['preparation_seconds']:.2f}s for tuned full GCN. "
        + (f"Median break-even {saving:,.0f} forwards among {combined['break_even_eligible_seeds']}/3 seeds with positive savings."
           if saving is not None else "No measured positive median inference saving supported a break-even estimate."),
        f"17. **Independent confirmation.** Freeze the reference frontier, the promising development candidate ({choice['label']}), "
        "the matched-cost full GCN and compatible distilled full and fixed-ranked controls. Include equal-budget random search "
        "if claiming an evolutionary contribution. Set the exact architecture-selection and training policy before scoring any new locked seeds.",
        "18. **15/30-seed runtime.** See runtime_projection.csv for local serial training projections from observed fit time. "
        "The full Cora projection excludes unmeasured UGS rounds. Device-specific benchmark and startup time remain additional.", "",
        f"Combined settings chosen on the same development seeds: {selection['retention']:.0%}, T={selection['temperature']}, "
        f"KD weight={selection['kd_weight']}. The common retention and KD were selected from separate controlled grids. "
        "No parameter was selected from test data.", "",
        "## Operational limits", "",
        "Prepared inference includes the normal model forward and its internal normalizations; no new adjacency cache was added. "
        "End-to-end timing adds canonical graph expansion and tensor transfer where applicable. Whole graph reconstruction from changed "
        "features would require rescoring and ranking, which is a separate preparation cost. Teacher weights and distillation are absent from downstream inference. "
        "Per-model CPU memory is unavailable because the interleaved process retains multiple checkpoints.", "",
        "Timing savings and estimated MAC reductions are separate. Seed uncertainty and repeated validation selection preclude claims of statistical "
        "significance, formal noninferiority, or generalization beyond Cora development. Historical broken UGS is outside this benchmark.",
    ]
    return verdict, "\n".join(lines) + "\n", choice


def tables_markdown(output, agg, kd):
    label = lambda row: row["label"]
    configs = (
        ("Full-graph GCN frontier", [r for r in agg if r["stage"] == "frontier"],
         ("Architecture", "Width/depth", "Validation mean ± SD", "Parameters", "MACs (M)", "Median ms", "MAC frontier"),
         lambda r: (label(r), f"{r['widths']}/{r['depths']}", f"{r['validation_pct']:.2f} ± {r['validation_sd_pp']:.2f}",
                    f"{r['parameters']:.0f}", f"{r['operator_v1']/1e6:.2f}", f"{r['median_seed_ms']:.3f}", r["gcn_frontier_macs"])),
        ("Inference efficiency", [r for r in agg if r["stage"] in {"frontier", "replay", "combined"}],
         ("Method", "Validation %", "MACs (M)", "Median ms", "Mean seed P95 ms", "Peak memory", "Speedup", "Prep s", "Break-even passes"),
         lambda r: (label(r), f"{r['validation_pct']:.2f}", f"{r['operator_v1']/1e6:.2f}", f"{r['median_seed_ms']:.3f}",
                    f"{r['mean_seed_p95_ms']:.3f}", "—", f"{r['speedup']:.2f}×", f"{r['preparation_seconds']:.2f}",
                    f"{r['break_even_passes']:.0f}" if r["break_even_passes"] is not None else "—")),
        ("Retention sensitivity", [r for r in agg if r["stage"] == "retention"],
         ("Layout", "Width/depth", "Target retention", "Validation %", "MACs (M)", "Median ms", "New isolates", "Components"),
         lambda r: (r["layout"], f"{r['widths']}/{r['depths']}", f"{r['target_retention']:.0%}",
                    f"{r['validation_pct']:.2f}", f"{r['operator_v1']/1e6:.2f}", f"{r['median_seed_ms']:.3f}",
                    r["new_isolates_max"], r["components"])),
        ("Final combined comparison", [r for r in agg if r["stage"] == "combined"],
         ("Method", "Validation mean ± SD", "MACs (M)", "Median ms", "Retention", "Parameters", "MAC Pareto", "Δ accuracy pp", "MAC reduction", "Latency reduction"),
         lambda r: (label(r), f"{r['validation_pct']:.2f} ± {r['validation_sd_pp']:.2f}", f"{r['operator_v1']/1e6:.2f}",
                    f"{r['median_seed_ms']:.3f}", f"{r['retention']:.2%}", f"{r['parameters']:.0f}", r["pareto_macs"],
                    f"{r['delta_accuracy_pp']:+.2f}", f"{r['mac_reduction_pct']:+.1f}%", f"{r['latency_reduction_pct']:+.1f}%")),
    )
    sections = []
    for title, rows, header, transform in configs:
        sections += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        sections.extend("| " + " | ".join(str(v) for v in transform(r)) + " |" for r in rows)
        sections.append("")
    sections += ["## Knowledge distillation", "",
                 "| Student | T | KD weight | CE % | KD % | Gain pp | MACs (M) | Extra fit s |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (role, temp, weight), rows in groups(kd, ("student_role", "temperature", "kd_weight")).items():
        sections.append(f"| {role} | {temp} | {weight:.2f} | {average(rows,'undistilled_accuracy_pct'):.2f} | "
                        f"{average(rows,'distilled_accuracy_pct'):.2f} | {average(rows,'accuracy_gain_pp'):+.2f} | "
                        f"{average(rows,'operator_v1')/1e6:.2f} | {average(rows,'extra_fit_seconds'):+.2f} |")
    (output / "tables.md").write_text("\n".join(sections) + "\n")


def report(pilot, observations, timings, raw_path):
    root = pilot.root
    expected_groups = {"frontier": len(pilot.controls) + 1, "replay": 6,
                       "retention": 3 * len(pilot.config["retentions"]),
                       "distillation": 4 * len(pilot.config["kd_grid"]), "combined": 9}
    expected_seeds = set(pilot.config["seeds"])
    indexed = groups(observations, ("stage", "role"))
    for stage, count in expected_groups.items():
        members = [r for (s, _), r in indexed.items() if s == stage]
        if len(members) != count or any({r["seed"] for r in rows} != expected_seeds for rows in members):
            raise ValueError(f"Cannot render a complete primary report: unfinished stage {stage}")
    rows = seed_table(pilot, observations, timings)
    agg, ref = aggregate(rows)
    kd = kd_comparison(rows)
    selection = read_json(root / "combined_selection.json")
    masks = audit_old_masks(pilot)
    candidates = candidate_tables(pilot, masks)
    runtime = runtime_projections(pilot, observations)
    teacher_metadata = []
    for seed in pilot.config["seeds"]:
        artifact = pilot.teacher(seed)
        teacher_metadata.append({k: artifact[k] for k in ("recipe", "id", "verified_probability_max_difference",
                                                         "validation", "seconds", "best_epoch")})
    write_json(root / "resolved_configs/teacher_validation_checkpoints.json", teacher_metadata)
    write_json(root / "resolved_configs/combined_ce_control.json", {
        "control": "Zero KD at the identical combined graph, architecture, optimizer, initialization and schedule",
        "extra_candidate_evaluations": 0, "selection": selection,
    })
    prepared = [{k: r[k] for k in ("stage", "role", "seed", "validation_pct", "operator_v1", "median_ms", "mean_ms",
                                   "latency_sd_ms", "p95_ms", "graphs_per_second", "latency_samples_per_seed",
                                   "inference_device", "inference_precision",
                                   "end_to_end_median_ms", "end_to_end_p95_ms", "end_to_end_samples_per_seed",
                                   "peak_memory_bytes", "memory_note", "parameters", "unique_edges", "speedup",
                                   "latency_reduction_pct", "teacher_seconds", "search_seconds", "student_fit_seconds",
                                   "preparation_seconds", "break_even_passes", "cost_matched_reference_role",
                                   "cost_matched_speedup", "cost_matched_latency_reduction_pct",
                                   "cost_matched_break_even_passes")}
                for r in rows]
    names = {"seed_level_results": rows, "aggregate_results": agg, "pareto_points": agg, "inference_benchmarks": prepared,
             "gcn_frontier": [r for r in agg if r["stage"] == "frontier"],
             "retention_sensitivity": [r for r in rows if r["stage"] == "retention"],
             "distillation_results": kd, "combined_results": [r for r in agg if r["stage"] in {"combined", "combined_ce"}],
             "candidate_archive": candidates, "mask_diversity": masks, "runtime_projection": runtime,
             "preparation_costs": [{k: v for k, v in r.items() if k.endswith("_seconds") or k in {
                 "role", "stage", "seed", "preparation_scope", "preparation_reusable", "inference_seconds_saved_per_pass",
                 "break_even_passes"}} for r in rows]}
    for name, data in names.items():
        write_csv(root / f"{name}.csv", data)
    (root / "inference_benchmark_raw.csv").write_bytes(raw_path.read_bytes())
    (root / "historical_mac_reconciliation.md").write_text(historical_reconciliation(pilot, masks))
    tables_markdown(root, agg, kd)
    verdict, summary, choice = conclusions(agg, ref, kd, selection, runtime)
    (root / "optimization_pilot_summary.md").write_text(summary)
    (root / "confirmation_recommendation.md").write_text(
        f"# {verdict}\n\nCandidate: {choice['label']} ({choice['stage']}). Reference: {ref['label']}. "
        "Confirm the full-graph size frontier and the candidate with equal-budget random and fixed-ranked architecture controls "
        "before making an evolutionary contribution claim. Freeze the common retention and KD treatment once, match those improvements "
        "across simple alternatives, and repeat synchronized timing on the Mac. The candidate CSV retains the training protocol and parameters.\n"
    )
    figures(root, agg, kd)
    write_json(root / "report_receipt.json", {"verdict": verdict, "rows": len(rows), "candidates": len(candidates),
                                             "choice": choice, "reference": ref})
    print(f"{verdict}. Reported {len(rows)} validation observations and {len(candidates)} candidates.", flush=True)


def package(root):
    output = root / "GROUP16_OPTIMIZATION_PILOT.zip"
    required = (
        "optimization_pilot_summary.md", "protocol.json", "experiment_matrix.csv", "environment.json",
        "selected_architectures.csv", "gcn_frontier.csv", "historical_mac_reconciliation.md",
        "inference_benchmarks.csv", "inference_benchmark_raw.csv", "retention_sensitivity.csv",
        "distillation_results.csv", "combined_results.csv", "seed_level_results.csv", "aggregate_results.csv",
        "candidate_archive.csv", "pareto_points.csv", "mask_diversity.csv", "preparation_costs.csv",
        "runtime_projection.csv", "confirmation_recommendation.md", "test_summary.md", "tables.md",
        "combined_selection.json", "report_receipt.json", "frontier_tuning.json",
    )
    files = [root / name for name in required]
    for directory in ("resolved_configs", "figures", "execution_logs"):
        files.extend(p for p in sorted((root / directory).rglob("*")) if p.is_file() and not p.name.startswith("."))
    checksum = "\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}" for p in files) + "\n"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        zip_path = Path(tmp) / output.name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as packed:
            for p in files:
                packed.write(p, arcname=p.relative_to(root))
            packed.writestr("CHECKSUMS.sha256", checksum)
        with zipfile.ZipFile(zip_path) as packed:
            if packed.testzip() is not None:
                raise ValueError("Optimization archive is corrupt")
        zip_path.replace(output)
    print(f"Verified {output} ({len(files) + 1} files)", flush=True)
