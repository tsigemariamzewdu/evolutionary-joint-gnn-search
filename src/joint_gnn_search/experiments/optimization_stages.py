"""Controlled retention, distillation, search and inference phases for Cora."""

from __future__ import annotations

import statistics as st
import time
from collections import defaultdict

from joint_gnn_search.experiments.extension_protocol import fingerprint
from joint_gnn_search.experiments.extension_records import exclusive, read_json, write_json
from joint_gnn_search.experiments.extension_search import search
from joint_gnn_search.experiments.optimization_fit import (
    ARCH, COSINE, GCN, JOINT, KD_ROLES, RANDOM, RANK, archived_mask, fixed_spec, mask_stats,
    previous_parameters, specification,
)
from joint_gnn_search.experiments.optimization_latency import benchmark
from joint_gnn_search.models.architecture import iter_architecture_specs
from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index


def cohort(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["role"]].append(row)
    return dict(groups)


def mean(rows, field):
    return st.fmean(row[field] for row in rows)


def pick(groups, band_pp, cap=None):
    eligible = {k: rows for k, rows in groups.items() if cap is None or mean(rows, "operator_v1") <= cap}
    if not eligible:
        raise ValueError("No predeclared feasible validation group")
    highest = max(mean(rows, "validation_accuracy") for rows in eligible.values())
    return min((k for k, rows in eligible.items() if mean(rows, "validation_accuracy") >= highest - band_pp / 100 - 1e-12),
               key=lambda k: (mean(eligible[k], "operator_v1"), -mean(eligible[k], "validation_accuracy"), k))


def base_choices(pilot):
    previous = cohort(pilot.observations("replay"))
    frontier = cohort(pilot.observations("frontier"))
    n = len(pilot.config["seeds"])
    if len(previous) != 6 or any(len(rows) != n for rows in (*previous.values(), *frontier.values())) or not frontier:
        raise ValueError("Complete frontier and exact checkpoint replay first")
    target = mean(previous[JOINT], "operator_v1")
    sweep = {k: rows for k, rows in frontier.items() if k.startswith("width_")}
    smallest_matched = min(sweep, key=lambda k: (abs(mean(sweep[k], "operator_v1") - target), k))
    best_full = min(frontier, key=lambda k: (-mean(frontier[k], "validation_accuracy"), mean(frontier[k], "operator_v1"), k))
    under = pick(frontier, 0, target)
    return previous, frontier, smallest_matched, best_full, under


def params(row):
    return row["architecture"], row["optimizer"]["rate"], row["optimizer"]["decay"]


def index(rows):
    return {row["seed"]: row for row in rows}


def retention_id(retention):
    return f"r{round(retention * 100):03d}"


def checked_fit(pilot, role, seed, arguments, pairs, space, *, stage, temperature=1, kd_weight=0.0, extra=None):
    if space is not None:
        if len(pairs) != space.target:
            raise ValueError("Incorrect graph retention")
        observed = {tuple(edge) for edge in pairs.tolist()}
        if not all(tuple(space.edges[i].tolist()) in observed for i in space.forest):
            raise ValueError("Graph breaks protected forest guarantee")
        if space.target == len(space.edges) and not pairs.equal(space.edges):
            raise ValueError("Full retention failed canonical identity")
    arch, rate, decay = arguments
    row = pilot.fit(role, seed, arch, pairs, rate, decay, temperature, kd_weight, stage=stage)
    if row["new_isolates"] != 0 or row["components"] != pilot.graph.structure["connected_components"]:
        raise ValueError("Graph connectivity disagrees with original")
    row.update({"retention": len(pairs) / len(pilot.graph.edges), **(extra or {})})
    write_json(pilot.root / "observations" / stage / f"{role}-{seed}.json", row)
    return row


def ranked(pilot, seed, retention):
    start = time.perf_counter()
    space, scoring, forest = pilot.space(seed, retention)
    begin_decode = time.perf_counter()
    pairs = space.decode(space.mask())
    return space, pairs, {"graph_score_seconds": scoring, "forest_seconds": forest,
                          "graph_decode_seconds": time.perf_counter() - begin_decode,
                          "graph_request_seconds": time.perf_counter() - start}


def retention_stage(pilot):
    previous, frontier, small, _, _ = base_choices(pilot)
    layouts = {"nsga_arch": index(previous[JOINT]), "ranked_arch": index(previous[ARCH]),
               "small_gcn": index(frontier[small])}
    for seed in pilot.config["seeds"]:
        previous_pairs = set()
        for fraction in pilot.config["retentions"]:
            space, pairs, event = ranked(pilot, seed, fraction)
            current = set(map(tuple, pairs.tolist()))
            if not previous_pairs <= current:
                raise ValueError("Ranked graphs are not nested")
            previous_pairs = current
            for role, layout in layouts.items():
                checked_fit(pilot, f"{role}_{retention_id(fraction)}", seed, params(layout[seed]), pairs, space,
                            stage="retention", extra={**event, "layout": role, "target_retention": fraction,
                                                      "teacher_seconds": pilot.teacher(seed)["seconds"]})
    print("Completed fixed-architecture retention sweep", flush=True)


def kd_id(temperature, weight):
    return f"t{temperature}_w{round(100 * weight):02d}"


def distillation_stage(pilot):
    previous, frontier, small, _, _ = base_choices(pilot)
    for seed in pilot.config["seeds"]:
        space, pairs, costs = ranked(pilot, seed, 0.7)
        small_fit = index(frontier[small])[seed]
        fixed_fit = index(previous[ARCH])[seed]
        joint_fit = index(previous[JOINT])[seed]
        joint_graph = pilot.archived_graph(pilot.prior[JOINT, seed])
        roles = {
            "small_full": (small_fit, pilot.graph.edges, None),
            "ranked_small": (small_fit, pairs, space),
            "ranked_arch": (fixed_fit, pairs, space),
            "joint": (joint_fit, joint_graph, space),
        }
        for role, (reference, graph, protected) in roles.items():
            for temperature, weight in pilot.config["kd_grid"]:
                checked_fit(pilot, f"{role}_{kd_id(temperature, weight)}", seed, params(reference),
                            graph, protected, stage="distillation", temperature=temperature, kd_weight=weight,
                            extra={**(costs if protected else {}), "student_role": role,
                                   "teacher_seconds": pilot.teacher(seed)["seconds"] if weight else 0,
                                   "teacher_validation": pilot.teacher(seed)["validation"]})
    print("Completed matched train-node-only distillation grid", flush=True)


def search_result(pilot, method, seed, retention):
    space, _, prep = ranked(pilot, seed, retention)
    if retention == 0.7:
        original = pilot.prior[method, seed]
        arch, rate, decay = previous_parameters(original, pilot.pilot)
        return (arch, rate, decay), pilot.archived_graph(original), original["search"], prep, True
    path = pilot.root / "search" / f"{method}_{retention_id(retention)}_{seed}.json"
    with exclusive(path.with_suffix(".lock")):
        if path.exists():
            saved = read_json(path)
            if saved["protocol"] != pilot.identity:
                raise ValueError("Incompatible search cache")
            outcome = saved["archive"]
            mask = tuple(saved["mask"])
            arch = specification(saved["architecture"])
        else:
            target = retained_edge_count(len(space.edges), 0.7)
            ceiling = pilot.graph.cost(fixed_spec(), target)["operator_v1"]
            schedule = pilot.pilot["training"]["candidate"]
            rate, decay = schedule["learning_rate"], schedule["weight_decay"]
            key = {"stage": "search", "method": method, "retention": retention, "seed": seed}
            pilot.event({**key, "status": "start"})

            def evaluate(pairs, candidate, i):
                _, fit, _ = pilot.train(candidate.to_dict(), pairs, seed + 100000 + i, schedule, rate, decay)
                pilot.event({**key, "status": "candidate_completed", "candidate": i + 1, "seconds": fit.training_wall_time_seconds})
                return {"validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                        "validation_loss": fit.best_validation_loss, "training_seconds": fit.training_wall_time_seconds,
                        "epochs": fit.epochs_completed, "best_epoch": fit.best_epoch,
                        "cost_breakdown": pilot.graph.cost(candidate, len(pairs))}

            try:
                outcome, mask, arch = search(
                    space, list(iter_architecture_specs()), evaluate,
                    lambda spec: pilot.graph.cost(spec, space.target)["operator_v1"], ceiling, seed,
                    pilot.config["candidate_budget"], pilot.pilot, fixed_graph=method == ARCH,
                    random_search=method == RANDOM, track_repair=True,
                )
            except Exception as error:
                pilot.event({**key, "status": "failed", "error": str(error)})
                raise
            write_json(path, {"protocol": pilot.identity, "archive": outcome, "mask": mask, "architecture": arch.to_dict()})
            pilot.event({**key, "status": "complete", "seconds": outcome["seconds"]})
    schedule = pilot.pilot["training"]["final"]
    return (arch.to_dict(), schedule["learning_rate"], schedule["weight_decay"]), space.decode(mask), outcome, prep, False


def matched_search_stage(pilot, fractions=None):
    chosen = fractions if fractions is not None else pilot.config["search_retentions"]
    for fraction in chosen:
        for seed in pilot.config["seeds"]:
            space, _, _ = ranked(pilot, seed, fraction)
            for name in (JOINT, RANDOM, ARCH):
                setup, pairs, archive, prep, reused = search_result(pilot, name, seed, fraction)
                checked_fit(pilot, f"{name}_{retention_id(fraction)}", seed, setup, pairs, space, stage="matched_search",
                            extra={"method": name, "target_retention": fraction, **prep, "search_seconds": archive["seconds"],
                                   "teacher_seconds": pilot.teacher(seed)["seconds"], "reused_search_archive": reused,
                                   "validation_hypervolume": archive["validation_trace"][-1]["hypervolume"]})
        print(f"Completed matched searches at retention {fraction:.2f}", flush=True)


def combined_stage(pilot):
    previous, frontier, small, best, under = base_choices(pilot)
    retention = cohort([r for r in pilot.observations("retention") if r["layout"] == "nsga_arch" and r["target_retention"] < 1])
    distilled = cohort([r for r in pilot.observations("distillation") if r["student_role"] == "joint" and r["kd_weight"] > 0])
    n = len(pilot.config["seeds"])
    if len(retention) != len(pilot.config["retentions"]) - 1 or len(distilled) != len(pilot.config["kd_grid"]) - 1 or any(
        len(rows) != n for rows in (*retention.values(), *distilled.values())
    ):
        raise ValueError("Complete retention and KD grids before combined selection")
    ceiling = pilot.graph.cost(fixed_spec(), retained_edge_count(len(pilot.graph.edges), 0.7))["operator_v1"]
    retention_group = pick(retention, pilot.config["selection_band_pp"], ceiling)
    kd_group = pick(distilled, pilot.config["selection_band_pp"], ceiling)
    fraction = retention[retention_group][0]["target_retention"]
    temperature, weight = distilled[kd_group][0]["temperature"], distilled[kd_group][0]["kd_weight"]
    selection = {"retention": fraction, "retention_group": retention_group, "temperature": temperature,
                 "kd_weight": weight, "kd_group": kd_group, "competitive_matched_cost_gcn": under,
                 "highest_accuracy_full_gcn": best, "distilled_full_gcn": small,
                 "budget": ceiling, "development_selected": True}
    write_json(pilot.root / "combined_selection.json", selection)
    handoff = {name: index(rows) for name, rows in {**previous, **frontier}.items()}
    for seed in pilot.config["seeds"]:
        for role, source in (("accuracy_tuned", best), ("matched_cost", under), ("distilled_full", small)):
            checked_fit(pilot, role, seed, params(handoff[source][seed]), pilot.graph.edges, None, stage="combined",
                        temperature=temperature if role == "distilled_full" else 1,
                        kd_weight=weight if role == "distilled_full" else 0.0,
                        extra={"reference_role": source, "target_retention": 1.0})
        for role, source in (("original_cosine", COSINE), ("original_nsga", JOINT)):
            prior = pilot.prior[source, seed]
            checked_fit(pilot, role, seed, params(handoff[source][seed]), pilot.archived_graph(prior), None,
                        stage="combined", extra={"search_seconds": prior["search"]["seconds"], "target_retention": 0.7})
        space, _, _ = ranked(pilot, seed, fraction)
        for role, method in (("ranked_arch", ARCH), ("ranked_arch_kd", ARCH), ("random", RANDOM), ("combined", JOINT)):
            setup, pairs, archive, prep, reused = search_result(pilot, method, seed, fraction)
            use_kd = role in {"ranked_arch_kd", "combined"}
            checked_fit(pilot, role, seed, setup, pairs, space, stage="combined",
                        temperature=temperature if use_kd else 1, kd_weight=weight if use_kd else 0.0,
                        extra={**prep, "search_seconds": archive["seconds"], "teacher_seconds": pilot.teacher(seed)["seconds"],
                               "target_retention": fraction, "method": method, "reused_search_archive": reused})
    print(f"Completed combined comparison at retention {fraction:.2f}, KD T={temperature}, weight={weight}", flush=True)


def combined_ce_control(pilot):
    """Apply the requested zero-weight control on the already selected graph."""
    selection = read_json(pilot.root / "combined_selection.json")
    fraction = selection["retention"]
    combined = index([r for r in pilot.observations("combined") if r["role"] == "combined"])
    for seed in pilot.config["seeds"]:
        result = combined[seed]
        space, _, _ = ranked(pilot, seed, fraction)
        setup, pairs, archive, prep, _ = search_result(pilot, JOINT, seed, fraction)
        control = checked_fit(pilot, "combined_same_graph_ce", seed, setup, pairs, space, stage="combined_ce",
                              extra={**prep, "target_retention": fraction, "search_seconds": archive["seconds"],
                                     "teacher_seconds": pilot.teacher(seed)["seconds"]})
        matching = ("architecture", "undirected_graph", "operator_v1", "optimizer", "schedule")
        if fingerprint({k: control[k] for k in matching}) != fingerprint({k: result[k] for k in matching}):
            raise ValueError("Combined CE diagnostic changes more than distillation")


def execute(pilot, phase, primary_only=False):
    if phase == "all":
        begun = time.perf_counter()
        pilot.frontier()
        pilot.replay()
        execute(pilot, "latency")
        retention_stage(pilot)
        distillation_stage(pilot)
        combined_stage(pilot)
        combined_ce_control(pilot)
        if not primary_only and (time.perf_counter() - begun) / 60 < pilot.config["optional_search_stop_minutes"]:
            matched_search_stage(pilot)
        execute(pilot, "report")
    elif phase == "latency":
        previous, frontier, _, _, _ = base_choices(pilot)
        benchmark(pilot, [r for rows in (*frontier.values(), *previous.values()) for r in rows], "initial")
    elif phase == "retention":
        retention_stage(pilot)
    elif phase == "distillation":
        distillation_stage(pilot)
    elif phase == "combined":
        combined_stage(pilot)
        combined_ce_control(pilot)
    elif phase == "combined-ce":
        combined_ce_control(pilot)
    elif phase == "matched-search":
        matched_search_stage(pilot)
    elif phase == "report":
        from joint_gnn_search.experiments.optimization_report import report

        stages = ("frontier", "replay", "retention", "distillation", "combined", "combined_ce", "matched_search")
        observations = [row for stage in stages for row in pilot.observations(stage)]
        batch = f"final_{fingerprint(sorted({r['id'] for r in observations}))[:10]}"
        timings, raw_path = benchmark(pilot, observations, batch)
        report(pilot, observations, timings, raw_path)
