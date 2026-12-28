"""Locked 90%-retention comparison: architectures chosen at 70% are moved to the ranked 90% graph.

Rules: docs/CONFIRMATION_PROTOCOL.md. Architectures come from the two searches that
run_extension.py stored for the same dataset and seed; only their validation-based
selection is read. Every final model reads the test labels once, after its choice is saved.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from joint_gnn_search.config import TrainingConfig
from joint_gnn_search.experiments.extension_fit import (
    diagnostics, fixed_spec, load_graph, normalized_energy, teacher, tensor_id, train,
)
from joint_gnn_search.experiments.extension_protocol import ROOT, fingerprint, load_config, plan
from joint_gnn_search.experiments.extension_records import (
    atomic_bytes, exclusive, now, read_json, source_fingerprint, verify_record, write_json,
)
from joint_gnn_search.experiments.extension_search import MaskSpace, edge_scores
from joint_gnn_search.experiments.optimization_fit import FixedGCNSpec, model_for, specification
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import iter_architecture_specs
from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index
from joint_gnn_search.training.distillation import TrainingDistillation
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import fit_with_validation

RANKED, JOINT = "learned_fixed_graph_architecture", "learned_forest_joint_nsga2"
RETENTION, TEMPERATURE, KD_WEIGHT, TUNING_BUDGET = 0.9, 2, 0.25, 20
ROLES = ("full_w16", "full_w24", "full_w24_kd", "full_tuned", "ranked90", "nsga90",
         "ranked90_kd", "nsga90_kd", "random90_same_model", "cosine90_same_model",
         "full_same_model", "ranked90_tuned_gcn")
CPU = torch.device("cpu")


def tune_full_gcn(graph, config, root):
    """Twenty validation-only fits, spread evenly over GCN widths; highest accuracy wins."""
    path = root / "tuning.json"
    if path.exists():
        return read_json(path)["winner"]
    cap = graph.cost(fixed_spec(), retained_edge_count(len(graph.edges), 0.7))["operator_v1"]
    options = [a for a in iter_architecture_specs() if set(a.operators) == {"gcn"}]
    options += [FixedGCNSpec(("gcn", "gcn"), width, dropout, False)
                for width in (8, 24, 48) for dropout in (0.0, 0.3, 0.5)]
    eligible = [a for a in options if graph.cost(a, len(graph.edges))["operator_v1"] <= cap]
    widths = sorted({a.hidden_channels for a in eligible})
    rng = random.Random(config["tuning_seed"])
    pools = {w: [(a, lr, wd) for a in eligible if a.hidden_channels == w
                 for lr in (0.005, 0.01, 0.02) for wd in (0.0005, 0.005)] for w in widths}
    for pool in pools.values():
        rng.shuffle(pool)
    trials = []
    for i in range(TUNING_BUDGET):
        spec, rate, decay = pools[widths[i % len(widths)]].pop()
        _, fit = train(graph, spec, graph.directed, config["tuning_seed"] + i,
                       config["training"]["candidate"], config, CPU, rate=rate, decay=decay)
        trials.append({"architecture": spec.to_dict(), "rate": rate, "decay": decay,
                       "validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                       "validation_loss": fit.best_validation_loss,
                       "operator_v1": graph.cost(spec, len(graph.edges))["operator_v1"]})
    winner = min(trials, key=lambda t: (-t["validation_accuracy"], t["operator_v1"], t["validation_loss"]))
    write_json(path, {"winner": winner, "trials": trials, "ceiling": cap})
    return winner


def recipes(graph, config, root, search_root, seed, stage):
    """Return the graph, model and training settings of every compared model for one seed."""
    manifest = read_json(search_root / "manifest.json")
    if manifest["configuration"] != json.loads(json.dumps(config)):
        raise ValueError("Search results belong to different settings")
    identity, chosen, jobs = manifest["identity"], {}, {}
    for job in plan(config):
        if job.dataset == stage and job.seed == seed and job.method in (RANKED, JOINT):
            record = read_json(search_root / "runs" / f"{job.key}.json")
            if not verify_record(record, job, identity, graph.dataset_id):
                raise ValueError(f"Search record failed its check: {job.key}")
            chosen[job.method], jobs[job.method] = record["selection"]["architecture"], job
    probabilities, info = teacher(graph, jobs[RANKED], config, CPU, search_root, identity)
    learned = edge_scores("teacher", graph.edges, graph.features, seed, probabilities)
    cosine = edge_scores("cosine", graph.edges, graph.features, seed)

    def forest_graph(scores):
        space = MaskSpace.build(graph.edges, graph.nodes, scores, RETENTION, True)
        return space.decode(space.mask())

    target = retained_edge_count(len(graph.edges), RETENTION)
    order = torch.randperm(len(graph.edges), generator=torch.Generator().manual_seed(seed))[:target]
    ranked, by_cosine, rand = forest_graph(learned), forest_graph(cosine), graph.edges[order.sort().values]
    rate, decay = (config["training"]["final"][k] for k in ("learning_rate", "weight_decay"))
    tuned = tune_full_gcn(graph, config, root)
    w16, w24 = (FixedGCNSpec(("gcn", "gcn"), w, 0.5, False).to_dict() for w in (16, 24))
    full = graph.edges
    best = (tuned["architecture"], tuned["rate"], tuned["decay"])
    ours, evolved = (chosen[RANKED], rate, decay), (chosen[JOINT], rate, decay)
    table = {
        "full_w16": (full, (w16, rate, decay), False), "full_w24": (full, (w24, rate, decay), False),
        "full_w24_kd": (full, (w24, rate, decay), True), "full_tuned": (full, best, False),
        "ranked90": (ranked, ours, False), "nsga90": (ranked, evolved, False),
        "ranked90_kd": (ranked, ours, True), "nsga90_kd": (ranked, evolved, True),
        "random90_same_model": (rand, ours, False), "cosine90_same_model": (by_cosine, ours, False),
        "full_same_model": (full, ours, False), "ranked90_tuned_gcn": (ranked, best, False),
    }
    return table, probabilities, info


def fit_role(graph, config, seed, pairs, setup, soft):
    arch, rate, decay = setup
    schedule = config["training"]["final"]
    configure_reproducibility(seed, True, config["threads"])
    model = model_for(graph, specification(arch))
    objective = None if soft is None else TrainingDistillation(
        soft[graph.training[0]].clamp_min(1e-30).log(), TEMPERATURE, KD_WEIGHT)
    directed = symmetric_edge_index(pairs, graph.nodes)
    fit = fit_with_validation(
        model, graph.features, directed, *graph.supervision(CPU), graph.classes,
        TrainingConfig(rate, decay, schedule["epochs"], schedule["patience"], seeds=[seed]),
        training_objective=objective)
    return model.eval(), directed, fit


def run_seed(graph, locked_targets, dataset, seed, config, root, search_root, roles=ROLES, practice=False):
    waiting = [r for r in roles if not (root / "runs" / f"{r}-{seed}.json").exists()]
    if not waiting:
        return 0
    table, probabilities, teacher_info = recipes(graph, config, root, search_root, seed, dataset)
    for role in waiting:
        pairs, setup, distilled = table[role]
        started = time.perf_counter()
        model, directed, fit = fit_role(graph, config, seed, pairs, setup, probabilities if distilled else None)
        structure = graph_structure_metrics(directed, graph.nodes, len(graph.edges))
        extra = structure["connected_components"] - graph.structure["connected_components"]
        isolated = structure["isolated_nodes"] - graph.structure["isolated_nodes"]
        if role != "random90_same_model" and (extra or isolated):
            raise ValueError(f"{role} broke the graph apart")
        with torch.no_grad():
            logits, hidden = model.forward_with_embeddings(graph.features, directed)
            validation = diagnostics(logits, *graph.validation, graph.classes)
        selection = {"role": role, "dataset": dataset, "seed": seed, "architecture": setup[0], "rate": setup[1],
                     "decay": setup[2], "distilled": distilled, "edges": tensor_id(pairs),
                     "best_epoch": fit.best_epoch, "started_at": now()}
        test = None
        if not practice:
            marker = root / "test-boundary" / f"{role}-{seed}.json"
            if marker.exists():
                raise RuntimeError(f"Test labels may already have been read: {marker}")
            write_json(marker, selection)
            indices, labels = locked_targets()
            test = diagnostics(logits, indices, labels, graph.classes)
        blob = io.BytesIO()
        torch.save({"model": model.state_dict(), "pairs": pairs}, blob)
        atomic_bytes(root / "checkpoints" / f"{role}-{seed}.pt", blob.getvalue())
        record = {**selection, "validation": validation, "test": test, "test_reads": int(test is not None),
                  "unique_edges": len(pairs), "retention": len(pairs) / len(graph.edges),
                  "extra_components": extra, "new_isolates": isolated,
                  "cost": graph.cost(specification(setup[0]), len(pairs)),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "dirichlet_energy": normalized_energy(hidden, graph.edges),
                  "epochs": fit.epochs_completed, "fit_seconds": fit.training_wall_time_seconds,
                  "total_seconds": time.perf_counter() - started, "teacher": teacher_info,
                  "dataset_id": graph.dataset_id, "split_id": graph.split_id, "finished_at": now()}
        record["record_hash"] = fingerprint(record)
        write_json(root / "runs" / f"{role}-{seed}.json", record)
    return len(waiting)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--search-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--practice", action="store_true", help="never reads test labels")
    args = parser.parse_args()
    config = load_config(args.config)
    stage = next(g["stage"] for g in config["tiers"].values() if args.dataset in g["datasets"])
    if (stage == "pilot") != args.practice:
        raise ValueError("Practice needs pilot settings; the final test needs locked settings")
    if not args.practice and not (ROOT / "docs/CONFIRMATION_PROTOCOL.md").exists():
        raise ValueError("Write docs/CONFIRMATION_PROTOCOL.md first")
    torch.set_num_threads(config["threads"])
    seeds = sorted({j.seed for j in plan(config) if j.dataset == args.dataset})
    root = args.output.resolve() / args.dataset
    graph, locked_targets = load_graph(args.dataset)
    with exclusive(root / ".lock"):
        identity = {"config": fingerprint(config), "source": source_fingerprint(), "dataset": graph.dataset_id,
                    "script": fingerprint(Path(__file__).read_text())}
        manifest = root / "manifest.json"
        if manifest.exists() and read_json(manifest)["identity"] != identity:
            raise ValueError("Output belongs to different settings or code")
        if not manifest.exists():
            write_json(manifest, {"identity": identity, "configuration": config, "roles": ROLES, "created_at": now()})
        for i, seed in enumerate(seeds, 1):
            run_seed(graph, locked_targets, args.dataset, seed, config, root, args.search_root.resolve(),
                     practice=args.practice)
            print(f"[{i}/{len(seeds)}] {args.dataset} seed {seed} complete", flush=True)


if __name__ == "__main__":
    main()
