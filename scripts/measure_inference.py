"""Measured latency and peak memory of one full-graph forward pass, on one machine.

Weights are random: neither quantity depends on their values. Labels are never read and nothing
is trained. Sparse graphs keep the cosine forest plus random edges at the same exact budget as
the saved runs, because the saved outcome files hold the architecture but not the edge mask.

    measure_inference.py --outcomes FILE.jsonl --dataset Cora --output OUT.jsonl
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

import pilot_compare as compare
import pilot_sparsifiers as pilot
from joint_gnn_search.config import DatasetConfig
from joint_gnn_search.data.flickr import FLICKR_DATASET_CONFIG, load_flickr
from joint_gnn_search.models.architecture import ArchitectureSpec, ConfigurableGNN
from joint_gnn_search.sparsification.edges import (
    cosine_edge_scores, retained_edge_count, symmetric_edge_index, unique_undirected_edges)

ROOT = Path(__file__).resolve().parents[1]


def peak_bytes(model, x, edges):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        model(x, edges)
    now = peak = 0
    for event in prof.profiler.kineto_results.events():
        if event.name() == "[memory]":
            now += event.nbytes()
            peak = max(peak, now)
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.outcomes, args.output = args.outcomes.resolve(), args.output.resolve()
    os.chdir(ROOT)
    torch.set_num_threads(args.threads)
    config = FLICKR_DATASET_CONFIG if args.dataset == "Flickr" else DatasetConfig(name=args.dataset)
    data, stats = (load_flickr if args.dataset == "Flickr" else pilot.LOADERS[args.dataset])(config)
    x, classes, n = data.x, int(stats["num_classes"]), data.num_nodes
    unique = unique_undirected_edges(data.edge_index).cpu()
    tree = compare.forest(unique.numpy(), cosine_edge_scores(unique, x).numpy(), n)
    order = np.random.default_rng(0).permutation(np.setdiff1d(np.arange(len(unique)), tree))
    graphs = {1.0: symmetric_edge_index(unique, n)}
    for r in (0.7, 0.9):
        keep = np.sort(np.r_[tree, order[: retained_edge_count(len(unique), r) - len(tree)]])
        graphs[r] = symmetric_edge_index(unique[torch.from_numpy(keep)], n)

    jobs = [(f"full_{k}", None, 1.0, ArchitectureSpec((k, k), 64, 0.0, False)) for k in ("gcn", "gat", "sage")]
    jobs.append(("pruned_gcn", None, 0.7, ArchitectureSpec(("gcn", "gcn"), 64, 0.0, False)))
    for row in map(json.loads, args.outcomes.open()):
        name = row.get("condition")
        if row["dataset"] != args.dataset or row.get("guidance") != "ga":
            continue
        if name not in ("architecture_only", "full_repaired_joint") or row["retention_ratio"] not in (0.7, 0.9):
            continue
        a = row["architecture"]
        spec = ArchitectureSpec(tuple(a["operators"]), a["hidden_channels"], a["dropout"], a["residual"])
        full = name == "architecture_only"
        jobs.append((name if full else f"{name}_{row['retention_ratio']}", row["seed"], 1.0 if full else row["retention_ratio"], spec))

    torch.manual_seed(0)
    models = [ConfigurableGNN(x.shape[1], classes, j[3]).eval() for j in jobs]
    times = [[] for _ in jobs]
    rng = np.random.default_rng(0)
    with torch.inference_mode():
        for model, j in zip(models, jobs):
            for _ in range(2):
                model(x, graphs[j[2]])
        for _ in range(args.rounds):  # shuffled rounds spread any slow period over all models
            for i in rng.permutation(len(jobs)):
                start = time.perf_counter()
                models[i](x, graphs[jobs[i][2]])
                times[i].append(1000 * (time.perf_counter() - start))
        peaks = [peak_bytes(m, x, graphs[j[2]]) for m, j in zip(models, jobs)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for j, t, p in zip(jobs, times, peaks):
            f.write(json.dumps({"dataset": args.dataset, "method": j[0], "seed": j[1], "edges_kept": j[2],
                                "operators": j[3].operators, "width": j[3].hidden_channels, "median_ms": statistics.median(t),
                                "rounds": len(t), "threads": args.threads, "peak_mb": p / 1e6}) + "\n")


if __name__ == "__main__":
    main()
