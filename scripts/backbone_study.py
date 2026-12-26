"""Protected forests on stronger backbones, and official-style DSpar. Rules: docs/BACKBONE_STUDY_PROTOCOL.md

    --smoke OUT | --run | --analyze   (--analyze refuses if any declared run is missing)
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import revision_study as rs

OUTPUT = rs.ROOT / "results/journal_revision/backbone_study/outcomes.jsonl"
SEEDS = tuple(range(6101, 6116))
TUNING_SEED = 6001
TRIALS = 24
BACKBONES = ("gcn", "appnp", "gatv2", "gcnii")
TRAINED = "teacher_forest+teacher"
RIVALS = ("random_forest+random", "cosine_forest+cosine", "random", "dspar")
RULES = ("full", TRAINED, *RIVALS)
RATES, DECAYS, DROPOUTS = (0.005, 0.01, 0.02), (5e-4, 5e-3), (0.3, 0.5, 0.7)
SHAPES = {  # width, layers or propagation steps, strength of the link to the input
    "gcn": [(w, 2, 0.0) for w in (64, 128)],
    "gcnii": [(64, 8, a) for a in (0.1, 0.2)],
    "appnp": [(64, k, a) for k in (5, 10) for a in (0.1, 0.2)],
    "gatv2": [(w, 2, 0.0) for w in (32, 64)],
}


def build(backbone, inputs, classes, config, weight=None):
    import torch
    from torch.nn import functional as F
    from torch_geometric.nn import APPNP, GATv2Conv, GCN2Conv, GCNConv

    width, depth, alpha = config["shape"]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight  # importance weights of the pruned graph; None for unweighted graphs
            if backbone == "gcn":
                self.layers = torch.nn.ModuleList([GCNConv(inputs, width), GCNConv(width, classes)])
            elif backbone == "gatv2":
                self.layers = torch.nn.ModuleList([GATv2Conv(inputs, width // 8, heads=8), GATv2Conv(width, classes, heads=1)])
            else:
                self.first, self.last = torch.nn.Linear(inputs, width), torch.nn.Linear(width, classes)
                self.layers = (torch.nn.ModuleList([GCN2Conv(width, alpha, 0.5, i + 1) for i in range(depth)]) if backbone == "gcnii"
                               else torch.nn.ModuleList([APPNP(depth, alpha)]))

        def forward(self, x, edges):
            drop = lambda t: F.dropout(t, config["dropout"], self.training)
            extra = {} if self.weight is None else {"edge_weight": self.weight}
            if backbone in ("gcn", "gatv2"):
                activation = F.relu if backbone == "gcn" else F.elu
                return self.layers[1](drop(activation(self.layers[0](drop(x), edges, **extra))), edges, **extra)
            hidden = F.relu(self.first(drop(x)))
            if backbone == "appnp":
                return self.layers[0](self.last(drop(hidden)), edges, **extra)
            start = hidden
            for layer in self.layers:
                hidden = F.relu(layer(drop(hidden), start, edges, **extra))
            return self.last(drop(hidden))

    return Net()


def fit(name, backbone, config, edges, seed, weight=None, smoke=False, epochs=500, patience=100):
    from joint_gnn_search.config import TrainingConfig
    from joint_gnn_search.training.reproducibility import configure_reproducibility
    from joint_gnn_search.training.trainer import fit_with_validation

    d = rs.load(name)
    configure_reproducibility(seed, True, 1)
    model = build(backbone, d["x"].shape[1], d["classes"], config, weight)
    result = fit_with_validation(model, d["x"], edges, *d["train"], *d["val"], d["classes"],
                                 TrainingConfig(config["rate"], config["decay"], 3 if smoke else epochs, patience, 0.0, [seed]))
    return model, float(result.frozen_validation_metrics["accuracy"]), float(result.frozen_validation_metrics["loss"])


def configurations(backbone):
    grid = [{"shape": s, "rate": r, "decay": w, "dropout": p} for s, r, w, p in itertools.product(SHAPES[backbone], RATES, DECAYS, DROPOUTS)]
    random.Random(TUNING_SEED).shuffle(grid)
    return grid[:TRIALS]


def dspar(edges, keep, seed, n):
    """Algorithm 1 of the official DSpar code, stopped at `keep` distinct undirected edges.

    Directed edges are drawn with replacement with probability proportional to 1/d_i + 1/d_j. A kept
    edge weighs count / (draws * probability). As in the official code, both directions are then summed.
    """
    import numpy as np

    m = len(edges)
    degree = np.bincount(edges.ravel(), minlength=n)
    p = np.tile(1 / degree[edges[:, 0]] + 1 / degree[edges[:, 1]], 2)
    p /= p.sum()
    rng, draws, seen, total = np.random.default_rng(seed), [], np.zeros(m, bool), 0
    cumulative = np.cumsum(p)
    while total < keep:
        batch = np.minimum(np.searchsorted(cumulative, rng.random(m)), 2 * m - 1)
        first = np.unique(batch % m, return_index=True)
        fresh = np.sort(first[1][~seen[first[0]]])
        if total + len(fresh) >= keep:
            batch = batch[: fresh[keep - total - 1] + 1]
        draws.append(batch)
        seen[batch % m] = True
        total = int(seen.sum())
    count = np.bincount(np.concatenate(draws), minlength=2 * m)
    weight = count / count.sum() / p
    return np.flatnonzero(seen), (weight[:m] + weight[m:])[seen]


def prune(name, backbone, rule, seed, config, smoke):
    """Stored edges, importance weights or None, number of undirected edges, extra components."""
    import numpy as np
    import torch
    import pilot_compare as pilot
    from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index

    d = rs.load(name)
    edges, n = d["edges"], len(d["x"])
    array, keep = edges.numpy(), retained_edge_count(len(edges), rs.LOW[name])
    if rule == "full":
        return symmetric_edge_index(edges, n), None, len(edges), 0
    if rule == TRAINED:
        full = symmetric_edge_index(edges, n)
        teacher = fit(name, backbone, config, full, seed + 1000, smoke=smoke)[0].eval()
        with torch.no_grad():
            p = torch.softmax(teacher(d["x"], full), 1)
        score = (p[edges[:, 0]] * p[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * np.random.default_rng(seed).random(len(edges))
        order = score.copy()
        order[pilot.forest(array, score, n)] = np.inf
        chosen, weight = np.sort(np.argsort(-order, kind="stable")[:keep]), None
    elif rule == "dspar":
        chosen, weight = dspar(array, keep, seed, n)
    else:
        kept = rs.prune(name, rule, rs.LOW[name], seed)
        return kept[0], None, kept[2], kept[3]
    extra = int(pilot.components(array[chosen], n) - pilot.components(array, n))
    if weight is None or backbone == "gatv2":  # GATv2 has no edge weights: same edges, unweighted
        return symmetric_edge_index(edges[torch.from_numpy(chosen)], n), None, len(chosen), extra
    pairs = edges[torch.from_numpy(chosen)].t()
    w = torch.from_numpy(weight).float()
    return torch.cat([pairs, pairs.flip(0)], 1), torch.cat([w, w]), len(chosen), extra


def tune(name, backbone, smoke):
    from joint_gnn_search.sparsification.edges import symmetric_edge_index

    d = rs.load(name)
    full, trials = symmetric_edge_index(d["edges"], len(d["x"])), []
    for config in configurations(backbone)[: 2 if smoke else TRIALS]:
        _, accuracy, loss = fit(name, backbone, config, full, TUNING_SEED, smoke=smoke, epochs=200, patience=50)
        trials.append({**config, "validation": accuracy, "loss": loss})
    return {"best": max(trials, key=lambda t: (t["validation"], -t["loss"])), "trials": trials}


def work(task):
    name, backbone, rule, seed, best, smoke = task
    os.chdir(rs.ROOT)
    import torch

    torch.set_num_threads(1)
    started = time.time()
    row = {"dataset": name, "backbone": backbone, "rule": rule, "seed": seed}
    if rule == "tune":
        row.update(tune(name, backbone, smoke))
    else:
        edges, weight, kept, extra = prune(name, backbone, rule, seed, best, smoke)
        model, validation, _ = fit(name, backbone, best, edges, seed, weight, smoke)
        row.update(retention=1.0 if rule == "full" else rs.LOW[name], validation=100 * validation, edges=kept, extra_components=extra,
                   test=rs.score(name, model, edges, smoke), test_reads=0 if smoke else 1)
    return {**row, "seconds": time.time() - started}


def run(names, seeds, workers, output, smoke):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in output.open()] if output.exists() else []
    done = {(r["dataset"], r["backbone"], r["rule"], r["seed"]) for r in rows}
    best = {(r["dataset"], r["backbone"]): r["best"] for r in rows if r["rule"] == "tune"}
    started = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, output.open("a") as f:
        for backbone, name in itertools.product(BACKBONES, names):  # a backbone is finished on every dataset before the next starts
            for group in ([(backbone, "tune", TUNING_SEED)], [(backbone, q, s) for s in seeds for q in RULES]):
                tasks = [t for t in group if (name, *t) not in done]
                futures = [pool.submit(work, (name, *t, best.get((name, t[0])), smoke)) for t in tasks]
                for i, future in enumerate(as_completed(futures), 1):
                    r = future.result()
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    if r["rule"] == "tune":
                        best[name, r["backbone"]] = r["best"]
                    print(f"{name} {i}/{len(tasks)} {r['backbone']} {r['rule']} seed {r['seed']} {r['seconds']:.0f}s; "
                          f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def analyze(path=OUTPUT, seeds=SEEDS, names=("Cora", "CiteSeer", "PubMed")):
    import statistics as st

    cells, edges = {}, {}
    for r in map(json.loads, path.open()) if path.exists() else ():
        if r["rule"] != "tune":
            key = (r["dataset"], r["backbone"], r["rule"])
            assert r["test_reads"] == 1 and r["seed"] not in cells.setdefault(key, {})
            cells[key][r["seed"]] = r
            if r["rule"] != "full":
                edges.setdefault(r["dataset"], set()).add(r["edges"])
    ready = [b for b in BACKBONES if all(sorted(cells.get((d, b, q), {})) == sorted(seeds) for d in names for q in RULES)]
    if not ready:
        raise SystemExit("No backbone is finished on all datasets; no score shown")
    assert all(len(v) == 1 for v in edges.values()), edges
    values = lambda *k: [cells[k][s]["test"]["accuracy"] for s in seeds]
    tests, means = [], []
    for b in ready:
        family = [{"backbone": b, "dataset": d, "other": q, **rs.compare(values(d, b, TRAINED), values(d, b, q))} for d in names for q in RIVALS]
        for t, p in zip(family, rs.holm([t["p"] for t in family])):
            t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
        tests += family
        means += [{"backbone": b, "dataset": d, "rule": q, "mean": st.mean(values(d, b, q)), "sd": st.stdev(values(d, b, q)),
                   "extra_components": st.mean(cells[d, b, q][s]["extra_components"] for s in seeds)} for d in names for q in RULES]
    result = {"seeds": list(seeds), "finished": ready, "unfinished": [b for b in BACKBONES if b not in ready], "means": means, "tests": tests}
    path.with_name("analysis.json").write_text(json.dumps(result, indent=1))
    for m in means:
        print(f"{m['backbone']:6}{m['dataset']:9}{m['rule']:24}{m['mean']:6.2f} +- {m['sd']:.2f}  extra {m['extra_components']:.0f}")
    for t in tests:
        print(f"{t['backbone']:6}{t['dataset']:9} vs {t['other']:22}{t['difference']:+.2f} [{t['low']:+.2f}, {t['high']:+.2f}] Holm p={t['holm_p']:.4f} {t['outcome']}")
    print("unfinished:", result["unfinished"] or "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=rs.DATASETS, default=list(rs.DATASETS))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    smoke = args.smoke.resolve() if args.smoke else None
    os.chdir(rs.ROOT)
    if args.analyze:
        return analyze()
    run(args.datasets, (9901,) if smoke else SEEDS, args.workers, smoke or OUTPUT, bool(smoke))


if __name__ == "__main__":
    main()
