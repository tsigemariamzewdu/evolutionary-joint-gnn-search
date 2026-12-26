"""Validation-only comparison of edge-removal rules on one tuned GCN.

Every rule keeps exactly the same number of edges and trains the same model.
"forest" rules protect a spanning forest, so no component is ever split.
"teacher" rules score an edge by how strongly a full-graph GCN, trained on
training labels only, predicts the same class at both ends.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

import pilot_sparsifiers as pilot

RULES = (
    "full", "dropedge", "random", "degree", "cosine", "teacher",
    "random_forest+random", "cosine_forest+random", "cosine_forest+cosine",
    "cosine_forest+degree", "cosine_forest+teacher", "teacher_forest+teacher",
)


def forest(edges, score, n):
    """Indices of a maximum-score spanning forest."""
    weight = 1.0 + (score.max() - score)
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}
    tree = minimum_spanning_tree(
        coo_matrix((weight, (edges[:, 0], edges[:, 1])), (n, n)).tocsr()
    ).tocoo()
    return np.array([index[(int(a), int(b))] for a, b in zip(tree.row, tree.col)])


def components(edges, n):
    return connected_components(
        coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (n, n)), False
    )[0]


def teacher_probabilities(name, config, seed):
    """Full-graph model selected on validation accuracy; returns class probabilities."""
    x, edges, y, train, validation, _, classes = pilot.load(name)
    torch.manual_seed(seed + 1000)
    model = pilot.GCN(x.shape[1], classes, config["width"], config["layers"], config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["wd"])
    matrix = pilot.propagation(edges, len(x))
    best, waited, kept = (-1.0, 0.0), 0, None
    for _ in range(500):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(model(x, matrix)[train], y[train]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out = model(x, matrix)
        key = (float((out[validation].argmax(1) == y[validation]).float().mean()),
               -float(F.cross_entropy(out[validation], y[validation])))
        if key > best:
            best, waited, kept = key, 0, out.softmax(1)
        else:
            waited += 1
            if waited >= 100:
                break
    return kept


def select_edges(name, config, rule, retention, seed):
    """Kept edges, optional per-epoch training sampler, and extra components."""
    x, edge_tensor, *_ = pilot.load(name)
    edges = edge_tensor.numpy()
    n, m = len(x), len(edges)
    rng = np.random.default_rng(seed)
    keep = round(retention * m)
    random = rng.random(m)
    unit = F.normalize(x, dim=1)
    scores = {
        "random": random,
        "cosine": (unit[edges[:, 0]] * unit[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * random,
    }
    scores["mincosine"] = -scores["cosine"]
    if "betweenness" in rule:
        import networkx as nx
        graph = nx.Graph(map(tuple, edges.tolist()))
        value = nx.edge_betweenness_centrality(graph, k=min(1000, len(graph)), seed=0)
        scores["betweenness"] = np.array(
            [value.get((a, b), value.get((b, a))) for a, b in edges.tolist()]
        )
    degree = np.bincount(edges.ravel(), minlength=n)
    probability = 1 / degree[edges[:, 0]] + 1 / degree[edges[:, 1]]
    # Gumbel-style keys: sampling without replacement in proportion to probability.
    scores["degree"] = np.log(rng.random(m)) / probability
    if "teacher" in rule:
        p = teacher_probabilities(name, config, seed)
        scores["teacher"] = (p[edges[:, 0]] * p[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * random
    sampler = None
    if rule in ("full", "dropedge"):
        chosen = np.arange(m)
        if rule == "dropedge":
            def sampler(epoch):
                g = np.random.default_rng(seed * 100003 + epoch)
                return edge_tensor[torch.from_numpy(g.permutation(m)[:keep])]
    elif "+" in rule:
        tree_rule, fill = rule.split("_forest+")
        tree = forest(edges, scores[tree_rule], n)
        fill_score = scores[fill].copy()
        fill_score[tree] = np.inf
        assert keep >= len(tree)
        chosen = np.argsort(-fill_score, kind="stable")[:keep]
    else:
        chosen = np.argsort(-scores[rule], kind="stable")[:keep]
    kept = edge_tensor[torch.from_numpy(np.sort(chosen))]
    return kept, sampler, int(components(edges[chosen], n) - components(edges, n))


def job(task):
    name, config, rule, retention, seed = task
    torch.set_num_threads(2)
    started = time.time()
    kept, sampler, extra = select_edges(name, config, rule, retention, seed)
    result = pilot.fit(name, kept, config, seed, sampler)
    return {"dataset": name, "rule": rule, "retention": retention, "seed": seed, **result,
            "edges": len(kept), "extra_components": extra, "seconds": time.time() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=pilot.LOADERS, required=True)
    parser.add_argument("--config", type=json.loads, required=True)
    parser.add_argument("--retentions", type=float, nargs="+", required=True)
    parser.add_argument("--rules", nargs="+", default=RULES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = [(args.dataset, args.config, rule, r, s) for r in args.retentions
             for rule in args.rules for s in args.seeds
             if rule != "full" or r == args.retentions[0]]
    rows = pilot.run(job, tasks, args.workers, args.output)
    for r in args.retentions:
        print(f"\n{args.dataset} keep {r:.0%}   validation / holdout (mean, sd) / extra pieces")
        for rule in args.rules:
            g = [q for q in rows if q["rule"] == rule and (q["retention"] == r or rule == "full")]
            v, h = [np.array([q[k] for q in g]) for k in ("validation", "holdout")]
            print(f"  {rule:24s} {v.mean():6.2f} | {h.mean():6.2f} ± {h.std(ddof=1):.2f} | {np.mean([q['extra_components'] for q in g]):.0f}")


if __name__ == "__main__":
    main()
