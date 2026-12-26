"""Protected forests on ogbn-arxiv. Rules: docs/ARXIV_STUDY_PROTOCOL.md

    --timing | --smoke OUT | --run | --analyze   (--analyze refuses if any declared run is missing)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import resource
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import revision_study as rs
from backbone_study import RIVALS, RULES, TRAINED, dspar

ARCHIVE = Path.home() / "assignments/external/ogbn-arxiv/arxiv.zip"
CACHE = rs.ROOT / "results/journal_revision/arxiv_study/arxiv.npz"
OUTPUT = CACHE.with_name("outcomes.jsonl")
SEEDS = tuple(range(7101, 7116))
RETENTIONS = (0.2, 0.7)
WIDTH, DROPOUT, RATE, EPOCHS, CLASSES = 128, 0.5, 0.01, 500, 40
_DATA: dict = {}
_SCORES: dict = {}


def prepare():
    """Official raw files to one array file; edges become unique and undirected."""
    import gzip
    import numpy as np

    if CACHE.exists():
        return
    with zipfile.ZipFile(ARCHIVE) as z:
        table = lambda path, kind: np.loadtxt(gzip.open(z.open(f"arxiv/{path}.csv.gz"), "rt"), delimiter=",", dtype=kind)
        edges = np.sort(table("raw/edge", np.int64), 1)
        x, y = table("raw/node-feat", np.float32), table("raw/node-label", np.int64)
        split = {s: table(f"split/time/{f}", np.int64) for s, f in (("train", "train"), ("val", "valid"), ("test", "test"))}
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    assert x.shape == (169343, 128) and len(y) == 169343 and y.max() == 39 and sum(map(len, split.values())) == 169343
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE.with_name("part.npz")
    np.savez(temporary, x=x, y=y, edges=edges, **split)
    temporary.rename(CACHE)


def load(synthetic=False):
    if _DATA:
        return _DATA
    import numpy as np
    import torch

    if synthetic:  # same size, random content; for timing and tests only
        g = np.random.default_rng(0)
        n = 169343
        edges = np.unique(np.sort(np.stack([g.integers(0, n, 1170000), (n * g.random(1170000) ** 2).astype(np.int64)], 1), 1), axis=0)
        order = g.permutation(n)
        raw = {"x": g.normal(size=(n, 128)).astype(np.float32), "y": g.integers(0, CLASSES, n), "edges": edges[edges[:, 0] != edges[:, 1]],
               "train": order[:90941], "val": order[90941:120740], "test": order[120740:]}
    else:
        raw = dict(np.load(CACHE))
    _DATA.update({k: torch.from_numpy(v) if k in ("x", "y") else v for k, v in raw.items()})
    for s in ("train", "val", "test"):
        _DATA[s] = torch.from_numpy(raw[s])
    return _DATA


def matrix(edges, n, weight=None):
    """Symmetric GCN normalization with self-loops, as a sparse matrix."""
    import numpy as np
    import torch
    from scipy.sparse import coo_matrix, eye

    w = np.ones(len(edges)) if weight is None else weight
    a = coo_matrix((w, (edges[:, 0], edges[:, 1])), (n, n)).tocsr()
    a = a + a.T + eye(n, format="csr")
    d = 1 / np.sqrt(np.asarray(a.sum(1)).ravel())
    a = a.multiply(d[:, None]).multiply(d[None, :]).tocsr().astype(np.float32)
    a.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int64)), torch.from_numpy(a.indices.astype(np.int64)), torch.from_numpy(a.data), a.shape)


def device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def propagation(edges, n, weight):
    """x -> A x for the symmetric matrix A, so the backward pass is the same product."""
    import torch

    a = matrix(edges, n, weight)
    start = a.crow_indices()
    row = torch.repeat_interleave(torch.arange(n), start[1:] - start[:-1]).to(device())
    col, value = a.col_indices().to(device()), a.values().to(device())[:, None]
    product = lambda x: torch.zeros_like(x).index_add_(0, row, x.index_select(0, col) * value)

    class Propagate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return product(x)

        @staticmethod
        def backward(ctx, gradient):
            return product(gradient)

    return Propagate.apply


def fit(edges, weight, seed, epochs=EPOCHS):
    """Three-layer GCN of the authors' DSpar arxiv configuration; the epoch is chosen on validation accuracy."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    d, dev = load(), device()
    torch.manual_seed(seed)
    propagate = propagation(edges, len(d["x"]), weight)
    x, y, train, val = (d[k].to(dev) for k in ("x", "y", "train", "val"))
    lin = nn.ModuleList([nn.Linear(128, WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, CLASSES)])
    norm = nn.ModuleList([nn.BatchNorm1d(WIDTH), nn.BatchNorm1d(WIDTH)])
    for layer in lin:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    lin, norm = lin.to(dev), norm.to(dev)
    parameters = [*lin.parameters(), *norm.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=RATE)

    def forward(training):
        h = x
        norm.train(training)
        for i, layer in enumerate(lin):
            h = propagate(layer(h))
            if i < 2:
                h = F.dropout(F.relu(norm[i](h)), DROPOUT, training)
        return h

    best, kept = -1.0, None
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = F.cross_entropy(forward(True)[train], y[train])
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 0.5)
        optimizer.step()
        if epoch % 5 == 0 or epoch == epochs:
            with torch.no_grad():
                out = forward(False)
                accuracy = float((out[val].argmax(1) == y[val]).float().mean())
            if accuracy > best:
                best, kept = accuracy, out.clone()
    assert torch.isfinite(kept).all() and torch.isfinite(loss)
    return kept.cpu(), best


def prune(rule, retention, seed, epochs):
    """Kept edges, importance weights or None, extra components."""
    import numpy as np
    import torch
    import pilot_compare as pilot
    from torch.nn import functional as F
    from joint_gnn_search.sparsification.edges import retained_edge_count

    d = load()
    edges, n = d["edges"], len(d["x"])
    if rule == "full":
        return edges, None, 0
    keep, weight = retained_edge_count(len(edges), retention), None
    noise = np.random.default_rng(seed).random(len(edges))
    if rule == "dspar":
        chosen, weight = dspar(edges, keep, seed, n)
    elif rule == "random":
        chosen = np.argsort(-noise, kind="stable")[:keep]
    else:
        score = noise
        if rule == TRAINED:
            if seed not in _SCORES:  # the same teacher serves both levels
                p = torch.softmax(fit(edges, None, seed + 1000, epochs)[0], 1)
                _SCORES[seed] = (p[edges[:, 0]] * p[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * noise
            score = _SCORES[seed]
        elif rule == "cosine_forest+cosine":
            unit = F.normalize(d["x"], dim=1)
            score = (unit[edges[:, 0]] * unit[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * noise
        order = score.copy()
        order[pilot.forest(edges, score, n)] = np.inf
        chosen = np.argsort(-order, kind="stable")[:keep]
    kept = edges[chosen]
    assert len(kept) == keep
    return kept, weight, int(pilot.components(kept, n) - pilot.components(edges, n))


def work(task):
    rule, retention, seed, smoke, synthetic, threads = task
    os.chdir(rs.ROOT)
    import torch

    torch.set_num_threads(threads)
    started = time.time()
    d, epochs = load(synthetic), 5 if smoke else EPOCHS
    edges, weight, extra = prune(rule, retention, seed, epochs)
    out, validation = fit(edges, weight, seed, epochs)
    test = None if smoke else 100 * float((out[d["test"]].argmax(1) == d["y"][d["test"]]).float().mean())  # read once, after selection
    return {"dataset": "ogbn-arxiv", "rule": rule, "retention": retention, "seed": seed, "edges": len(edges), "extra_components": extra,
            "validation": 100 * validation, "test": test, "test_reads": 0 if smoke else 1, "seconds": time.time() - started,
            "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9}


def tasks(seeds):
    """The low level first; the full graph once per seed."""
    return [("full", 1.0, s) for s in seeds] + [(q, r, s) for r in RETENTIONS for s in seeds for q in RULES if q != "full"]


def run(seeds, workers, threads, output, smoke, synthetic):
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["rule"], r["retention"], r["seed"]) for r in map(json.loads, output.open())} if output.exists() else set()
    todo, started = [t for t in tasks(seeds) if t not in done], time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, output.open("a") as f:
        for i, future in enumerate(as_completed([pool.submit(work, (*t, smoke, synthetic, threads)) for t in todo]), 1):
            r = future.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"arxiv {i}/{len(todo)} {r['rule']} {r['retention']} seed {r['seed']} {r['seconds']:.0f}s {r['peak_gb']:.1f} GB; "
                  f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def analyze(path=OUTPUT, seeds=SEEDS):
    import statistics as st

    cells = {}
    for r in map(json.loads, path.open()) if path.exists() else ():
        assert r["test_reads"] == 1 and r["seed"] not in cells.setdefault((r["rule"], r["retention"]), {})
        cells[r["rule"], r["retention"]][r["seed"]] = r
    complete = lambda k: sorted(cells.get(k, {})) == sorted(seeds)
    ready = [k for k in RETENTIONS if complete(("full", 1.0)) and all(complete((q, k)) for q in RULES if q != "full")]
    if not ready:
        raise SystemExit("ogbn-arxiv is not finished; no score shown")
    values = lambda k: [cells[k][s]["test"] for s in seeds]
    tests, shown = [], [("full", 1.0)] + [(q, k) for k in ready for q in RULES if q != "full"]
    for k in ready:
        assert len({r["edges"] for q in RULES if q != "full" for r in cells[q, k].values()}) == 1
        family = [{"retention": k, "other": q, **rs.compare(values((TRAINED, k)), values((q, k)))} for q in RIVALS]
        for t, p in zip(family, rs.holm([t["p"] for t in family])):
            t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
        tests += family
    means = [{"rule": q, "retention": k, "mean": st.mean(values((q, k))), "sd": st.stdev(values((q, k))),
              "extra_components": st.mean(r["extra_components"] for r in cells[q, k].values())} for q, k in shown]
    path.with_name("analysis.json").write_text(json.dumps({"seeds": list(seeds), "finished": ready, "means": means, "tests": tests}, indent=1))
    for row in means + tests:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="with --smoke: random data of the same size")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.synthetic and not args.smoke:
        parser.error("--synthetic is for --smoke only")
    smoke = args.smoke.resolve() if args.smoke else None
    os.chdir(rs.ROOT)
    if args.analyze:
        return analyze()
    if args.timing:
        import torch

        torch.set_num_threads(args.threads)
        d = load(True)
        started = time.time()
        fit(d["edges"], None, 1, 5)
        print(f"{(time.time() - started) / 5:.2f} s per epoch with {args.threads} threads; {len(d['edges'])} edges")
        return
    if not args.synthetic:
        prepare()
    run((9901,) if smoke else SEEDS, args.workers, args.threads, smoke or OUTPUT, bool(smoke), args.synthetic)


if __name__ == "__main__":
    main()
