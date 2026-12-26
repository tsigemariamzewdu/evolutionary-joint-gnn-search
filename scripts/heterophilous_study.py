"""Revision study on Chameleon and Roman-Empire. Rules: docs/HETEROPHILOUS_STUDY_PROTOCOL.md

Reuses scripts/revision_study.py unchanged; only the data loader, the dataset list, and one extra rule are added.

    --smoke OUT | --run | --analyze D | --confirm   (the last two refuse if any declared run is missing)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import revision_study as rs

SOURCE = Path.home() / "assignments/external/heterophilous"
FILES = {"Chameleon": "chameleon_filtered.npz", "RomanEmpire": "roman_empire.npz"}
RULES = ("teacher_forest+teacher", "random_forest+random", "cosine_forest+cosine", "degree", "random")
rs.DATASETS = tuple(FILES)
rs.OUTPUT = rs.ROOT / "results/journal_revision/heterophilous_study/outcomes.jsonl"
CONFIRM = rs.OUTPUT.with_name("confirmation.jsonl")
_prune = rs.prune


def load(name):
    if name in rs._CACHE:
        return rs._CACHE[name]
    import numpy as np
    import torch

    raw = np.load(SOURCE / FILES[name], allow_pickle=False)
    edges = np.sort(raw["edges"], 1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    data = SimpleNamespace(x=torch.from_numpy(raw["node_features"]).float(), y=torch.from_numpy(raw["node_labels"]).long(),
                           **{f"{s}_mask": torch.from_numpy(raw[f"{s}_masks"][0]).bool() for s in ("train", "val", "test")})
    assert not (data.train_mask & data.val_mask).any() and not ((data.train_mask | data.val_mask) & data.test_mask).any()
    index = lambda s: torch.nonzero(getattr(data, f"{s}_mask")).flatten()
    rs._CACHE[name] = {"x": data.x, "edges": torch.from_numpy(edges).long(), "data": data, "classes": int(data.y.max()) + 1,
                       "train": (index("train"), data.y[index("train")]), "val": (index("val"), data.y[index("val")])}
    return rs._CACHE[name]


class Low(dict):
    """Chameleon 50%; Roman-Empire: the lowest whole percentage at which a spanning forest fits."""

    def __missing__(self, name):
        import math
        import pilot_compare as pilot
        from joint_gnn_search.sparsification.edges import retained_edge_count

        d = load(name)
        n, m = len(d["x"]), len(d["edges"])
        need = n - pilot.components(d["edges"].numpy(), n)
        percent = math.floor(100 * need / m)
        while retained_edge_count(m, percent / 100) < need:
            percent += 1
        self[name] = percent / 100
        return self[name]


rs.LOW = Low(Chameleon=0.5)
rs.load = load


def prune(name, rule, retention, seed, teacher=None):
    """The locked trained-forest rule; every other rule is the revision study's own."""
    if rule != RULES[0]:
        return _prune(name, rule, retention, seed)
    import numpy as np
    import torch
    import pilot_compare as pilot
    from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index

    d = load(name)
    edges, n = d["edges"], len(d["x"])
    array, keep = edges.numpy(), retained_edge_count(len(edges), retention)
    full = symmetric_edge_index(edges, n)
    model, _, _ = rs.train(name, rs.spec_of(teacher["spec"]), full, seed + 1000, teacher["rate"], teacher["decay"], 200, 50)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(d["x"], full), 1)
    score = (p[edges[:, 0]] * p[edges[:, 1]]).sum(1).double().numpy() + 1e-9 * np.random.default_rng(seed).random(len(edges))
    order = score.copy()
    order[pilot.forest(array, score, n)] = np.inf
    chosen = np.sort(np.argsort(-order, kind="stable")[:keep])
    extra = int(pilot.components(array[chosen], n) - pilot.components(array, n))
    return symmetric_edge_index(edges[torch.from_numpy(chosen)], n), None, keep, extra


def confirm(task):
    name, rule, seed, best, teacher, smoke = task
    os.chdir(rs.ROOT)
    import torch

    torch.set_num_threads(1)
    started = time.time()
    rs.prune = lambda *a: prune(*a, teacher=teacher)
    row = rs.final_fit(name, rule, seed, best, rule, rs.LOW[name], smoke, "confirmation")[0]
    return {"dataset": name, "seed": seed, "seconds": time.time() - started, **row}


def run(names, seeds, workers, output, confirm_output, smoke):
    """Baselines and forests, then the confirmation, then the searches."""
    everything = rs.declared
    for part in ("models", "searches"):
        rs.declared = lambda n, s: ((d, [t for t in g if (t[0] == "search") == (part == "searches")]) for d, g in everything(n, s))
        if part == "searches":
            tuned = {(r["dataset"], r["method"]): r["best"] for r in map(json.loads, output.open()) if r["kind"] == "tuning"}
            done = {(r["dataset"], r["method"], r["seed"]) for r in map(json.loads, confirm_output.open())} if confirm_output.exists() else set()
            tasks = [(d, q, s, tuned[d, "random_forest"], tuned[d, "full_gcn"], smoke) for d in names for s in seeds for q in RULES if (d, q, s) not in done]
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, confirm_output.open("a") as f:
                for i, future in enumerate(as_completed([pool.submit(confirm, t) for t in tasks]), 1):
                    f.write(json.dumps(future.result()) + "\n")
                    f.flush()
                    print(f"confirmation {i}/{len(tasks)}", flush=True)
        rs.execute(names, seeds, workers, output, smoke)


def analyze_confirmation():
    import statistics as st

    rows = [json.loads(line) for line in CONFIRM.open()]
    table = {}
    for r in rows:
        assert r["test_reads"] == 1 and r["seed"] not in table.setdefault((r["dataset"], r["method"]), {})
        table[r["dataset"], r["method"]][r["seed"]] = r["test"]["accuracy"]
    if sorted(table) != sorted((d, q) for d in FILES for q in RULES) or any(sorted(v) != list(rs.SEEDS) for v in table.values()):
        raise SystemExit("The confirmation is not finished; no score shown")
    for d in FILES:
        assert len({r["edges"] for r in rows if r["dataset"] == d}) == 1
    values = lambda k: [table[k][s] for s in rs.SEEDS]
    tests = [{"dataset": d, "other": q, **rs.compare(values((d, RULES[0])), values((d, q)))} for d in FILES for q in RULES[1:]]
    for t, p in zip(tests, rs.holm([t["p"] for t in tests])):
        t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
    means = [{"dataset": d, "method": q, "retention": rs.LOW[d], "mean": st.mean(values((d, q))), "sd": st.stdev(values((d, q))),
              "extra_components": st.mean(r["extra_components"] for r in rows if (r["dataset"], r["method"]) == (d, q))} for d, q in table]
    CONFIRM.with_name("analysis_confirmation.json").write_text(json.dumps({"means": means, "tests": tests}, indent=1))
    for row in means + tests:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", choices=tuple(FILES))
    mode.add_argument("--confirm", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=tuple(FILES), default=list(FILES))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    smoke = args.smoke.resolve() if args.smoke else None
    os.chdir(rs.ROOT)
    if args.confirm:
        return analyze_confirmation()
    if args.analyze:
        return rs.analyze(args.analyze, rs.OUTPUT, rs.SEEDS, rs.OUTPUT.with_name("official_ugs"))
    run(args.datasets, (9901,) if smoke else rs.SEEDS, args.workers, smoke or rs.OUTPUT, smoke.with_name("confirm_" + smoke.name) if smoke else CONFIRM, bool(smoke))


if __name__ == "__main__":
    main()
