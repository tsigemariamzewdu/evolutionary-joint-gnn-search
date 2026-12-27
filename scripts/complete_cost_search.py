"""Repaired joint search that optimizes the complete cost. Rules: docs/COMPLETE_COST_SEARCH_PROTOCOL.md

Reuses scripts/revision_study.py unchanged.   --smoke OUT | --run [--datasets D ...] [--workers N] | --analyze D
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import revision_study as rs

OUTPUT = rs.ROOT / "results/journal_revision/complete_cost/outcomes.jsonl"
JOINT = "full_repaired_joint"
RULES = ("accuracy_first_300", "knee_300", "compromise_300", "compromise_40")


def complete_cost(spec, nodes, unique_edges, features, classes):
    from joint_gnn_search.models.architecture import architecture_macs

    attention = 0
    for i, operator in enumerate(spec.operators):
        if operator == "gat":
            attention += 2 * nodes * (classes if i == len(spec.operators) - 1 else spec.hidden_channels)
    return int(architecture_macs(spec, 2 * int(unique_edges), nodes, features, classes)["reported_total_macs"]) + attention


def work(task):
    name, seed, smoke = task
    os.chdir(rs.ROOT)
    import torch
    from joint_gnn_search.models import architecture

    torch.set_num_threads(1)
    d = rs.load(name)
    features, classes = d["x"].shape[1], d["classes"]
    architecture.revision_guide_macs = lambda spec, nodes, edges: complete_cost(spec, nodes, edges, features, classes)
    rs.total_macs = lambda _, spec, unique: complete_cost(spec, len(d["x"]), unique, features, classes)
    started = time.time()
    rows = rs.search(name, JOINT, seed, smoke)
    log = rows[0]["evaluations"]
    assert all(cost == total for _, cost, total in log)  # the objective is the complete cost
    return [{"dataset": name, "seed": seed, "seconds": time.time() - started, **r, "kind": "complete_cost"} for r in rows]


def run(names, seeds, workers, output, smoke):
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["seed"]) for r in map(json.loads, output.open())} if output.exists() else set()
    started = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, output.open("a") as f:
        for name in names:
            tasks = [(name, s, smoke) for s in seeds if (name, s) not in done]
            for i, future in enumerate(as_completed([pool.submit(work, t) for t in tasks]), 1):
                rows = future.result()
                f.write("".join(json.dumps(r) + "\n" for r in rows))
                f.flush()
                print(f"{name} {i}/{len(tasks)} complete-cost search seed {rows[0]['seed']} {rows[0]['seconds']:.0f}s; "
                      f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def analyze(name):
    cells, old = {}, {}
    for r in map(json.loads, OUTPUT.open()):
        if r["dataset"] == name:
            cell = cells.setdefault(r["method"].split(":")[1], {})
            assert r["test_reads"] == 1 and r["seed"] not in cell
            cell[r["seed"]] = r
    for r in map(json.loads, rs.OUTPUT.open()):
        if r["dataset"] == name and r["kind"] in ("baseline", "search"):
            old.setdefault(r["method"], {})[r["seed"]] = r
    if any(sorted(cells.get(q, {})) != list(rs.SEEDS) for q in RULES):
        raise SystemExit(f"{name}: not finished; no score shown")
    d = rs.load(name)
    accuracy = lambda c: [c[s]["test"]["accuracy"] for s in rs.SEEDS]
    cost = lambda c: [complete_cost(rs.spec_of(c[s]["spec"]), len(d["x"]), c[s]["edges"], d["x"].shape[1], d["classes"]) / 1e6 for s in rs.SEEDS]
    new, before = cells[RULES[0]], old[f"{JOINT}:{RULES[0]}"]
    assert all(abs(a - new[s]["total_macs"] / 1e6) < 1e-9 for a, s in zip(cost(new), rs.SEEDS))
    pairs = [("accuracy", "original formula", accuracy(new), accuracy(before)), ("complete cost", "original formula", cost(new), cost(before)),
             ("accuracy", "full_gcn", accuracy(new), accuracy(old["full_gcn"])), ("accuracy", "random", accuracy(new), accuracy(old["random"]))]
    tests = [{"measure": m, "other": o, **rs.compare(a, b)} for m, o, a, b in pairs]
    for t, p in zip(tests, rs.holm([t["p"] for t in tests])):
        better = t["difference"] < 0 if t["measure"] == "complete cost" else t["difference"] > 0
        t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if better else "loss"
    row = lambda label, c: {"method": label, "accuracy": [st.mean(accuracy(c)), st.stdev(accuracy(c))], "cost": [st.mean(cost(c)), st.stdev(cost(c))],
                            "extra_components": st.mean(c[s]["extra_components"] for s in rs.SEEDS)}
    table = [row(f"new:{q}", cells[q]) for q in RULES] + [row("original formula", before), row("full_gcn", old["full_gcn"]), row("random", old["random"])]
    operators = {}
    for label, c in (("new", new), ("original", before)):
        for s in rs.SEEDS:
            for o in c[s]["spec"]["operators"]:
                operators.setdefault(label, {}).setdefault(o, 0)
                operators[label][o] += 1
    result = {"dataset": name, "seeds": list(rs.SEEDS), "table": table, "tests": tests, "operators": operators}
    OUTPUT.with_name(f"analysis_{name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", choices=rs.DATASETS)
    parser.add_argument("--datasets", nargs="+", choices=rs.DATASETS, default=list(rs.DATASETS))
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        run(a.datasets, (9001,) if a.smoke else rs.SEEDS, a.workers, a.smoke or OUTPUT, bool(a.smoke))
