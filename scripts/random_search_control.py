"""Random search with the budget of the evolutionary search. Rules: docs/RANDOM_SEARCH_CONTROL_PROTOCOL.md

    --smoke OUT | --run | --analyze D   (--analyze refuses if any declared run is missing)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import revision_study as rs

OUTPUT = rs.ROOT / "results/journal_revision/random_search/outcomes.jsonl"
JOINT = "full_repaired_joint"
RULES = ("accuracy_first_300", "knee_300", "compromise_300", "compromise_40")


def work(task):
    name, seed, smoke = task
    os.chdir(rs.ROOT)
    import torch
    from joint_gnn_search.search import revision_guide

    torch.set_num_threads(1)
    evolve = getattr(revision_guide, "_evolve", revision_guide.revision_pareto_search)
    revision_guide._evolve = evolve
    revision_guide.revision_pareto_search = lambda **k: evolve(**{**k, "population_size": k["budget"]})
    started = time.time()
    rows = rs.search(name, JOINT, seed, smoke)
    revision_guide.revision_pareto_search = evolve
    return [{"dataset": name, "seed": seed, "seconds": time.time() - started, **r, "kind": "random_search"} for r in rows]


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
                print(f"{name} {i}/{len(tasks)} random search seed {rows[0]['seed']} {rows[0]['seconds']:.0f}s; "
                      f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def hypervolume(points):
    """Dominated area up to (1, 1) for points (error, cost share), both minimized."""
    area, best = 0.0, 1.0
    for error, cost in sorted(points, key=lambda p: (p[1], p[0])):
        if error < best and cost < 1:
            area += (best - error) * (1 - cost)
            best = error
    return area


def ceiling(name):
    from joint_gnn_search.models.architecture import ArchitectureSpec, revision_guide_macs
    from joint_gnn_search.sparsification.edges import retained_edge_count

    d = rs.load(name)
    return revision_guide_macs(ArchitectureSpec(("gcn", "gcn"), 64, 0.5, False), len(d["x"]), retained_edge_count(len(d["edges"]), rs.RETENTION))


def analyze(name, evolved=rs.OUTPUT, drawn=OUTPUT, seeds=rs.SEEDS):
    import statistics as st

    sides = {}
    for side, path, kind in (("evolution", evolved, "search"), ("random", drawn, "random_search")):
        cells = {}
        for r in map(json.loads, path.open()) if path.exists() else ():
            if r["dataset"] == name and r["kind"] == kind and r["method"].startswith(JOINT + ":"):
                cell = cells.setdefault(r["method"].split(":")[1], {})
                assert r["test_reads"] == 1 and r["seed"] not in cell
                cell[r["seed"]] = r
        if any(sorted(cells.get(q, {})) != sorted(seeds) for q in RULES):
            raise SystemExit(f"{name}: {side} search is not finished; no score shown")
        sides[side] = cells
    top = ceiling(name)
    logs = {side: [[(1 - a, macs / top) for a, macs, _ in c[RULES[0]][s]["evaluations"]] for s in seeds] for side, c in sides.items()}
    for a, b in zip(*logs.values()):
        assert len(a) == len(b) == rs.BUDGET and a[:10] == b[:10]
    volume = {side: [hypervolume(p) for p in runs] for side, runs in logs.items()}
    accuracy = {side: {q: [c[q][s]["test"]["accuracy"] for s in seeds] for q in RULES} for side, c in sides.items()}
    tests = [{"measure": "test accuracy", **rs.compare(accuracy["evolution"][RULES[0]], accuracy["random"][RULES[0]])},
             {"measure": "validation hypervolume", **rs.compare(volume["evolution"], volume["random"])}]
    for t, p in zip(tests, rs.holm([t["p"] for t in tests])):
        t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
    steps = list(range(10, rs.BUDGET + 1, 10))
    result = {"dataset": name, "seeds": list(seeds), "tests": tests,
              "test_accuracy": {side: {q: [st.mean(v), st.stdev(v)] for q, v in a.items()} for side, a in accuracy.items()},
              "hypervolume": {side: [st.mean(v), st.stdev(v)] for side, v in volume.items()},
              "best_validation": {side: [st.mean(v), st.stdev(v)] for side, runs in logs.items() for v in [[100 * (1 - min(e for e, _ in p)) for p in runs]]},
              "curves": {"candidates": steps, **{f"{side} {what}": [st.mean(f(p[:k]) for p in runs) for k in steps] for side, runs in logs.items()
                         for what, f in (("best validation", lambda p: 100 * (1 - min(e for e, _ in p))), ("hypervolume", hypervolume))}}}
    drawn.with_name(f"analysis_{name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", choices=rs.DATASETS)
    parser.add_argument("--datasets", nargs="+", choices=rs.DATASETS, default=list(rs.DATASETS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    smoke = args.smoke.resolve() if args.smoke else None
    os.chdir(rs.ROOT)
    if args.analyze:
        return analyze(args.analyze)
    run(args.datasets, (9901,) if smoke else rs.SEEDS, args.workers, smoke or OUTPUT, bool(smoke))


if __name__ == "__main__":
    main()
