"""Flickr baselines with the budget of the Flickr search. Rules: docs/FLICKR_EQUAL_TUNING_PROTOCOL.md

Reuses scripts/revision_study.py unchanged.   --smoke OUT | --run [--workers N] | --analyze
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

METHODS = ("full_gcn", "full_gat", "full_sage", "random", "dropedge")
SEEDS = tuple(range(3101, 3116))
rs.BUDGET, CHUNK = 40, 5  # trials are independent, so eight groups of five give the same result as one loop
_configurations = rs.configurations
OUTPUT = rs.ROOT / "results/journal_revision/flickr_equal_tuning/outcomes.jsonl"
OURS = Path.home() / "assignments/flickr-corrected-run/results/phase2_revision"


def work(task):
    method, seed, best, smoke = task  # best is a group number while tuning
    os.chdir(rs.ROOT)
    import torch
    from joint_gnn_search.experiments.phase2_revision import _dataset

    assert _dataset("Flickr")[0].normalize_features is False
    torch.set_num_threads(1)
    started = time.time()
    if isinstance(best, int):
        rs.configurations = lambda operator, name: _configurations(operator, name)[best * CHUNK:(best + 1) * CHUNK]
        return {"kind": "group", "method": method, "group": best, "seed": seed, "trials": rs.tune("Flickr", method, smoke)[0]["trials"], "seconds": time.time() - started}
    rows = rs.final_fit("Flickr", method, seed, best, rs.BASELINES[method][1], rs.RETENTION, smoke)
    return {"dataset": "Flickr", "method": method, "seed": seed, "seconds": time.time() - started, **rows[0]}


def run(output, seeds, workers, smoke):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in output.open()] if output.exists() else []
    best = {r["method"]: r["best"] for r in rows if r["kind"] == "tuning"}
    done = {(r["method"], r["seed"]) for r in rows if r["kind"] == "baseline"}
    groups = {m: {r["group"]: r["trials"] for r in rows if r["kind"] == "group" and r["method"] == m} for m in METHODS}
    many = 2 if smoke else rs.BUDGET // CHUNK
    started, count, total = time.time(), len(rows), len(METHODS) * (many + 1 + len(seeds))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, output.open("a") as f:
        waiting = {pool.submit(work, (m, rs.TUNING_SEED, g, smoke)) for m in METHODS if m not in best for g in range(many) if g not in groups[m]}
        waiting |= {pool.submit(work, (m, s, best[m], smoke)) for m in best for s in seeds if (m, s) not in done}
        while waiting:
            future = next(as_completed(waiting))
            waiting.remove(future)
            r = future.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            count += 1
            print(f"Flickr {count}/{total} {r['kind']} {r['method']} seed {r['seed']} {r['seconds']:.0f}s; elapsed {(time.time() - started) / 60:.1f} min", flush=True)
            if r["kind"] == "group":
                m = r["method"]
                groups[m][r["group"]] = r["trials"]
                if len(groups[m]) == many:
                    trials = [t for g in range(many) for t in groups[m][g]]
                    assert smoke or len(trials) == rs.BUDGET
                    best[m] = max(trials, key=lambda t: (t["validation"], -t["loss"]))
                    f.write(json.dumps({"kind": "tuning", "method": m, "seed": rs.TUNING_SEED, "best": best[m]}) + "\n")
                    f.flush()
                    count += 1
                    waiting |= {pool.submit(work, (m, s, best[m], smoke)) for s in seeds}


def analyze():
    rows = [json.loads(line) for line in OUTPUT.open()]
    table = {m: {} for m in METHODS}
    for r in rows:
        if r["kind"] == "baseline":
            assert r["test_reads"] == 1 and r["seed"] not in table[r["method"]]
            table[r["method"]][r["seed"]] = r
    if any(sorted(v) != list(SEEDS) for v in table.values()):
        raise SystemExit("Not finished; no score shown")
    ours = {}
    for path in OURS.glob("flickr_full_repaired_joint_ga_r0.7_*/seed_*.json"):
        r = json.loads(path.read_text())
        if "locked_test_metrics" in r:
            assert r["final_seed"] not in ours and r["search"]["evaluations_completed"] == 40 and r["retention_ratio"] == 0.7
            ours[r["final_seed"]] = 100 * r["locked_test_metrics"]["accuracy"]
    assert sorted(ours) == list(SEEDS)
    mine = [ours[s] for s in SEEDS]
    value = lambda m: [table[m][s]["test"]["accuracy"] for s in SEEDS]
    tests = [{"other": m, **rs.compare(mine, value(m))} for m in METHODS]
    for t, p in zip(tests, rs.holm([t["p"] for t in tests])):
        t["holm_p"], t["outcome"] = p, "tie" if p >= 0.05 else "win" if t["difference"] > 0 else "loss"
    means = [{"method": "ours", "mean": st.mean(mine), "sd": st.stdev(mine)}]
    means += [{"method": m, "mean": st.mean(value(m)), "sd": st.stdev(value(m)), "macs": st.mean(r["total_macs"] for r in table[m].values()),
               "extra_components": st.mean(r["extra_components"] for r in table[m].values())} for m in METHODS]
    best = {r["method"]: {k: r["best"][k] for k in ("spec", "rate", "decay")} for r in rows if r["kind"] == "tuning"}
    OUTPUT.with_name("analysis.json").write_text(json.dumps({"seeds": list(SEEDS), "trials": rs.BUDGET, "means": means, "tests": tests, "best": best}, indent=1))
    for m in means:
        print(f"{m['method']:12}{m['mean']:6.2f} +- {m['sd']:.2f}")
    for t in tests:
        print(f"ours vs {t['other']:12}{t['difference']:+.2f} [{t['low']:+.2f}, {t['high']:+.2f}] Holm p={t['holm_p']:.4f} {t['outcome']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    a = parser.parse_args()
    if a.analyze:
        analyze()
    else:
        run(a.smoke or OUTPUT, (9001,) if a.smoke else SEEDS, a.workers, bool(a.smoke))
