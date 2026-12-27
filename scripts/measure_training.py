"""Training and search time on an idle machine. Rules: docs/TRAINING_TIME_PROTOCOL.md

--run OUT.jsonl   every declared measurement, one after another, each in its own process
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/journal_revision"
METHODS = ("full_gcn", "full_gat", "full_sage", "random", "dropedge", "ours")
EVALUATIONS = {"Cora": 40, "CiteSeer": 40, "PubMed": 10}
SEEDS = {"Cora": (5101, 5102, 5103), "CiteSeer": (5101, 5102, 5103), "PubMed": (5101, 5102, 5103), "Flickr": (3101,)}


def jobs():
    for name, seeds in SEEDS.items():
        for method in METHODS:
            yield from (("train", name, method, s) for s in seeds)
            if name in EVALUATIONS:
                yield "select", name, method, 9001
    for name in EVALUATIONS:
        yield "ugs", name, "ugs", 9001


def chosen(name, method, seed):
    """Selected setting of a finished study: (spec, rate, decay)."""
    if method == "ours" and name == "Flickr":
        folder = Path.home() / "assignments/flickr-corrected-run/results/phase2_revision"
        for path in folder.glob("flickr_full_repaired_joint_ga_r0.7_*/seed_*.json"):
            r = json.loads(path.read_text())
            if "locked_test_metrics" in r and r["final_seed"] == seed:
                return r["selected_specification"]["architecture"], 0.01, 5e-4
    path = RESULTS / ("flickr_equal_tuning" if name == "Flickr" else "revision_study") / "outcomes.jsonl"
    for r in map(json.loads, path.open()):
        if name == "Flickr" or r["dataset"] == name:
            if method == "ours" and r["method"] == "full_repaired_joint:accuracy_first_300" and r["seed"] == seed:
                return r["spec"], 0.01, 5e-4
            if r["kind"] == "tuning" and r["method"] == method:
                return r["best"]["spec"], r["best"]["rate"], r["best"]["decay"]
    raise LookupError((name, method, seed))


def one(kind, name, method, seed):
    sys.path.insert(0, str(ROOT / "scripts"))
    os.chdir(ROOT)
    import torch
    import revision_study as rs

    torch.set_num_threads(1)
    rs.score = lambda *_: None  # the test set is never read here
    rs.load(name)
    out = {"kind": kind, "dataset": name, "method": method, "seed": seed}
    if kind == "train":
        payload, rate, decay = chosen(name, method, seed)
        rule = "cosine_forest" if method == "ours" else rs.BASELINES[method][1]
        edge_index, sampler, kept, _ = rs.prune(name, rule, rs.RETENTION, seed)
        started = time.perf_counter()
        rs.train(name, rs.spec_of(payload), edge_index, seed, rate, decay, 200, 50, sampler)
        out |= {"seconds": time.perf_counter() - started, "edges": kept, "spec": payload}
    else:
        rs.BUDGET = out["evaluations"] = EVALUATIONS[name]
        if method == "ours":
            out["seconds"] = rs.search(name, "full_repaired_joint", seed, False)[0]["search_seconds"]
        else:
            started = time.perf_counter()
            rs.tune(name, method, False)
            out["seconds"] = time.perf_counter() - started
    out["peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(json.dumps(out))


def run(output):
    done = {tuple(r[k] for k in ("kind", "dataset", "method", "seed")) for r in map(json.loads, output.open())} if output.exists() else set()
    output.parent.mkdir(parents=True, exist_ok=True)
    for job in jobs():
        if job in done:
            continue
        kind, name, method, seed = job
        if kind == "ugs":
            target = output.with_name(f"ugs_{name.lower()}_{os.getpid()}.json")
            subprocess.run([str(Path.home() / "assignments/external/ugs-venv/bin/python"), "-W", "ignore", "scripts/run_ugs_sparse_port.py", "--official-root",
                            str(Path.home() / "assignments/external/ugs-official"), "--dataset", name.lower(), "--seed", str(seed), "--rounds", "1", "--threads", "1",
                            "--output", str(target)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            line = json.dumps({"kind": kind, "dataset": name, "method": method, "seed": seed, "seconds": json.loads(target.read_text())["rounds"][0]["seconds"]})
        else:
            line = subprocess.run([sys.executable, "-W", "ignore", __file__, "--one", *map(str, job)], check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip().splitlines()[-1]
        with output.open("a") as f:
            f.write(line + "\n")
        print(line[:150], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--one", nargs=4)
    a = parser.parse_args()
    if a.one:
        one(*a.one[:3], int(a.one[3]))
    else:
        run(a.run)
