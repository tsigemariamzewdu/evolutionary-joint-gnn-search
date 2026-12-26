"""Locked final test of the teacher forest. Rules: docs/FINAL_SKELETON_TEST_PROTOCOL.md

    --rehearse   development seeds, holdout nodes only; test labels are never read
    --run        final seeds; refuses without an approval file for this exact protocol
    --analyze    refuses until every declared run exists

During --run only progress is printed. Scores stay unread until --analyze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import pilot_compare as compare
import pilot_sparsifiers as pilot

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/FINAL_SKELETON_TEST_PROTOCOL.md"
APPROVAL = ROOT / "results/journal_revision/final_skeleton_test/APPROVAL.json"
OUTPUT = ROOT / "results/journal_revision/final_skeleton_test/outcomes.jsonl"

# Chosen on validation accuracy by scripts/pilot_sparsifiers.py.
SETTINGS = {
    "Cora": (0.50, {"width": 512, "layers": 2, "dropout": 0.8, "lr": 0.01, "wd": 0.0005}),
    "CiteSeer": (0.65, {"width": 512, "layers": 2, "dropout": 0.5, "lr": 0.01, "wd": 0.0005}),
    "PubMed": (0.50, {"width": 512, "layers": 2, "dropout": 0.8, "lr": 0.001, "wd": 0.0005}),
}
METHOD = "teacher_forest+teacher"
COMPARATORS = ("random", "degree", "random_forest+random", "cosine_forest+cosine")
CONTEXT = ("full",)
RULES = (METHOD, *COMPARATORS, *CONTEXT)
FINAL_SEEDS = tuple(range(4101, 4116))
REHEARSAL_SEEDS = (11,)


def tasks(seeds, final):
    return [(d, r, s, final) for d in SETTINGS for s in seeds for r in RULES]


def test_labels(name):
    data, _ = pilot.LOADERS[name](pilot.DatasetConfig(name=name))
    return data.y, data.test_mask


def job(task):
    name, rule, seed, final = task
    torch.set_num_threads(2)
    started = time.time()
    retention, config = SETTINGS[name]
    kept, sampler, extra = compare.select_edges(name, config, rule, retention, seed)
    result = pilot.fit(name, kept, config, seed, sampler, keep_prediction=True)
    prediction = result.pop("prediction")
    row = {"dataset": name, "rule": rule, "retention": retention, "seed": seed, **result,
           "edges": len(kept), "extra_components": extra}
    if final:  # the only place test labels are read: once, after training is over
        y, mask = test_labels(name)
        row["test"] = 100 * float((prediction[mask] == y[mask]).float().mean())
        row["test_metric_evaluations"] = 1
    row["seconds"] = time.time() - started
    return row


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_approval():
    if not APPROVAL.exists():
        raise SystemExit("LOCKED: no approval file. Tsige has not approved the final test.")
    approval = json.loads(APPROVAL.read_text())
    if not approval.get("approved_by") or approval.get("protocol_sha256") != digest(PROTOCOL):
        raise SystemExit("LOCKED: the approval does not match this protocol.")
    changed = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts", "src", "docs", "configs"],
        capture_output=True, text=True, check=True).stdout.strip()
    if changed:
        raise SystemExit("LOCKED: uncommitted changes:\n" + changed)


def execute(jobs, workers, output):
    done = set()
    if output.exists():
        done = {(r["dataset"], r["rule"], r["seed"]) for r in map(json.loads, output.open())}
    jobs = [j for j in jobs if j[:3] not in done]
    output.parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    started = time.time()
    with ProcessPoolExecutor(workers, mp_context=context) as pool, output.open("a") as f:
        for i, future in enumerate(as_completed([pool.submit(job, j) for j in jobs]), 1):
            row = future.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{i}/{len(jobs)} {row['dataset']} {row['rule']} seed {row['seed']} "
                  f"{row['seconds']:.0f}s; elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def analyze(rows, seeds, metric="test"):
    """Paired tests with one Holm family over all datasets and comparators."""
    from scipy.stats import rankdata, wilcoxon

    table = {}
    for r in rows:
        key = (r["dataset"], r["rule"], r["seed"])
        assert key not in table, key
        table[key] = r
    expected = {(d, r, s) for d in SETTINGS for r in RULES for s in seeds}
    if set(table) != expected:
        raise SystemExit(f"INCOMPLETE: {len(expected - set(table))} declared runs missing")
    values = lambda d, r: np.array([table[d, r, s][metric] for s in seeds])
    for d in SETTINGS:
        assert len({table[d, r, s]["edges"] for r in (METHOD, *COMPARATORS) for s in seeds}) == 1
        assert all(table[d, METHOD, s]["extra_components"] == 0 for s in seeds)
    tests = []
    for d in SETTINGS:
        for c in COMPARATORS:
            diff = np.round(values(d, METHOD) - values(d, c), 9)
            p = 1.0 if not diff.any() else float(
                wilcoxon(diff, zero_method="pratt", alternative="two-sided", method="auto").pvalue)
            nonzero = diff[diff != 0]
            rank = rankdata(abs(nonzero))
            boot = np.random.default_rng(0).choice(diff, (10000, len(diff))).mean(1)
            tests.append({"dataset": d, "comparator": c, "p": p, "mean_difference": diff.mean(),
                          "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                          "rank_biserial": float((rank * np.sign(nonzero)).sum() / rank.sum()) if len(nonzero) else 0.0})
    last = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        last = max(last, min(1.0, (len(tests) - i) * t["p"]))
        t["holm_p"] = last
        t["outcome"] = "tie" if last >= 0.05 else ("win" if t["mean_difference"] > 0 else "loss")
    summary = {d: {r: {"mean": values(d, r).mean(), "sd": values(d, r).std(ddof=1),
                       "extra_components": float(np.mean([table[d, r, s]["extra_components"] for s in seeds]))}
                   for r in RULES} for d in SETTINGS}
    return {"metric": metric, "runs": len(seeds), "summary": summary, "tests": tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("rehearse", "run", "analyze"):
        mode.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, help="rehearsal output only")
    args = parser.parse_args()
    if args.output is not None:
        args.output = args.output.resolve()
    os.chdir(ROOT)  # dataset paths are relative; elsewhere PyG would download new copies
    if args.rehearse:
        if args.output is None or args.output == OUTPUT:
            parser.error("--rehearse needs its own --output")
        execute(tasks(REHEARSAL_SEEDS, False), args.workers, args.output)
        return
    check_approval()
    if args.run:
        execute(tasks(FINAL_SEEDS, True), args.workers, OUTPUT)
        return
    result = analyze([json.loads(line) for line in OUTPUT.open()], FINAL_SEEDS)
    OUTPUT.with_name("analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
