"""Trained forest against official UGS at a matched edge budget. Rules: docs/UGS_FOREST_TEST_PROTOCOL.md

UGS needs scikit-learn and the forest needs PyG, which live in two environments, so there are two stages:
    --stage ugs     official UGS (edge-list port); saves the pruned edges of each run
    --stage ours    trained forest, and the edges chosen by UGS inside the same GCN as the forest
    --stage analyze only when every declared run exists
    --rehearse      development seed, labelled nodes outside every public split, test labels never read
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/journal_revision/ugs_forest_test"
OFFICIAL = Path(os.environ.get("UGS_ROOT", ROOT.parent / "external/ugs-official"))
SEEDS = tuple(range(6101, 6116))
REHEARSAL = (11,)
# Edges kept by the forest, and UGS rounds of 5% each. UGS always keeps slightly more edges than the forest.
DESIGN = {"Cora": (0.50, 13), "CiteSeer": (0.65, 8), "PubMed": (0.50, 13)}
WEIGHTS = {"edges_only": 0.0, "official": 0.2}  # share of the model weights pruned per round; 0.2 is the official value


def run_ugs(task):
    name, variant, seed, rehearse, folder, epochs, rounds = task
    target = folder / f"{name.lower()}_{variant}_{seed}"
    if target.with_suffix(".json").exists():
        return f"{target.name} already done"
    import run_official_ugs_cora as wrapper
    import run_ugs_sparse_port as port

    torch.set_num_threads(1)
    wrapper.install_compatibility()
    source = OFFICIAL.resolve() / "NodeClassification"
    sys.path.insert(0, str(source))
    os.chdir(source)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import main_pruning_imp as official
    import utils

    coo, original = {}, utils.sparse_mx_to_torch_sparse_tensor

    class Caught:  # keep the official loader, but catch the sparse matrix before it is made dense
        def __init__(self, matrix):
            coo["m"] = matrix.tocoo()

        def to_dense(self):
            return None

    utils.sparse_mx_to_torch_sparse_tensor = Caught
    _, features, labels, train, validation, test = utils.load_data(name.lower())
    utils.sparse_mx_to_torch_sparse_tensor = original
    adj = port.Edges(coo["m"].row, coo["m"].col, coo["m"].shape[0])
    test = [int(i) for i in test]
    used = {int(i) for part in (train, validation, test) for i in part}
    free = [i for i in range(len(labels)) if i not in used]
    reading = False

    def load(_):
        hidden = labels.clone()
        if not (reading and not rehearse):
            hidden[test] = -1
        return adj, features, hidden, train, validation, (free if rehearse else test) if reading else []

    trace = []

    def scorer(actual, predicted, average):
        if len(actual) == 0:
            return float("nan")
        if len(actual) == len(validation):
            trace.append(np.bincount(predicted, minlength=7).tolist())
        return float((actual == predicted).mean())  # equals micro F1 for one label per node

    assert len(validation) not in (len(test), len(free))
    official.load_data, official.f1_score = load, scorer
    official.net.net_gcn = port.EdgeListGCN
    official.pruning.add_trainable_mask_noise = port.noise_for(adj, exact=True)
    args = {"dataset": name.lower(), **port.SETTINGS[name.lower()], "pruning_percent_wei": WEIGHTS[variant], "pruning_percent_adj": 0.05,
            "total_epoch": epochs, "init_soft_mask_type": "all_one", "weight_dir": "", "rewind_soft_mask": False}
    started, rewind = time.time(), None
    for index in range(rounds):
        with contextlib.redirect_stdout(io.StringIO()):
            masks, rewind = official.run_get_mask(args, seed, index, rewind)
        rewind["adj_mask1_train"] = rewind["adj_mask2_fixed"] = masks["adj_mask"]
        for layer, key in ((0, "weight1_mask"), (1, "weight2_mask")):
            rewind[f"net_layer.{layer}.weight_mask_train"] = rewind[f"net_layer.{layer}.weight_mask_fixed"] = masks[key]
    reading = True
    trace.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        accuracy, scored, epoch, edges, weights = official.run_fix_mask(args, seed, rewind)
    # The official CiteSeer file lists 124 self-loops; every model adds its own, so they are not counted as edges.
    kept, loop = (masks["adj_mask"] != 0).numpy(), (adj.row == adj.col).numpy()
    kept &= ~loop
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target.with_suffix(".npz"), row=adj.row.numpy()[kept], col=adj.col.numpy()[kept])
    payload = {"dataset": name, "variant": variant, "seed": seed, "rounds": rounds, "directions_kept": int(kept.sum()), "directions": int((~loop).sum()),
               "edges_kept_percent": edges, "weights_kept_percent": weights, "validation": 100 * accuracy, "validation_histogram": trace[epoch],
               "holdout" if rehearse else "test": 100 * scored, "test_reads": 0 if rehearse else 1, "arguments": args, "seconds": time.time() - started}
    part = target.with_suffix(".part")
    part.write_text(json.dumps(payload) + "\n")
    part.rename(target.with_suffix(".json"))
    return f"{target.name} {payload['seconds']:.0f}s"


class Directed(torch.autograd.Function):
    """Propagation when an edge may be kept in one direction only, as UGS allows."""

    @staticmethod
    def forward(ctx, matrix, h):
        ctx.matrix = matrix
        return matrix[0] @ h

    @staticmethod
    def backward(ctx, gradient):
        return None, ctx.matrix[1] @ gradient


def directed_matrix(row, col, n):
    """Self-loops and the degree normalization of the official UGS model; equals gcn_norm for symmetric edges."""
    row, col = (torch.cat([torch.from_numpy(v.astype(np.int64)), torch.arange(n)]) for v in (row, col))
    scale = torch.bincount(row, minlength=n).float().pow(-0.5)
    value = scale[row] * scale[col]
    build = lambda a, b: torch.sparse_coo_tensor(torch.stack([a, b]), value, (n, n)).coalesce().to_sparse_csr()
    return build(col, row), build(row, col)


def run_ours(task):
    name, seed, rehearse, folder = task
    target = folder / f"{name.lower()}_ours_{seed}.json"
    if target.exists():
        return f"{target.stem} already done"
    os.chdir(ROOT)
    import final_skeleton_test as final
    import pilot_compare as compare
    import pilot_sparsifiers as pilot

    torch.set_num_threads(1)
    started = time.time()
    config, retention = final.SETTINGS[name][1], DESIGN[name][0]
    x, edges, *_ = pilot.load(name)
    n = len(x)
    kept, _, extra = compare.select_edges(name, config, "teacher_forest+teacher", retention, seed)
    fits = {"forest": pilot.fit(name, kept, config, seed, keep_prediction=True)}
    counts = {"forest": 2 * len(kept)}
    pieces = {"forest": extra}
    ugs = np.load(folder / f"{name.lower()}_edges_only_{seed}.npz")
    a, b = np.minimum(ugs["row"], ugs["col"]), np.maximum(ugs["row"], ugs["col"])
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    assert set(map(tuple, pairs.tolist())) <= {(min(p), max(p)) for p in edges.tolist()}  # same graph, same node order
    plain = pilot.propagation, pilot.Propagate
    pilot.propagation, pilot.Propagate = (lambda e, size: directed_matrix(ugs["row"], ugs["col"], n)), Directed
    try:
        fits["ugs_edges"] = pilot.fit(name, None, config, seed, keep_prediction=True)
    finally:
        pilot.propagation, pilot.Propagate = plain
    counts["ugs_edges"] = len(ugs["row"])
    pieces["ugs_edges"] = int(compare.components(pairs, n) - compare.components(edges.numpy(), n))
    if not rehearse:  # test labels are read here only, after both models are final
        y, mask = final.test_labels(name)
    rows = []
    for method, fit in fits.items():
        prediction = fit.pop("prediction")
        rows.append({"dataset": name, "method": method, "seed": seed, "directions_kept": counts[method], "extra_components": pieces[method], **fit,
                     **({} if rehearse else {"test": 100 * float((prediction[mask] == y[mask]).float().mean())}), "test_reads": 0 if rehearse else 1})
    part = target.with_suffix(".part")
    part.write_text(json.dumps({"rows": rows, "seconds": time.time() - started}) + "\n")
    part.rename(target)
    return f"{target.stem} {time.time() - started:.0f}s"


def collect(folder, names, seeds, metric):
    table = {}
    for name in names:
        for seed in seeds:
            files = [folder / f"{name.lower()}_{k}_{seed}.json" for k in ("edges_only", "official", "ours")]
            if not all(f.exists() for f in files):
                raise SystemExit(f"NOT FINISHED: {name} seed {seed}; no score shown")
            *ugs, ours = [json.loads(f.read_text()) for f in files]
            for r in [*({**u, "method": u["variant"]} for u in ugs), *ours["rows"]]:
                table[name, r["method"], seed] = r
            assert table[name, "forest", seed]["directions_kept"] <= table[name, "edges_only", seed]["directions_kept"]
            assert table[name, "forest", seed]["extra_components"] == 0
    return table


def analyze(folder, names, seeds, metric="test"):
    import revision_study as rs
    import statistics as st

    table = collect(folder, names, seeds, metric)
    values = lambda d, m: [table[d, m, s][metric] for s in seeds]
    tests = [{"dataset": d, "ours": "forest", "other": m, **rs.compare(values(d, "forest"), values(d, m))}
             for d in names for m in ("edges_only", "official", "ugs_edges")]
    for t, q in zip(tests, rs.holm([t["p"] for t in tests])):
        t["holm_p"], t["outcome"] = q, "tie" if q >= 0.05 else ("win" if t["difference"] > 0 else "loss")
    means = [{"dataset": d, "method": m, "mean": st.mean(values(d, m)), "sd": st.stdev(values(d, m)) if len(seeds) > 1 else None,
              "directions_kept": st.mean(table[d, m, s]["directions_kept"] for s in seeds)} for d in names for m in ("forest", "edges_only", "official", "ugs_edges")]
    return {"metric": metric, "seeds": list(seeds), "means": means, "tests": tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("ugs", "ours", "analyze"), required=True)
    parser.add_argument("--rehearse", type=Path, metavar="FOLDER")
    parser.add_argument("--datasets", nargs="+", choices=list(DESIGN), default=list(DESIGN))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=200, help="rehearsal only")
    parser.add_argument("--rounds", type=int, help="rehearsal only")
    args = parser.parse_args()
    assert args.rehearse or (args.epochs == 200 and args.rounds is None)
    folder, seeds = (args.rehearse.resolve(), REHEARSAL) if args.rehearse else (OUTPUT, SEEDS)
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "analyze":
        result = analyze(folder, args.datasets, seeds)
        (folder / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")
        return print(json.dumps(result, indent=1))
    if args.stage == "ugs":
        tasks, job = [(d, v, s, bool(args.rehearse), folder, args.epochs, args.rounds or DESIGN[d][1]) for d in args.datasets for v in WEIGHTS for s in seeds], run_ugs
    else:
        tasks, job = [(d, s, bool(args.rehearse), folder) for d in args.datasets for s in seeds], run_ours
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(job, t) for t in tasks]):
            print(time.strftime("%H:%M"), future.result(), flush=True)


if __name__ == "__main__":
    main()
