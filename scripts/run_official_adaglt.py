"""Run the official AdaGLT code (GCN, edge pruning) on CPU with a modern Python stack.

COMPATIBILITY PORT. The official files are imported unmodified. This wrapper supplies a CPU
``torch_scatter.scatter_add``, the data folder, the seed, and JSON output. The README settings are
kept, except that the target sparsity is 30% (the official tolerance is +-2 points), so
that about 70% of the edges remain, as for the other methods.

The official code scores the test set every epoch. While the edge masks are learned, the test
index is empty. In the final training its value is kept only at the best validation epoch.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

COMMON = {
    "device": "cpu", "lr": 0.01, "weight_decay": 5e-4, "retain_epoch": 300, "spar_adj": True, "spar_wei": False,
    "target_adj_spar": 30, "target_wei_spar": 93, "continuous": False, "num_layers": 2, "use_bn": False, "use_res": False,
    "e2": 1e-3, "task_type": "semi",
}
SETTINGS = {  # official README commands for the two-layer GCN
    "cora": {"embedding_dim": [1433, 512, 7], "coef": 0.005, "e1": 5e-5, "total_epoch": 400, "pretrain_epoch": 0},
    "citeseer": {"embedding_dim": [3703, 512, 6], "coef": 0.01, "e1": 9e-5, "total_epoch": 600, "pretrain_epoch": 200},
}


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    size = list(src.shape)
    size[dim] = int(index.max()) + 1 if dim_size is None else dim_size
    return (torch.zeros(size, dtype=src.dtype) if out is None else out).scatter_add_(dim, index, src)


class Scorer:
    """The official per-epoch order is validation, test, train."""

    def __init__(self):
        self.calls = []

    def __call__(self, actual, predicted, average):
        value = float(f1_score(actual, predicted, average=average)) if len(actual) else float("nan")
        self.calls.append(value)
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="folder with the ind.* Planetoid files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(SETTINGS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke-epochs", type=int, default=0, help="shorter runs that never read the test set")
    options = parser.parse_args()
    output, data = options.output.resolve(), str(options.data.resolve())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(options.threads)
    shim = types.ModuleType("torch_scatter")
    shim.scatter_add = scatter_add
    sys.modules["torch_scatter"] = shim
    os.environ.setdefault("MPLBACKEND", "Agg")
    root = options.official_root.resolve()
    sys.path.insert(0, str(root / "Ada_gcn"))
    sys.argv = sys.argv[:1]
    import main as official

    original, reading_test = official.utils.load_citation, False

    def load(name, task_type="semi"):
        adj, x, labels, train, val, test, degree, kind = original(name, data_path=data, task_type=task_type)
        if not reading_test:
            labels = labels.clone()
            labels[test] = -1
            test = test[:0]
        return adj, x, labels, train, val, test, degree, kind

    scorer = Scorer()
    official.utils.load_citation, official.f1_score = load, scorer
    args = {**COMMON, **SETTINGS[options.dataset], "dataset": options.dataset, "seed": options.seed}
    if options.smoke_epochs:
        args.update(total_epoch=args["pretrain_epoch"] + options.smoke_epochs, retain_epoch=options.smoke_epochs)
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout.strip()
    result = {"implementation": "official AdaGLT, CPU compatibility port", "official_commit": git("rev-parse", "HEAD"),
              "official_files_modified": git("status", "--short", "--untracked-files=no").splitlines(), "arguments": args,
              "torch": torch.__version__, "threads": options.threads}
    started = time.time()
    official.utils.fix_seed(options.seed)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        edges, weights = official.run_get_mask(args) or (None, None)
    kept = [float(line.split("AS:[")[1].split("%")[0]) for line in log.getvalue().splitlines() if "AS:[" in line]
    result.update(search_validation=100 * max(scorer.calls[::3]), sparsity_range=[min(kept), max(kept)], mask_seconds=time.time() - started)
    if edges is None:
        result.update(status="no mask within the target interval", test_reads=0)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            adjacency = load(options.dataset)[0].to_dense()
        loops = int((adjacency.diagonal() != 0).sum())
        total = int((adjacency != 0).sum())
        scorer.calls.clear()
        reading_test = not options.smoke_epochs
        with contextlib.redirect_stdout(io.StringIO()):  # the official code prints its test score every epoch
            official.run_fix_mask(args, edges, weights)
        validation, test = scorer.calls[::3], scorer.calls[1::3]
        best = int(np.argmax(validation))
        union = torch.stack([m != 0 for m in edges]).any(0)
        result.update(
            status="completed", validation=100 * validation[best], best_epoch=best, test_reads=int(reading_test),
            test_accuracy=100 * test[best] if reading_test else None,
            kept_percent_with_self_loops=[100 * float((m != 0).sum()) / total for m in edges],
            kept_percent_without_self_loops=[100 * (float((m != 0).sum()) - float((m.diagonal() != 0).sum())) / (total - loops) for m in edges],
            undirected_edges_used=int(torch.triu(union | union.t(), 1).sum()), undirected_edges=(total - loops) // 2)
    result["seconds"] = time.time() - started
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(options.dataset, options.seed, result["status"], f"{result['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
