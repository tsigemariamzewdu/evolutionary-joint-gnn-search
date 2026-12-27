"""Official UGS with the adjacency matrix stored as an edge list. Rules: docs/UGS_SPARSE_PORT_PROTOCOL.md

The official training loops (main_pruning_imp.py) and pruning rules (pruning.py) are imported and run unmodified.
Only two things are replaced, because the originals hold every possible edge in memory:
  * net.net_gcn: the same two-layer model, with one mask value per existing edge direction;
  * pruning.add_trainable_mask_noise: the same random numbers, kept only where an edge exists.
Test labels are hidden until the last round, as in run_official_ugs_cora.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

import run_official_ugs_cora as wrapper

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {  # official README commands; Flickr has none and uses the PubMed command with its own sizes
    "cora": {**wrapper.SETTINGS["cora"], "s1": 1e-2, "s2": 1e-2},
    "citeseer": {**wrapper.SETTINGS["citeseer"], "s1": 1e-2, "s2": 1e-2},
    "pubmed": {"embedding_dim": [500, 512, 3], "lr": 0.01, "weight_decay": 5e-4, "s1": 1e-6, "s2": 1e-3},
    "flickr": {"embedding_dim": [500, 512, 7], "lr": 0.01, "weight_decay": 5e-4, "s1": 1e-6, "s2": 1e-3},
}


class Edges:
    """Existing edge directions in row-major order, with what is needed to multiply by the transposed matrix."""

    def __init__(self, row, col, n):
        order = np.lexsort((col, row))
        self.row, self.col = torch.from_numpy(row[order].astype(np.int64)), torch.from_numpy(col[order].astype(np.int64))
        self.n = n
        self.by_target = torch.from_numpy(np.lexsort((self.row.numpy(), self.col.numpy())))
        start = lambda index: torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(index, minlength=n))]))
        self.row_start, self.col_start = start(self.row.numpy()), start(self.col.numpy())

    def cuda(self):
        return self


class Propagate(torch.autograd.Function):
    """out[col] += value * x[row] over all edges."""

    @staticmethod
    def forward(ctx, value, x, e):
        ctx.save_for_backward(value, x)
        ctx.e = e
        p = e.by_target
        return torch.sparse_csr_tensor(e.col_start, e.row[p], value[p], (e.n, e.n)) @ x

    @staticmethod
    def backward(ctx, g):
        value, x = ctx.saved_tensors
        e = ctx.e
        gv = gx = None
        if ctx.needs_input_grad[0]:
            gv = torch.cat([(x[e.row[i:i + 65536]] * g[e.col[i:i + 65536]]).sum(1) for i in range(0, len(e.row), 65536)])
        if ctx.needs_input_grad[1]:
            gx = torch.sparse_csr_tensor(e.row_start, e.col, value, (e.n, e.n)) @ g
        return gv, gx, None


class EdgeListGCN(torch.nn.Module):
    """net.net_gcn of the official code: D (A * mask + I)^T D X W, with D from the row sums of A * mask + I."""

    def __init__(self, embedding_dim, adj):
        super().__init__()
        self.layer_num = len(embedding_dim) - 1
        self.net_layer = torch.nn.ModuleList([torch.nn.Linear(a, b, bias=False) for a, b in zip(embedding_dim, embedding_dim[1:])])
        self.relu = torch.nn.ReLU(inplace=True)
        self.dropout = torch.nn.Dropout(p=0.5)
        self.adj_nonzero = len(adj.row)
        self.adj_mask1_train = torch.nn.Parameter(torch.ones(len(adj.row)))
        self.adj_mask2_fixed = torch.nn.Parameter(torch.ones(len(adj.row)), requires_grad=False)

    def forward(self, x, adj, val_test=False):
        value = self.adj_mask1_train * self.adj_mask2_fixed
        degree = torch.ones(adj.n, dtype=value.dtype).index_add(0, adj.row, value)
        scale = torch.pow(degree, -0.5)
        scale = torch.where(torch.isinf(scale), torch.zeros_like(scale), scale)
        value = value * scale[adj.row] * scale[adj.col]
        for ln in range(self.layer_num):
            x = Propagate.apply(value, x, adj) + (scale * scale)[:, None] * x
            x = self.net_layer[ln](x)
            if ln == self.layer_num - 1:
                break
            x = self.relu(x)
            if val_test:
                continue
            x = self.dropout(x)
        return x


def noise_for(adj, exact):
    def add_trainable_mask_noise(model, c):
        masks = [model.adj_mask1_train, model.net_layer[0].weight_mask_train, model.net_layer[1].weight_mask_train]
        for i, mask in enumerate(masks):
            mask.requires_grad = False
            if i:
                draw = torch.rand(mask.shape)
            elif exact:  # the official code draws one number for every node pair
                draw = torch.rand((adj.n, adj.n))[adj.row, adj.col]
            else:
                draw = torch.rand(len(adj.row))
            mask.add_((2 * draw - 1) * c * mask)
            mask.requires_grad = True
    return add_trainable_mask_noise


def load_flickr():
    raw = ROOT / "data/Flickr/raw"
    a = np.load(raw / "adj_full.npz")
    n = len(a["indptr"]) - 1
    row, col = np.repeat(np.arange(n), np.diff(a["indptr"])), a["indices"].astype(np.int64)
    pairs = np.unique(np.concatenate([row * n + col, col * n + row])[np.concatenate([row, col]) != np.concatenate([col, row])])
    assert len(pairs) == 2 * 449878
    classes = json.loads((raw / "class_map.json").read_text())
    role = json.loads((raw / "role.json").read_text())
    labels = torch.tensor([classes[str(i)] for i in range(n)])
    return Edges(pairs // n, pairs % n, n), torch.from_numpy(np.load(raw / "feats.npy")).float(), labels, role["tr"], role["va"], role["te"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(SETTINGS), required=True)
    parser.add_argument("--final-test", action="store_true", help="fill the test slot in the last round only")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=200, help="mask-training epochs; for speed checks only")
    parser.add_argument("--threads", type=int, default=2)
    options = parser.parse_args()
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(options.threads)
    wrapper.install_compatibility()
    source = options.official_root.resolve() / "NodeClassification"
    sys.path.insert(0, str(source))
    os.chdir(source)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import main_pruning_imp as official
    import utils

    if options.dataset == "flickr":
        adj, *rest = load_flickr()
    else:
        coo = {}  # keep the official loader, but catch the sparse matrix before it is made dense
        original = utils.sparse_mx_to_torch_sparse_tensor

        class Caught:
            def __init__(self, matrix):
                coo["m"] = matrix.tocoo()

            def to_dense(self):
                return None

        utils.sparse_mx_to_torch_sparse_tensor = Caught
        _, *rest = utils.load_data(options.dataset)
        utils.sparse_mx_to_torch_sparse_tensor = original
        assert (coo["m"].data == 1).all()
        adj = Edges(coo["m"].row, coo["m"].col, coo["m"].shape[0])
    features, labels, train, validation, test = rest
    reading_test = False

    def load_without_test(name):
        if reading_test:
            return adj, features, labels, train, validation, test
        hidden = labels.clone()
        hidden[test] = -1
        return adj, features, hidden, train, validation, []

    records = []

    def scorer(actual, predicted, average):
        if len(actual) == 0:
            return float("nan")
        accuracy = float((actual == predicted).mean())  # equals micro F1 for one label per node
        if len(actual) == len(validation):
            records.append({"accuracy": accuracy, "macro_f1": None, "histogram": np.bincount(predicted, minlength=7).tolist()})
        return accuracy

    assert len(test) != len(validation)
    official.load_data, official.f1_score = load_without_test, scorer
    official.net.net_gcn = EdgeListGCN
    official.pruning.add_trainable_mask_noise = noise_for(adj, exact=options.dataset != "flickr")
    args = {"dataset": options.dataset, **SETTINGS[options.dataset], "pruning_percent_wei": 0.2, "pruning_percent_adj": 0.05,
            "total_epoch": options.epochs, "init_soft_mask_type": "all_one", "weight_dir": "", "rewind_soft_mask": False}
    git = lambda *a: subprocess.run(["git", "-C", str(source), *a], capture_output=True, text=True, check=True).stdout.strip()
    rounds, rewind = [], None
    for index in range(options.rounds):
        started = time.time()
        quiet = contextlib.redirect_stdout(io.StringIO())
        with quiet:
            masks, rewind = official.run_get_mask(args, options.seed, index, rewind)
        rewind["adj_mask1_train"] = rewind["adj_mask2_fixed"] = masks["adj_mask"]
        for layer, key in ((0, "weight1_mask"), (1, "weight2_mask")):
            rewind[f"net_layer.{layer}.weight_mask_train"] = rewind[f"net_layer.{layer}.weight_mask_fixed"] = masks[key]
        records.clear()
        reading_test = options.final_test and index == options.rounds - 1
        with contextlib.redirect_stdout(io.StringIO()):
            accuracy, tested, epoch, edges, weights = official.run_fix_mask(args, options.seed, rewind)
        assert records[epoch]["accuracy"] == accuracy
        rounds.append({"round": index + 1, "adjacency_kept_percent": edges, "weights_kept_percent": weights, "best_validation_epoch": epoch,
                       "validation": records[epoch], "test_accuracy": float(tested) if reading_test else None, "seconds": time.time() - started})
        output.write_text(json.dumps({
            "implementation": "official UGS, edge-list port", "official_commit": git("rev-parse", "HEAD"),
            "official_files_modified": git("status", "--short", "--untracked-files=no").splitlines(),
            "test_metric_evaluations": int(reading_test), "seed": options.seed, "arguments": args, "planned_rounds": options.rounds,
            "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "threads": options.threads},
            "rounds": rounds}, indent=2) + "\n")
        print("ROUND", index + 1, "done", round(rounds[-1]["seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
