"""Validation-only pilot for a stronger backbone and sparsifier comparison.

Test labels are overwritten on load. Models are selected on the public
validation nodes. "Holdout" is the labelled nodes that belong to no public split;
it gives a development estimate that was not used for selection.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from joint_gnn_search.config import DatasetConfig
from joint_gnn_search.data.citeseer import load_citeseer
from joint_gnn_search.data.cora import load_cora
from joint_gnn_search.data.pubmed import load_pubmed
from joint_gnn_search.sparsification.edges import unique_undirected_edges

LOADERS = {"Cora": load_cora, "CiteSeer": load_citeseer, "PubMed": load_pubmed}
_CACHE: dict = {}


def load(name: str):
    if name not in _CACHE:
        data, stats = LOADERS[name](DatasetConfig(name=name))
        y = data.y.clone()
        y[data.test_mask] = -1
        holdout = ~(data.train_mask | data.val_mask | data.test_mask)
        assert int((y[holdout] < 0).sum()) == 0
        _CACHE[name] = (
            data.x, unique_undirected_edges(data.edge_index).cpu(), y,
            data.train_mask, data.val_mask, holdout, stats["num_classes"],
        )
    return _CACHE[name]


def propagation(edges: torch.Tensor, n: int) -> torch.Tensor:
    """Symmetric GCN normalization with self-loops, matching PyG's gcn_norm."""
    if edges.shape[0] != 2:
        edges = edges.T
    loops = torch.arange(n)
    row = torch.cat([edges[0], edges[1], loops])
    col = torch.cat([edges[1], edges[0], loops])
    inverse = torch.bincount(row, minlength=n).float().pow(-0.5)
    return torch.sparse_coo_tensor(
        torch.stack([row, col]), inverse[row] * inverse[col], (n, n)
    ).coalesce().to_sparse_csr()


class Propagate(torch.autograd.Function):
    """The matrix is symmetric, so it is its own transpose in the backward pass."""

    @staticmethod
    def forward(ctx, matrix, h):
        ctx.matrix = matrix
        return matrix @ h

    @staticmethod
    def backward(ctx, gradient):
        return None, ctx.matrix @ gradient


class GCN(torch.nn.Module):
    def __init__(self, features, classes, width, layers, dropout):
        super().__init__()
        sizes = [features] + [width] * (layers - 1) + [classes]
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.empty(a, b)) for a, b in zip(sizes, sizes[1:])]
        )
        self.biases = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(b)) for b in sizes[1:]]
        )
        for weight in self.weights:
            torch.nn.init.xavier_uniform_(weight)
        self.dropout = dropout

    def forward(self, x, matrix):
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = F.dropout(x, self.dropout, self.training)
            x = Propagate.apply(matrix, x @ weight) + bias
            if i < len(self.weights) - 1:
                x = F.relu(x)
        return x


def fit(name, edges, config, seed, train_edges=None, keep_prediction=False):
    """Train once; keep the epoch with the best validation accuracy, then loss."""
    x, _, y, train, validation, holdout, classes = load(name)
    torch.manual_seed(seed)
    model = GCN(x.shape[1], classes, config["width"], config["layers"], config["dropout"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["wd"]
    )
    matrix = propagation(edges, x.shape[0])
    best, waited = (-1.0, float("inf")), 0
    result = {}
    for epoch in range(1, config.get("epochs", 500) + 1):
        model.train()
        optimizer.zero_grad()
        current = matrix if train_edges is None else propagation(train_edges(epoch), x.shape[0])
        F.cross_entropy(model(x, current)[train], y[train]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out = model(x, matrix)
        loss = float(F.cross_entropy(out[validation], y[validation]))
        accuracy = float((out[validation].argmax(1) == y[validation]).float().mean())
        if (accuracy, -loss) > (best[0], -best[1]):
            best, waited = (accuracy, loss), 0
            result = {
                "validation": 100 * accuracy, "epoch": epoch,
                "holdout": 100 * float((out[holdout].argmax(1) == y[holdout]).float().mean()),
            }
            if keep_prediction:
                result["prediction"] = out.argmax(1)
        else:
            waited += 1
            if waited >= config.get("patience", 100):
                break
    return result


def tune_job(job):
    name, config, seed = job
    torch.set_num_threads(2)
    started = time.time()
    return {"dataset": name, "config": config, "seed": seed,
            **fit(name, load(name)[1], config, seed), "seconds": time.time() - started}


def run(function, jobs, workers, output):
    context = multiprocessing.get_context("spawn")
    rows = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool, output.open("w") as f:
        for row in pool.map(function, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=LOADERS, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weight-decays", type=float, nargs="+", default=[5e-4, 5e-3])
    args = parser.parse_args()
    grid = [
        {"width": w, "layers": 2, "dropout": d, "lr": lr, "wd": wd}
        for w in (64, 512) for d in (0.5, 0.8) for lr in (0.001, 0.01)
        for wd in args.weight_decays
    ] + [
        {"width": 512, "layers": 3, "dropout": d, "lr": 0.001, "wd": wd}
        for d in (0.5, 0.8) for wd in args.weight_decays
    ]
    jobs = [(args.dataset, c, s) for c in grid for s in args.seeds]
    rows = run(tune_job, jobs, args.workers, args.output)
    groups = {}
    for row in rows:
        groups.setdefault(json.dumps(row["config"]), []).append(row)
    mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    for key, rs in sorted(groups.items(), key=lambda g: -mean(g[1], "validation")):
        print(f"val {mean(rs,'validation'):.2f} holdout {mean(rs,'holdout'):.2f} "
              f"epoch {mean(rs,'epoch'):.0f} {mean(rs,'seconds'):.0f}s {key}")


if __name__ == "__main__":
    main()
