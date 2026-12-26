"""Run the official UGS Cora or CiteSeer code on CPU with a modern Python stack.

COMPATIBILITY PORT. The official files are imported unmodified. This wrapper
only supplies what the old CUDA/Python 3.6 stack provided:

1. ``.cuda()`` becomes a no-op, so everything runs on CPU.
2. ``scipy.sparse.linalg.eigen.arpack`` is aliased to its current location.
3. Test labels are overwritten and the test index is emptied. The official code
   scores the test set every epoch; here those scores are always NaN. With
   ``--holdout`` the official test slot scores the labelled nodes that belong to
   no public split instead, so UGS can be compared on nodes nobody selected on.

The round loop below is the official ``__main__`` loop with a configurable
number of rounds, seed, and JSON output.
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
import types
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse.linalg as sparse_linalg
import sklearn
import torch
from sklearn.metrics import f1_score


# Official README settings.
SETTINGS = {
    "cora": {"embedding_dim": [1433, 512, 7], "lr": 0.008, "weight_decay": 8e-5},
    "citeseer": {"embedding_dim": [3703, 512, 6], "lr": 0.01, "weight_decay": 5e-4},
}


def install_compatibility() -> None:
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    eigen = types.ModuleType("scipy.sparse.linalg.eigen")
    arpack = types.ModuleType("scipy.sparse.linalg.eigen.arpack")
    arpack.eigsh = sparse_linalg.eigsh
    eigen.arpack = arpack
    sys.modules["scipy.sparse.linalg.eigen"] = eigen
    sys.modules["scipy.sparse.linalg.eigen.arpack"] = arpack


class ValidationScorer:
    """Replacement for f1_score that also records prediction histograms."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def __call__(self, actual, predicted, average):
        if len(actual) == 0:
            return float("nan")
        accuracy = f1_score(actual, predicted, average=average)
        if len(actual) != 500:  # holdout nodes, not the 500 validation nodes
            return accuracy
        self.records.append(
            {
                "accuracy": float(accuracy),
                "macro_f1": float(f1_score(actual, predicted, average="macro")),
                "histogram": np.bincount(predicted, minlength=7).tolist(),
            }
        )
        return accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["cora", "citeseer"], default="cora")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument(
        "--final-test", action="store_true",
        help="fill the test slot in the last round only; docs/REVISION_STUDY_PROTOCOL.md",
    )
    parser.add_argument("--seed", type=int, default=2377, help="official Cora seed")
    parser.add_argument("--rounds", type=int, default=20, help="official value: 20")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--weight-percent", type=float, default=0.2,
        help="weights pruned per round; official value 0.2, use 0 for edges only",
    )
    options = parser.parse_args()
    if options.final_test and options.holdout:
        parser.error("--final-test and --holdout are exclusive")
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(options.threads)
    install_compatibility()
    source = options.official_root.resolve() / "NodeClassification"
    sys.path.insert(0, str(source))
    os.chdir(source)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import main_pruning_imp as official

    original_load = official.load_data
    reading_test = False

    def load_without_test(name):
        adj, features, labels, train, validation, test = original_load(name)
        if reading_test:
            return adj, features, labels, train, validation, test
        labels = labels.clone()
        labels[test] = -1
        used = set(train) | set(validation) | set(test)
        holdout = [i for i in range(len(labels)) if i not in used]
        return adj, features, labels, train, validation, holdout if options.holdout else []

    scorer = ValidationScorer()
    official.load_data = load_without_test
    official.f1_score = scorer
    # README command: main_pruning_imp.py --dataset cora ...
    args = {
        "dataset": options.dataset, **SETTINGS[options.dataset],
        "pruning_percent_wei": options.weight_percent,
        "pruning_percent_adj": 0.05, "total_epoch": 200, "s1": 1e-2, "s2": 1e-2,
        "init_soft_mask_type": "all_one", "weight_dir": "", "rewind_soft_mask": False,
    }
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    modified = subprocess.run(
        ["git", "-C", str(source), "status", "--short", "--untracked-files=no"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    rounds = []
    rewind = None
    for index in range(options.rounds):
        started = time.time()
        masks, rewind = official.run_get_mask(args, options.seed, index, rewind)
        rewind["adj_mask1_train"] = masks["adj_mask"]
        rewind["adj_mask2_fixed"] = masks["adj_mask"]
        for layer, key in ((0, "weight1_mask"), (1, "weight2_mask")):
            rewind[f"net_layer.{layer}.weight_mask_train"] = masks[key]
            rewind[f"net_layer.{layer}.weight_mask_fixed"] = masks[key]
        scorer.records.clear()
        reading_test = options.final_test and index == options.rounds - 1
        # the official loop prints its test slot every epoch; keep that out of the log
        with contextlib.redirect_stdout(io.StringIO()) if reading_test else contextlib.nullcontext():
            accuracy, holdout, epoch, edges, weights = official.run_fix_mask(
                args, options.seed, rewind
            )
        chosen = scorer.records[epoch]
        assert chosen["accuracy"] == accuracy
        rounds.append(
            {
                "round": index + 1, "adjacency_kept_percent": edges,
                "weights_kept_percent": weights, "best_validation_epoch": epoch,
                "validation": chosen,
                "holdout_accuracy": float(holdout) if options.holdout else None,
                "test_accuracy": float(holdout) if reading_test else None,
                "seconds": time.time() - started,
            }
        )
        output.write_text(json.dumps(
            {
                "implementation": "official UGS, CPU compatibility port",
                "official_commit": commit, "official_files_modified": modified,
                "test_metric_evaluations": int(reading_test), "seed": options.seed,
                "arguments": args, "planned_rounds": options.rounds,
                "environment": {
                    "python": sys.version, "platform": platform.platform(),
                    "torch": torch.__version__, "numpy": np.__version__,
                    "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                    "threads": options.threads,
                },
                "rounds": rounds,
            }, indent=2) + "\n")
        print("ROUND", index + 1, "done", flush=True)


if __name__ == "__main__":
    main()
