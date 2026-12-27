"""Random edges with the searched model. Rules: docs/SAME_MODEL_CONTROL_PROTOCOL.md

    --check     refit one saved run per dataset; compares validation accuracy only
    --run       train every declared model; prints progress, never a score
    --analyze   one finished dataset at a time
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import torch

from joint_gnn_search.config import load_revision_guide_config
from joint_gnn_search.experiments import phase2_revision as p2
from joint_gnn_search.sparsification.edges import sparsify_edges, unique_undirected_edges
from joint_gnn_search.sparsification.representations import decode_direct
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import evaluate_supervision, fit_with_validation

import revision_study as rs

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/journal_revision/same_model_control/outcomes.jsonl"
CONFIG = load_revision_guide_config(ROOT / "configs/evaluation/phase2_revision.yaml")
SOURCES = {
    "Cora": (ROOT.parent / "replication30/results/phase2_revision", range(3101, 3131)),
    "CiteSeer": (ROOT.parent / "replication30/results/phase2_revision", range(3101, 3131)),
    "Flickr": (ROOT.parent / "flickr-corrected-run/results/phase2_revision", range(3101, 3116)),
    "PubMed": (ROOT.parent / "replication30/results/phase2_revision", range(3101, 3131)),
}


def saved(name):
    """Saved repaired-joint runs by seed."""
    root, seeds = SOURCES[name]
    rows = {}
    for f in root.glob(f"{name.lower()}_full_repaired_joint_ga_r0.7_2*/seed_????.json"):
        r = json.loads(f.read_text())
        assert r["search_seed"] not in rows and r["test_metric_evaluations"] == 1
        rows[r["search_seed"]] = r
    return rows if sorted(rows) == list(seeds) else None


def fit(name, loaded, record, random_edges, read_test):
    data, statistics = loaded
    seed = record["search_seed"]
    spec = p2._specification(record["selected_specification"])
    unique = unique_undirected_edges(data.edge_index)
    searched = decode_direct(spec.graph, unique, data.num_nodes)
    graph = searched
    if random_edges:
        graph = sparsify_edges(data.edge_index, data.num_nodes, 0.7, method="random", random_seed=seed)
        assert graph.retained_unique_edges == searched.retained_unique_edges
    train, train_y = p2._supervision(data, "train")
    validation, validation_y = p2._supervision(data, "val")
    configure_reproducibility(seed, CONFIG.deterministic, CONFIG.num_threads)
    model = p2.ConfigurableGNN(data.num_features, statistics["num_classes"], spec.architecture)
    result = fit_with_validation(model, data.x, graph.edge_index, train, train_y, validation, validation_y,
                                 statistics["num_classes"], p2._training_config(CONFIG.final_training, seed))
    row = {"dataset": name, "seed": seed, "edges": graph.retained_unique_edges,
           "validation": float(result.frozen_validation_metrics["accuracy"])}
    if read_test:  # once, after training is over
        test, test_y = p2._supervision(data, "test")
        row["test"] = float(evaluate_supervision(model, data.x, graph.edge_index, test, test_y,
                                                 statistics["num_classes"])["accuracy"])
        row["test_reads"] = 1
    return row


def load(name):
    config, loader = p2._dataset(name)
    if name == "Flickr":
        assert config.normalize_features is False
    return loader(config)


def rows_of(name):
    lines = OUTPUT.read_text().splitlines() if OUTPUT.exists() else []
    rows = {}
    for r in map(json.loads, lines):
        if r["dataset"] == name:
            assert r["seed"] not in rows and r["test_reads"] == 1
            rows[r["seed"]] = r
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", choices=SOURCES)
    args = parser.parse_args()
    if args.analyze:
        name = args.analyze
        ours, new = saved(name), rows_of(name)
        if ours is None or sorted(new) != sorted(ours):
            raise SystemExit(f"{name} is not finished; no score shown")
        a = [100 * ours[s]["locked_test_metrics"]["accuracy"] for s in sorted(ours)]
        b = [100 * new[s]["test"] for s in sorted(ours)]
        t = rs.compare(a, b)
        t["p_bonferroni"] = min(1.0, 4 * t["p"])
        t["outcome"] = "tie" if t["p_bonferroni"] >= 0.05 else "win" if t["difference"] > 0 else "loss"
        out = {"dataset": name, "seeds": len(a), "searched_edges": [st.mean(a), st.stdev(a)],
               "random_edges_same_model": [st.mean(b), st.stdev(b)], **t}
        OUTPUT.with_name(f"analysis_{name}.json").write_text(json.dumps(out, indent=1))
        return print(json.dumps(out, indent=1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        ours = saved(name)
        if ours is None:
            print(name, "saved runs incomplete, skipped", flush=True)
            continue
        loaded = load(name)
        if args.check:
            r = ours[min(ours)]
            got = fit(name, loaded, r, False, False)["validation"]
            want = r["fit"]["frozen_validation_metrics"]["accuracy"]
            print(name, "refit matches saved validation accuracy:", abs(got - want) < 1e-6, flush=True)
            continue
        done = rows_of(name)
        for seed in sorted(set(ours) - set(done)):
            started = time.time()
            row = fit(name, loaded, ours[seed], True, True)
            with OUTPUT.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(name, seed, "done", f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
