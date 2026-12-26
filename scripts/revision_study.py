"""Revision study: tuned baselines, a 300-evaluation search, and alternative forests on one machine.

Rules are fixed in docs/REVISION_STUDY_PROTOCOL.md. Every choice uses training and validation
labels only. The test set is read once per final model, after that model is frozen.

    --smoke      tiny budgets, no test access
    --run        final seeds; resumes if interrupted; prints no scores
    --analyze D  refuses unless every declared run of dataset D exists
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/journal_revision/revision_study/outcomes.jsonl"
SEEDS = tuple(range(5101, 5116))
TUNING_SEED = 5001
BUDGET = 300
DATASETS = ("Cora", "CiteSeer", "PubMed")
RETENTION = 0.7
LOW = {"Cora": 0.5, "CiteSeer": 0.65, "PubMed": 0.5}
MARGIN = 0.005
BASELINES = {  # name: (operator, pruning rule)
    "full_gcn": ("gcn", None), "full_gat": ("gat", None), "full_sage": ("sage", None),
    "random": ("gcn", "random"), "dropedge": ("gcn", "dropedge"), "degree": ("gcn", "degree"),
    "resistance": ("gcn", "resistance"), "random_forest": ("gcn", "random_forest+random"),
    "cosine_forest": ("gcn", "cosine_forest+cosine"),
}
FORESTS = ("cosine", "mincosine", "random", "betweenness", "resistance")
SEARCHES = ("full_repaired_joint", "sparsification_only", "architecture_only")
RATES = (0.005, 0.01, 0.02, 0.05)
DECAYS = (0.0, 5e-4, 5e-3)
_CACHE: dict = {}


def load(name):
    if name in _CACHE:
        return _CACHE[name]
    from joint_gnn_search.experiments.phase2_revision import _dataset, _supervision
    from joint_gnn_search.sparsification.edges import unique_undirected_edges

    config, loader = _dataset(name)
    data, stats = loader(config)
    _CACHE[name] = {
        "x": data.x, "edges": unique_undirected_edges(data.edge_index).cpu(), "data": data,
        "classes": stats["num_classes"], "train": _supervision(data, "train"), "val": _supervision(data, "val"),
    }
    return _CACHE[name]


def static_scores(name):
    """Effective resistance and edge betweenness: expensive, deterministic, computed once."""
    path = OUTPUT.with_name(f"static_{name}.npz")
    import numpy as np

    if path.exists():
        return dict(np.load(path))
    import networkx as nx
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = load(name)["edges"].numpy()
    n = len(load(name)["x"])
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (n, n))
    label = connected_components(adjacency, False)[1]
    laplacian = np.zeros((n, n))
    laplacian[edges[:, 0], edges[:, 1]] = laplacian[edges[:, 1], edges[:, 0]] = -1.0
    np.fill_diagonal(laplacian, -laplacian.sum(1))
    for c in range(label.max() + 1):  # adding J/size per component makes the matrix invertible
        member = np.flatnonzero(label == c)
        laplacian[np.ix_(member, member)] += 1.0 / len(member)
    inverse = cho_solve(cho_factor(laplacian, overwrite_a=True), np.eye(n), overwrite_b=True)
    a, b = edges.T
    resistance = inverse[a, a] + inverse[b, b] - 2 * inverse[a, b]
    assert abs(resistance.sum() - (n - label.max() - 1)) < 1e-4 * n  # Foster's theorem
    graph = nx.Graph(map(tuple, edges.tolist()))
    value = nx.edge_betweenness_centrality(graph, k=min(1000, len(graph)), seed=0)
    betweenness = np.array([value.get((p, q), value.get((q, p))) for p, q in edges.tolist()])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, resistance=resistance, betweenness=betweenness)
    return {"resistance": resistance, "betweenness": betweenness}


def prune(name, rule, retention, seed):
    """Edge index for training and inference, optional per-epoch sampler, unique edges, extra components."""
    import numpy as np
    import torch
    import pilot_compare as pilot
    from joint_gnn_search.sparsification.edges import cosine_edge_scores, retained_edge_count, symmetric_edge_index

    d = load(name)
    edges, n = d["edges"], len(d["x"])
    array, m = edges.numpy(), len(edges)
    if rule is None:
        return symmetric_edge_index(edges, n), None, m, 0
    keep = retained_edge_count(m, retention)
    rng = np.random.default_rng(seed)
    if rule == "dropedge":
        def sampler(epoch):
            g = np.random.default_rng(seed * 100003 + epoch)
            return symmetric_edge_index(edges[torch.from_numpy(np.sort(g.permutation(m)[:keep]))], n)
        return symmetric_edge_index(edges, n), sampler, m, 0
    noise = rng.random(m)
    scores = {"random": noise}
    if "cosine" in rule:
        cosine = cosine_edge_scores(edges, d["x"]).double().numpy()
        scores["cosine"], scores["mincosine"] = cosine + 1e-9 * noise, -cosine + 1e-9 * noise
    if "resistance" in rule or "betweenness" in rule:
        scores.update({k: v + 1e-12 * noise for k, v in static_scores(name).items()})
    if "+" in rule:
        tree_rule, fill = rule.split("_forest+")
        tree = pilot.forest(array, scores[tree_rule], n)
        assert keep >= len(tree)
        order = scores[fill].copy()
        order[tree] = np.inf
    else:
        order = noise
        if rule in ("degree", "resistance"):  # sampling without replacement, proportional to p
            degree = np.bincount(array.ravel(), minlength=n)
            p = 1 / degree[array[:, 0]] + 1 / degree[array[:, 1]] if rule == "degree" else scores["resistance"]
            order = np.log(rng.random(m)) / p
    chosen = np.sort(np.argsort(-order, kind="stable")[:keep])
    extra = int(pilot.components(array[chosen], n) - pilot.components(array, n))
    return symmetric_edge_index(edges[torch.from_numpy(chosen)], n), None, keep, extra


def train(name, spec, edge_index, seed, rate, decay, epochs, patience, sampler=None):
    from joint_gnn_search.config import TrainingConfig
    from joint_gnn_search.models.architecture import ConfigurableGNN
    from joint_gnn_search.training.reproducibility import configure_reproducibility
    from joint_gnn_search.training.trainer import fit_with_validation

    d = load(name)
    configure_reproducibility(seed, True, 1)
    model = ConfigurableGNN(d["x"].shape[1], d["classes"], spec)
    fit = fit_with_validation(model, d["x"], edge_index, *d["train"], *d["val"], d["classes"],
                              TrainingConfig(rate, decay, epochs, patience, 0.0, [seed]), sampler)
    return model, float(fit.frozen_validation_metrics["accuracy"]), float(fit.frozen_validation_metrics["loss"])


def score(name, model, edge_index, smoke):
    """The only place where test labels are read; called once per frozen final model."""
    if smoke:
        return None
    from joint_gnn_search.experiments.phase2_revision import _supervision
    from joint_gnn_search.training.trainer import evaluate_supervision

    d = load(name)
    metrics = evaluate_supervision(model, d["x"], edge_index, *_supervision(d["data"], "test"), d["classes"])
    return {"accuracy": 100 * float(metrics["accuracy"]), "macro_f1": 100 * float(metrics["macro_f1"])}


def total_macs(name, spec, unique):
    from joint_gnn_search.models.architecture import architecture_macs

    d = load(name)
    return int(architecture_macs(spec, 2 * int(unique), len(d["x"]), d["x"].shape[1], d["classes"])["reported_total_macs"])


def configurations(operator, name):
    """The same 300 draws for every baseline with one operator, under the shared cost ceiling."""
    allowed = [s for s in space(name, RETENTION) if set(s.operators) == {operator}]
    grid = [(s, r, w) for s in allowed for r in RATES for w in DECAYS]
    random.Random(TUNING_SEED).shuffle(grid)
    assert len(grid) >= BUDGET, len(grid)
    return grid[:BUDGET]


def space(name, retention):
    from joint_gnn_search.models.architecture import ArchitectureSpec, iter_architecture_specs, revision_guide_macs
    from joint_gnn_search.sparsification.edges import retained_edge_count

    d = load(name)
    k = retained_edge_count(len(d["edges"]), retention)
    top = revision_guide_macs(ArchitectureSpec(("gcn", "gcn"), 64, 0.5, False), len(d["x"]), k)
    return tuple(s for s in iter_architecture_specs() if revision_guide_macs(s, len(d["x"]), k) <= top)


def spec_of(payload):
    from joint_gnn_search.models.architecture import ArchitectureSpec

    return ArchitectureSpec(tuple(payload["operators"]), payload["hidden_channels"], payload["dropout"], payload["residual"])


def tune(name, method, smoke):
    operator, rule = BASELINES[method]
    edge_index, sampler, kept, _ = prune(name, rule, RETENTION, TUNING_SEED)
    trials = []
    for spec, rate, decay in configurations(operator, name)[: 4 if smoke else BUDGET]:
        _, accuracy, loss = train(name, spec, edge_index, TUNING_SEED, rate, decay, 3 if smoke else 60, 15, sampler)
        trials.append({"spec": spec.to_dict(), "rate": rate, "decay": decay, "validation": accuracy, "loss": loss})
    best = max(trials, key=lambda t: (t["validation"], -t["loss"]))
    return [{"kind": "tuning", "method": method, "best": best, "trials": trials}]


def final_fit(name, method, seed, best, rule, retention, smoke, kind="baseline"):
    edge_index, sampler, kept, extra = prune(name, rule, retention, seed)
    spec = spec_of(best["spec"])
    model, validation, _ = train(name, spec, edge_index, seed, best["rate"], best["decay"], 3 if smoke else 200, 50, sampler)
    return [{"kind": kind, "method": method, "retention": retention if rule else 1.0, "validation": 100 * validation,
             "edges": kept, "extra_components": extra, "spec": spec.to_dict(), "total_macs": total_macs(name, spec, kept),
             "test": score(name, model, edge_index, smoke), "test_reads": 0 if smoke else 1}]


def pick(rows, rule, reference):
    """Choose one evaluated candidate from validation accuracy and cost only."""
    from joint_gnn_search.search.revision_guide import pareto_compromise
    from joint_gnn_search.search.resource_aware import non_dominated_fronts

    front = non_dominated_fronts(rows)[0]
    if rule == "compromise":
        return min(front, key=lambda r: (pareto_compromise(r, reference), r["encoding_signature"]))
    if rule == "knee":
        lo = [min(r["objectives"][i] for r in front) for i in (0, 1)]
        hi = [max(r["objectives"][i] for r in front) for i in (0, 1)]
        unit = lambda r, i: (r["objectives"][i] - lo[i]) / (hi[i] - lo[i]) if hi[i] > lo[i] else 0.0
        return min(front, key=lambda r: (unit(r, 0) + unit(r, 1), r["encoding_signature"]))
    top = max(r["validation_accuracy"] for r in rows)
    near = [r for r in rows if r["validation_accuracy"] >= top - MARGIN - 1e-9]
    return min(near, key=lambda r: (r["total_macs"], -r["validation_accuracy"], r["encoding_signature"]))


def search(name, condition, seed, smoke):
    import torch
    from joint_gnn_search.experiments import phase2_revision as frozen
    from joint_gnn_search.models.architecture import ArchitectureSpec, revision_guide_macs
    from joint_gnn_search.search.revision_guide import revision_pareto_search
    from joint_gnn_search.sparsification.edges import cosine_edge_scores, retained_edge_count
    from joint_gnn_search.sparsification.representations import minmax_scores

    d = load(name)
    edges, n = d["edges"], len(d["x"])
    fixed = ArchitectureSpec(("gcn", "gcn"), 64, 0.5, False)
    kept = len(edges) if condition == "architecture_only" else retained_edge_count(len(edges), RETENTION)
    reference = revision_guide_macs(fixed, n, kept)
    cosine = minmax_scores(cosine_edge_scores(edges, d["x"])) if condition != "architecture_only" else torch.zeros(len(edges), dtype=torch.float64)
    allowed = tuple(s for s in frozen.iter_architecture_specs() if revision_guide_macs(s, n, kept) <= reference)

    def evaluator(candidate):
        graph = frozen.decode_direct(candidate.graph, edges, n)
        _, accuracy, _ = train(name, candidate.architecture, graph.edge_index, frozen._candidate_seed(seed, candidate),
                               0.01, 5e-4, 3 if smoke else 60, 15)
        cost = revision_guide_macs(candidate.architecture, n, graph.retained_unique_edges)
        return {"status": "completed", "objectives": [1.0 - accuracy, cost], "validation_accuracy": accuracy,
                "total_macs": total_macs(name, candidate.architecture, graph.retained_unique_edges)}

    started = time.time()
    outcome = revision_pareto_search(
        evaluator=evaluator, condition=condition, guidance="ga", unique_edges=edges, num_nodes=n, cosine_priority=cosine,
        retention_ratio=RETENTION, fixed_architecture=fixed, mac_reference=reference, seed=seed,
        budget=12 if smoke else BUDGET, population_size=10, tournament_size=3, crossover_probability=0.8,
        architecture_mutation_probability=0.2, graph_mutation_probability=0.01, allowed_architectures=allowed)
    seconds = time.time() - started
    rows = outcome.evaluations
    short = 11 if smoke else 40
    choices = {"accuracy_first_300": pick(rows, "accuracy", reference)}
    if condition == "full_repaired_joint":
        choices |= {"compromise_40": pick(rows[:short], "compromise", reference), "compromise_300": pick(rows, "compromise", reference),
                    "knee_300": pick(rows, "knee", reference)}
    log = [[round(r["validation_accuracy"], 6), r["objectives"][1], r["total_macs"]] for r in rows]
    done, results = {}, []
    for rule, choice in choices.items():
        key = choice["encoding_signature"]
        if key not in done:  # the same candidate is trained and tested once, however many rules pick it
            candidate = frozen._specification(choice["specification"])
            graph = frozen.decode_direct(candidate.graph, edges, n)
            model, validation, _ = train(name, candidate.architecture, graph.edge_index, seed, 0.01, 5e-4, 3 if smoke else 200, 50)
            from pilot_compare import components
            unique = frozen.unique_undirected_edges(graph.edge_index).numpy()
            done[key] = {"validation": 100 * validation, "edges": int(graph.retained_unique_edges),
                         "extra_components": int(components(unique, n) - components(edges.numpy(), n)),
                         "spec": candidate.architecture.to_dict(), "total_macs": choice["total_macs"],
                         "test": score(name, model, graph.edge_index, smoke)}
        results.append({"kind": "search", "method": f"{condition}:{rule}", "retention": 1.0 if condition == "architecture_only" else RETENTION,
                        "test_reads": 0 if smoke else 1, "evaluated": 100 * choice["validation_accuracy"], "candidate": key[:16], **done[key]})
    results[0]["evaluations"], results[0]["search_seconds"] = log, seconds
    return results


def work(task):
    name, stage, method, seed, best, smoke = task
    os.chdir(ROOT)
    import torch

    torch.set_num_threads(1)
    started = time.time()
    if stage == "tune":
        rows = tune(name, method, smoke)
    elif stage == "baseline":
        rows = final_fit(name, method, seed, best, BASELINES[method][1], RETENTION, smoke)
    elif stage == "forest":
        rows = [r for keep in (RETENTION, LOW[name]) for r in
                final_fit(name, f"{method}_forest", seed, best, f"{method}_forest+random", keep, smoke, "forest")]
    else:
        rows = search(name, method, seed, smoke)
    return [{"dataset": name, "stage": stage, "task_method": method, "seed": seed, "seconds": time.time() - started, **r} for r in rows]


def declared(names, seeds):
    """Tasks grouped in the order in which they run; tuning always precedes the runs that use it."""
    for name in names:
        yield name, [("tune", m, TUNING_SEED) for m in BASELINES]
        yield name, ([("baseline", m, s) for m in BASELINES for s in seeds] + [("forest", f, s) for f in FORESTS for s in seeds]
                     + [("search", c, s) for s in seeds for c in SEARCHES])


def execute(names, seeds, workers, output, smoke):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in output.open()] if output.exists() else []
    done = {(r["dataset"], r["stage"], r["task_method"], r["seed"]) for r in rows}
    best = {(r["dataset"], r["method"]): r["best"] for r in rows if r["kind"] == "tuning"}
    started = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool, output.open("a") as f:
        for name, group in declared(names, seeds):
            pool.submit(static_scores, name).result()
            tasks = [t for t in group if (name, *t) not in done]
            config = lambda stage, m: best.get((name, m if stage == "baseline" else "random_forest"))
            futures = [pool.submit(work, (name, *t, None if t[0] in ("tune", "search") else config(*t[:2]), smoke)) for t in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                result = future.result()
                f.write("".join(json.dumps(r) + "\n" for r in result))
                f.flush()
                r = result[0]
                if r["kind"] == "tuning":
                    best[name, r["method"]] = r["best"]
                print(f"{name} {i}/{len(tasks)} {r['stage']} {r['task_method']} seed {r['seed']} {r['seconds']:.0f}s; "
                      f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)


def holm(p):
    order = sorted(range(len(p)), key=p.__getitem__)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p[i] * (len(p) - rank)))
        out[i] = running
    return out


def compare(ours, theirs):
    import numpy as np
    from scipy.stats import rankdata, wilcoxon

    d = np.round(np.array(ours) - np.array(theirs), 6)
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    ranks = rankdata(abs(d))
    return {"difference": float(d.mean()), "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975)),
            "p": 1.0 if not d.any() else float(wilcoxon(d, zero_method="pratt").pvalue),
            "rank_biserial": float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks[d != 0].sum()) if d.any() else 0.0}


def analyze(name, output, seeds, ugs_folder):
    """Every declared comparison of one finished dataset; refuses if any declared run is missing."""
    import statistics as st

    rows = [r for r in map(json.loads, output.open()) if r["dataset"] == name and r["kind"] != "tuning"]
    test, info = {}, {}
    for r in rows:
        key = (r["kind"], r["method"], r["retention"])
        assert r["test_reads"] == 1 and r["seed"] not in test.setdefault(key, {}), (key, r["seed"])
        test[key][r["seed"]] = r["test"]["accuracy"]
        info.setdefault(key, []).append(r)
    expected = [("baseline", m, RETENTION if rule else 1.0) for m, (_, rule) in BASELINES.items()]
    expected += [("forest", f"{f}_forest", keep) for f in FORESTS for keep in (RETENTION, LOW[name])]
    expected += [("search", f"full_repaired_joint:{q}", RETENTION) for q in ("accuracy_first_300", "knee_300", "compromise_300", "compromise_40")]
    expected += [("search", "sparsification_only:accuracy_first_300", RETENTION), ("search", "architecture_only:accuracy_first_300", 1.0)]
    missing = [k for k in expected if sorted(test.get(k, {})) != sorted(seeds)]
    if missing or set(test) != set(expected):
        raise SystemExit(f"{name} is not finished: {len(missing)} groups incomplete; no score shown")
    kept = {i["edges"] for k in expected if k[2] == RETENTION and k[1] != "dropedge" for i in info[k]}
    assert len(kept) == 1, kept
    ugs, note = {}, "not run"
    files = [ugs_folder / f"{name.lower()}_seed{s}.json" for s in seeds]
    finished = [f for f in files if f.exists() and len(json.load(f.open())["rounds"]) == 7]
    if finished:
        note = f"{len(finished)} of {len(seeds)} seeds finished"
    if len(finished) == len(seeds):
        for s, f in zip(seeds, files):
            last = json.load(f.open())["rounds"][-1]
            ugs[s] = 100 * last["test_accuracy"]
        test["official", "ugs", RETENTION] = ugs
    values = lambda key: [test[key][s] for s in seeds]
    table = [{"kind": k[0], "method": k[1], "retention": k[2], "mean": st.mean(values(k)), "sd": st.stdev(values(k)),
              "macs": st.mean(i["total_macs"] for i in info[k]) if k in info else None,
              "extra_components": st.mean(i["extra_components"] for i in info[k]) if k in info else None} for k in test]
    ours = ("search", "full_repaired_joint:accuracy_first_300", RETENTION)
    rivals = expected[: len(BASELINES)] + expected[-2:] + ([("official", "ugs", RETENTION)] if ugs else [])
    families = {"primary": [(ours, k) for k in rivals]}
    for keep in (RETENTION, LOW[name]):
        families[f"forests_{keep}"] = [(("forest", "cosine_forest", keep), ("forest", f"{f}_forest", keep)) for f in FORESTS if f != "cosine"]
    tests = []
    for family, pairs in families.items():
        part = [{"family": family, "ours": a[1], "other": b[1], "retention": a[2], **compare(values(a), values(b))} for a, b in pairs]
        for row, q in zip(part, holm([x["p"] for x in part])):
            row["holm_p"] = q
            row["outcome"] = "tie" if q >= 0.05 else ("win" if row["difference"] > 0 else "loss")
        tests += part
    selection = [{"family": "selection (no claim)", "ours": k[1], "other": ours[1], **compare(values(k), values(ours))} for k in expected if k[1].startswith("full_repaired_joint:") and k != ours]
    result = {"dataset": name, "seeds": list(seeds), "official_ugs": note, "table": table, "tests": tests, "selection": selection,
              "tuned": {r["method"]: r["best"] for r in map(json.loads, output.open()) if r["dataset"] == name and r["kind"] == "tuning"}}
    output.with_name(f"analysis_{name}.json").write_text(json.dumps(result, indent=1))
    for row in sorted(table, key=lambda x: -x["mean"]):
        print(f"{row['kind']:9}{row['method']:42}{row['retention']:.2f} {row['mean']:6.2f} +- {row['sd']:.2f}  extra components {row['extra_components']}")
    for row in tests:
        print(f"{row['family']:12} vs {row['other']:42}{row['difference']:+.2f} [{row['low']:+.2f}, {row['high']:+.2f}] Holm p={row['holm_p']:.4f} {row['outcome']}")
    print("official UGS:", note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=Path, metavar="OUTPUT")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyze", choices=DATASETS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    smoke = args.smoke.resolve() if args.smoke else None
    os.chdir(ROOT)
    if args.analyze:
        return analyze(args.analyze, OUTPUT, SEEDS, OUTPUT.with_name("official_ugs"))
    execute(args.datasets, (9901,) if smoke else SEEDS, args.workers, smoke or OUTPUT, bool(smoke))


if __name__ == "__main__":
    main()
