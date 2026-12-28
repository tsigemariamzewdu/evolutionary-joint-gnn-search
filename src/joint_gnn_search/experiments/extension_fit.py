"""Execute one extension seed without giving the fit or search access to test labels."""

from __future__ import annotations

import hashlib
import io
import itertools
import math
import random
import resource
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from joint_gnn_search.config import TrainingConfig
from joint_gnn_search.data.citeseer import EXPECTED_CITESEER_RAW_SHA256
from joint_gnn_search.data.cora import EXPECTED_CORA_RAW_SHA256
from joint_gnn_search.data.flickr import EXPECTED_FLICKR_RAW_SHA256
from joint_gnn_search.data.pubmed import EXPECTED_PUBMED_RAW_SHA256
from joint_gnn_search.experiments.extension_protocol import DATASETS, METHODS, ROOT, Job, fingerprint
from joint_gnn_search.experiments.extension_records import atomic_bytes, exclusive, read_json, write_json
from joint_gnn_search.experiments.extension_search import (
    MaskSpace, edge_scores, inference_cost, search, select_accuracy_band,
)
from joint_gnn_search.experiments.phase2_revision import _dataset
from joint_gnn_search.metrics.classification import classification_metrics
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import ArchitectureSpec, ConfigurableGNN, iter_architecture_specs
from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.sparsification.dropedge import DropEdgeSampler
from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index, unique_undirected_edges
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import fit_with_validation
from joint_gnn_search.training.ugs import UGSMaskTrainingConfig, discover_ugs_masks

RAW = {"Cora": EXPECTED_CORA_RAW_SHA256, "CiteSeer": EXPECTED_CITESEER_RAW_SHA256,
       "PubMed": EXPECTED_PUBMED_RAW_SHA256, "Flickr": EXPECTED_FLICKR_RAW_SHA256}


def missing_dataset_files(name: str) -> list[Path]:
    if name == "Synthetic":
        return []
    if name == "ogbn-arxiv":
        return [path for path in (ROOT / "data/ogbn_arxiv/raw/node-feat.csv.gz",
                                  ROOT / "data/ogbn_arxiv/raw/edge.csv.gz") if not path.is_file()]
    config, _ = _dataset(name)
    root = ROOT / config.root
    raw = root / "raw" if name == "Flickr" else root / name / "raw"
    return [raw / file for file in RAW[name] if not (raw / file).is_file()]


def tensor_id(value: Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256(f"{array.shape}:{array.dtype}".encode())
    digest.update(memoryview(array).cast("B") if array.size else b"")
    return digest.hexdigest()


@dataclass(frozen=True)
class FitGraph:
    features: Tensor
    edges: Tensor
    directed: Tensor
    training: tuple[Tensor, Tensor]
    validation: tuple[Tensor, Tensor]
    classes: int
    dataset_id: str
    split_id: str
    provenance: dict
    structure: dict
    feature_statistics: dict

    @property
    def nodes(self) -> int:
        return len(self.features)

    def supervision(self, device: torch.device) -> tuple:
        return tuple(value.to(device) for pair in (self.training, self.validation) for value in pair)

    def cost(self, spec: ArchitectureSpec, edges: int) -> dict:
        return inference_cost(spec, self.nodes, edges, self.features.size(1), self.classes)


@lru_cache(maxsize=1)
def load_graph(name: str) -> tuple[FitGraph, Callable]:
    missing = missing_dataset_files(name)
    if missing:
        raise FileNotFoundError(f"Place approved dataset files in the existing cache: {missing[0]}")
    if name == "Synthetic":
        generator = torch.Generator().manual_seed(2026)
        x = torch.randn(24, 8, generator=generator)
        edges = torch.tensor(sorted({tuple(sorted((node, (node + 1) % 23))) for node in range(23)}
                                    | {tuple(sorted((node, (node + 2) % 23))) for node in range(22)}))
        labels = torch.arange(24) % 2
        train, validation, test = torch.arange(8), torch.arange(8, 16), torch.arange(16, 24)
        provenance = {"split": "synthetic", "preprocessing": "synthetic", "file_hashes": {}}
        classes = 2
    else:
        config, loader = _dataset(name)
        data, metadata = loader(replace(config, root=str(ROOT / config.root)))
        x, labels = data.x, data.y
        train, validation, test = (torch.where(getattr(data, f"{split}_mask"))[0]
                                   for split in ("train", "val", "test"))
        edges = unique_undirected_edges(data.edge_index)
        classes = metadata["num_classes"]
        provenance = {
            "split": config.split,
            "preprocessing": "row_normalized" if config.normalize_features else "raw_features",
            "file_hashes": {f"{f['kind']}/{Path(f['path']).name}": f["sha256"] for f in metadata["files"]},
        }
    if (len(x), len(edges)) != DATASETS[name][:2] or not torch.isfinite(x).all():
        raise ValueError(f"Graph size or features differ from the declared {name} protocol")
    split_id = fingerprint([tensor_id(mask) for mask in (train, validation, test)])
    provenance |= {"features_hash": tensor_id(x), "edges_hash": tensor_id(edges), "split_id": split_id,
                   "train_targets_hash": tensor_id(labels[train]), "validation_targets_hash": tensor_id(labels[validation])}
    directed = symmetric_edge_index(edges, len(x))
    structure = graph_structure_metrics(directed, len(x), len(edges))
    if len(x) - structure["connected_components"] != DATASETS[name][2]:
        raise ValueError(f"Observed forest size differs from planned feasibility for {name}")
    feature_statistics = {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
                          "max": float(x.max()), "nonzero_fraction": float(torch.count_nonzero(x)) / x.numel()}
    if name == "Flickr" and feature_statistics["std"] < 0.01:
        raise ValueError("Flickr feature scale is unexpectedly small for the raw-feature protocol")
    graph = FitGraph(x, edges, directed, (train, labels[train]), (validation, labels[validation]),
                     classes, fingerprint(provenance), split_id, provenance, structure, feature_statistics)
    return graph, lambda: (test, labels[test])


class WeightedGCN(ConfigurableGNN):
    """The local DSpar adaptation uses symmetric importance weights in both GCN layers."""

    def __init__(self, inputs, classes, spec, weights):
        super().__init__(inputs, classes, spec)
        self.register_buffer("importance", weights)

    def forward_with_embeddings(self, features, edge_index):
        hidden = torch.relu(self.layers[0](features, edge_index, edge_weight=self.importance))
        hidden = nn.functional.dropout(hidden, p=self.dropout, training=self.training)
        return self.layers[1](hidden, edge_index, edge_weight=self.importance), hidden


class NonnegativeUGS(UGSTwoLayerGCN):
    """Project learned edge weights to the nonnegative domain before normalization."""

    def forward_with_embeddings(self, x, edge_index=None):
        if edge_index is not None:
            return super().forward_with_embeddings(x, edge_index)
        values = (self.edge_mask_train.clamp_min(0) * self.edge_mask_fixed)[self.directed_pair_ids]
        hidden = torch.relu(self.conv1(x, self.directed_edge_index, values))
        hidden = nn.functional.dropout(hidden, p=self.dropout, training=self.training)
        return self.conv2(hidden, self.directed_edge_index, values), hidden

    @torch.no_grad()
    def prune_by_soft_magnitude(self, target_edge_retention, weight_prune_fraction=0.2):
        self.edge_mask_train.clamp_min_(0)
        return super().prune_by_soft_magnitude(target_edge_retention, weight_prune_fraction)


def fixed_spec(operator="gcn") -> ArchitectureSpec:
    return ArchitectureSpec((operator, operator), 64, 0.5, False)


def train(graph, spec, edge_index, seed, schedule, config, device, *, rate=None, decay=None,
          model=None, sampler=None, weights=None):
    configure_reproducibility(seed, True, config["threads"])
    if model is None:
        inputs = graph.features.size(1)
        model = (ConfigurableGNN(inputs, graph.classes, spec) if weights is None
                 else WeightedGCN(inputs, graph.classes, spec, weights))
    model = model.to(device)
    fit = fit_with_validation(
        model, graph.features.to(device), edge_index, *graph.supervision(device), graph.classes,
        TrainingConfig(rate if rate is not None else schedule["learning_rate"],
                       decay if decay is not None else schedule["weight_decay"],
                       schedule["epochs"], schedule["patience"], seeds=[seed]),
        training_edge_sampler=sampler,
    )
    if any(not math.isfinite(row[key]) for row in fit.history for key in ("training_loss", "validation_loss")):
        raise ValueError("Nonfinite loss during training")
    return model, fit


def teacher(graph, job, config, device, root, identity):
    key = fingerprint({"dataset": graph.dataset_id, "seed": job.seed, "identity": identity})
    directory = root / "teacher-cache"
    with exclusive(directory / f"{key}.lock"):
        output = directory / f"{key}.npz"
        hit = output.exists()
        if hit:
            with np.load(output, allow_pickle=False) as cache:
                probabilities = torch.from_numpy(cache["probabilities"])
                details = {"training_seconds": float(cache["seconds"]), "best_epoch": int(cache["best_epoch"])}
        else:
            model, fit = train(graph, fixed_spec(), graph.directed.to(device), job.seed,
                               config["training"]["teacher"], config, device)
            with torch.no_grad():
                model.eval()
                probabilities = model(graph.features.to(device), graph.directed.to(device)).softmax(dim=1).cpu()
            details = {"training_seconds": fit.training_wall_time_seconds, "best_epoch": fit.best_epoch}
            data = io.BytesIO()
            np.savez_compressed(data, probabilities=probabilities.numpy(), seconds=details["training_seconds"],
                                best_epoch=details["best_epoch"])
            atomic_bytes(output, data.getvalue())
    return probabilities, {**details, "teacher_artifact_id": key, "cache_hit": hit,
                           "seed": job.seed, "split_id": graph.split_id, "architecture": fixed_spec().to_dict(),
                           "training": config["training"]["teacher"], "deployment_required": False,
                           "supervision": "train_labels_validation_checkpoint_transductive_features_and_topology"}


def sample_pairs(graph, job, seed, dspar):
    target = retained_edge_count(len(graph.edges), job.budget_retention)
    sampler = weights = None
    mode = METHODS[job.method].graph
    if mode == "random":
        indexes = torch.randperm(len(graph.edges), generator=torch.Generator().manual_seed(seed))[:target]
        pairs = graph.edges[indexes]
    elif mode == "dspar":
        if dspar is None:
            raise ValueError("Local DSpar sampler must be supplied by the extension launcher")
        indexes, importance = dspar(graph.edges.numpy(), target, seed, graph.nodes)
        pairs = graph.edges[indexes]
        directed = torch.cat((pairs, pairs.flip((1,))))
        weights = torch.as_tensor(np.tile(importance, 2), dtype=torch.float32)
        weights = weights[torch.argsort(directed[:, 0] * graph.nodes + directed[:, 1])]
    else:
        pairs = graph.edges
        if mode == "dropedge":
            sampler = DropEdgeSampler(graph.directed, graph.nodes, job.budget_retention, seed)
    return pairs, weights, sampler


def tune(graph, job, config, device, root, identity, ceiling, dspar):
    tuning_seed = config["tuning_seed"]
    key = fingerprint({"dataset": graph.dataset_id, "identity": identity, "method": job.method,
                       "budget": job.search_budget, "retention": job.budget_retention})
    path = root / "tuning-cache" / f"{key}.json"
    with exclusive(path.with_suffix(".lock")):
        if path.exists():
            result = read_json(path)
            if result["key"] != key or len(result["archive"]) != job.search_budget:
                raise ValueError(f"Invalid tuning cache: {path}")
            return result, True
        pairs, _, sampler = sample_pairs(graph, job, tuning_seed, dspar)
        directed = symmetric_edge_index(pairs, graph.nodes).to(device)
        if sampler:
            sampler = DropEdgeSampler(graph.directed.to(device), graph.nodes, job.budget_retention, tuning_seed)
        operator = METHODS[job.method].operator
        architectures = [a for a in iter_architecture_specs() if set(a.operators) == {operator}
                         and graph.cost(a, len(pairs))["operator_v1"] <= ceiling]
        trials = list(itertools.product(architectures, (0.005, 0.01, 0.02), (0.0005, 0.005)))
        if len(trials) < job.search_budget:
            raise ValueError(f"Only {len(trials)} feasible tuning trials for {job.key}, requires {job.search_budget}")
        rng = random.Random(tuning_seed)
        archive = []
        for index, (spec, rate, decay) in enumerate(rng.sample(trials, job.search_budget)):
            _, fit = train(graph, spec, directed, tuning_seed + index, config["training"]["candidate"],
                           config, device, rate=rate, decay=decay, sampler=sampler)
            archive.append({"architecture": spec.to_dict(), "learning_rate": rate, "weight_decay": decay,
                            "validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                            "validation_loss": fit.best_validation_loss, "epochs": fit.epochs_completed,
                            "cost": graph.cost(spec, len(pairs))["operator_v1"],
                            "training_seconds": fit.training_wall_time_seconds})
        selector = config.get("tuning_selection", "max_accuracy")
        if selector == "accuracy_band":
            candidates = [
                {**row, "objectives": [1 - row["validation_accuracy"], row["cost"]], "index": i,
                 "encoding_signature": fingerprint([row["architecture"], row["learning_rate"], row["weight_decay"]])}
                for i, row in enumerate(archive)
            ]
            winner = select_accuracy_band(candidates, config["tolerance"])["index"]
        else:
            winner = min(range(len(archive)), key=lambda i: (-archive[i]["validation_accuracy"], archive[i]["cost"],
                                                             archive[i]["validation_loss"], i))
        result = {"key": key, "archive": archive, "selected_index": winner, "tuning_seed": tuning_seed,
                  "selector": selector,
                  "unique_evaluations": len(archive), "seconds": sum(row["training_seconds"] for row in archive)}
        write_json(path, result)
    return result, False


@torch.no_grad()
def diagnostics(logits, indices, targets, classes):
    selected = logits[indices]
    if not torch.isfinite(selected).all():
        raise ValueError("Nonfinite predictions")
    predicted = selected.argmax(dim=1).cpu()
    expected = targets.cpu()
    pred_hist = torch.bincount(predicted, minlength=classes)
    true_hist = torch.bincount(expected, minlength=classes)
    mass = pred_hist[pred_hist > 0].float() / len(expected)
    return {
        **classification_metrics(selected, targets, classes),
        "loss": float(nn.functional.cross_entropy(selected, targets)),
        "prediction_histogram": pred_hist.tolist(), "target_histogram": true_hist.tolist(),
        "unique_predicted_classes": int((pred_hist > 0).sum()),
        "majority_accuracy": float(true_hist.max()) / len(expected),
        "prediction_entropy_nats": float(-(mass * mass.log()).sum()),
        "mean_softmax_entropy_nats": float(-(selected.softmax(1) * selected.log_softmax(1)).sum(1).mean()),
        "prediction_hash": tensor_id(predicted),
        "warnings": ["single_predicted_class"] if (pred_hist > 0).sum() == 1 else [],
    }


@torch.no_grad()
def normalized_energy(embeddings, edges):
    norms = nn.functional.normalize(embeddings, dim=1)
    total = 0.0
    for pair in edges.split(8192):
        pair = pair.to(norms.device)
        total += float((norms[pair[:, 0]] - norms[pair[:, 1]]).square().sum())
    return total / len(edges) if len(edges) else 0.0


@torch.no_grad()
def measure_latency(model, features, directed):
    device = features.device
    sync = {"mps": torch.mps.synchronize, "cuda": lambda: torch.cuda.synchronize(device)}.get(device.type)
    model.eval()
    for _ in range(5):
        model(features, directed)
    values = []
    for _ in range(30):
        if sync:
            sync()
        started = time.perf_counter()
        model(features, directed)
        if sync:
            sync()
        values.append((time.perf_counter() - started) * 1000)
    return {"warmup": 5, "samples_ms": values, "median_ms": statistics.median(values),
            "mean_ms": statistics.fmean(values)}


def run_seed(graph, locked_targets, job: Job, config, device_name, root, identity, mark_test, dspar=None):
    started = time.perf_counter()
    method = METHODS[job.method]
    device = torch.device(device_name)
    configure_reproducibility(job.seed, True, config["threads"])
    if identity["timings"] and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    base = fixed_spec()
    fixed_graph = method.graph in {"full", "fixed_forest"}
    target_budget = retained_edge_count(len(graph.edges), job.budget_retention)
    ceilings = graph.cost(base, target_budget)
    ceiling_name = method.cost
    ceiling = math.floor(ceilings[ceiling_name] * config["ceiling_scale"])
    spec = fixed_spec(method.operator)
    teacher_info = search_info = tuning_info = discovery = weight_count = None
    rate = decay = weights = sampler = None
    scoring_seconds = 0.0
    pairs = graph.edges
    final_schedule = config["training"]["final"]

    if method.strategy in {"evolution", "graph_evolution", "random_search"} or method.graph in {"ranked", "forest"}:
        if method.score == "teacher":
            probabilities, teacher_info = teacher(graph, job, config, device, root, identity)
        else:
            probabilities = None
        scoring_start = time.perf_counter()
        scores = edge_scores(method.score, graph.edges, graph.features, job.seed, probabilities)
        space = MaskSpace.build(graph.edges, graph.nodes, scores, job.retention,
                                method.graph in {"forest", "fixed_forest"})
        scoring_seconds = time.perf_counter() - scoring_start
        if method.strategy in {"evolution", "graph_evolution", "random_search"}:
            def evaluate(candidate_pairs, arch, index):
                candidate_edges = symmetric_edge_index(candidate_pairs, graph.nodes).to(device)
                _, fit = train(graph, arch, candidate_edges, (job.seed + 100_000 + index) % 2**32,
                               config["training"]["candidate"], config, device)
                return {"validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                        "validation_loss": fit.best_validation_loss, "training_seconds": fit.training_wall_time_seconds,
                        "epochs": fit.epochs_completed, "best_epoch": fit.best_epoch,
                        "cost_breakdown": graph.cost(arch, len(candidate_pairs))}

            search_info, mask, spec = search(
                space, [base] if method.strategy == "graph_evolution" else list(iter_architecture_specs()),
                evaluate, lambda arch: graph.cost(arch, space.target)[ceiling_name],
                ceiling, job.seed, job.search_budget, config, random_search=method.strategy == "random_search",
                fixed_graph=fixed_graph, selection=method.selection,
            )
            pairs = space.decode(mask)
        else:
            pairs = space.decode(space.mask())
    elif method.strategy == "ugs":
        builder = NonnegativeUGS if job.method == "ugs_local_nonnegative_v1" else UGSTwoLayerGCN
        model = builder(graph.features.size(1), spec.hidden_channels, graph.classes,
                        graph.edges, graph.nodes, spec.dropout).to(device)
        candidate = config["training"]["candidate"]
        large = job.dataset in {"PubMed", "Flickr"}
        mask_config = UGSMaskTrainingConfig(
            learning_rate=candidate["learning_rate"], weight_decay=candidate["weight_decay"],
            max_epochs=candidate["epochs"], patience=candidate["patience"],
            edge_l1=1e-6 if large else 1e-2, weight_l1=1e-3 if large else 1e-2,
        )
        result = discover_ugs_masks(model, graph.features.to(device), *graph.supervision(device),
                                    job.budget_retention, mask_config)
        stops = [(item.round_index, item.numerical_stop_epoch, item.numerical_stop_stage)
                 for item in result.rounds if item.numerical_stop_stage]
        if stops:
            raise ValueError(f"Numerical stop during local UGS mask discovery (round, epoch, stage): {stops}")
        discovery = {"config": asdict(mask_config), "edge_weights_nonnegative": builder is NonnegativeUGS,
                     **result.to_dict()}
        pairs = unique_undirected_edges(model.sparse_edge_index())
        weight_count = int(result.masks.retained_weights)
    else:
        pairs, weights, sampler = sample_pairs(graph, job, job.seed, dspar)
        if method.strategy == "tune":
            tuning_info, hit = tune(graph, job, config, device, root, identity, ceiling, dspar)
            tuning_info = {**tuning_info, "cache_hit": hit}
            winner = tuning_info["archive"][tuning_info["selected_index"]]
            spec = ArchitectureSpec(**{**winner["architecture"], "operators": tuple(winner["architecture"]["operators"])})
            rate, decay = winner["learning_rate"], winner["weight_decay"]

    directed_cpu = symmetric_edge_index(pairs, graph.nodes)
    directed = directed_cpu.to(device)
    structure = graph_structure_metrics(directed_cpu, graph.nodes, len(graph.edges))
    structure["new_isolates"] = structure["isolated_nodes"] - graph.structure["isolated_nodes"]
    structure["extra_components"] = structure["connected_components"] - graph.structure["connected_components"]
    if method.graph in {"forest", "fixed_forest"} and (structure["new_isolates"] or structure["extra_components"]):
        raise ValueError("Protected graph failed connectivity invariant")
    if len(pairs) != retained_edge_count(len(graph.edges), job.retention):
        raise ValueError("Realized graph deviates from the exact requested budget")
    if sampler:
        sampler = DropEdgeSampler(graph.directed.to(device), graph.nodes, job.budget_retention, job.seed)
    costs = graph.cost(spec, len(pairs))
    if method.strategy in {"evolution", "graph_evolution", "random_search", "tune"} and costs[ceiling_name] > ceiling:
        raise ValueError("Selected architecture exceeded declared cost ceiling")
    model, fit = train(graph, spec, directed, job.seed, final_schedule, config, device,
                       rate=rate, decay=decay, sampler=sampler, weights=weights,
                       model=model if discovery is not None else None)
    features = graph.features.to(device)
    with torch.no_grad():
        model.eval()
        logits, embeddings = model.forward_with_embeddings(features, directed)
        if not torch.isfinite(logits).all() or not torch.isfinite(embeddings).all():
            raise ValueError("Nonfinite final model output")
        validation = diagnostics(logits, *(x.to(device) for x in graph.validation), graph.classes)
        energy = normalized_energy(embeddings, graph.edges)
    selection = {"architecture": spec.to_dict(), "edge_hash": tensor_id(directed_cpu),
                 "selector": tuning_info["selector"] if tuning_info else method.selection,
                 "checkpoint_epoch": fit.best_epoch,
                 "cost_definition": ceiling_name, "cost": costs[ceiling_name], "ceiling": ceiling,
                 "candidate": search_info["selected"] if search_info else None}
    latency = measure_latency(model, features, directed) if identity["timings"] else None
    test = None
    if job.stage == "locked":
        mark_test(selection)
        test = diagnostics(logits, *(x.to(device) for x in locked_targets()), graph.classes)
    memory = None
    if identity["timings"]:
        memory = {"process_lifetime_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                  * (1 if sys.platform == "darwin" else 1024),
                  "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    return {
        "split_id": graph.split_id, "dataset_provenance": graph.provenance, "features": graph.feature_statistics,
        "validation": validation, "test": test, "test_reads": int(test is not None),
        "fit": fit.to_dict(), "graph": structure, "baseline_graph": graph.structure,
        "selection": selection, "cost": costs, "training_edges": sampler.retained_unique_edges if sampler else len(pairs),
        "training_graph_cost": graph.cost(spec, sampler.retained_unique_edges) if sampler else costs,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "retained_ugs_weights": weight_count, "ugs_mask_discovery": discovery, "method": asdict(method),
        "search": search_info, "tuning": tuning_info, "teacher": teacher_info, "scoring_seconds": scoring_seconds,
        "dirichlet_energy": energy, "training_seconds": fit.training_wall_time_seconds, "latency": latency,
        "memory": memory, "total_seconds": time.perf_counter() - started,
    }
