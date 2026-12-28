"""Versioned, outcome-blind job planning for the journal extension."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from joint_gnn_search.sparsification.edges import retained_edge_count

ROOT = Path(__file__).resolve().parents[3]
VERSION = "extension_v1"
PILOT_OUTPUT = ROOT / "results/extension_pilot"
# Observed edge counts and forest sizes. Checked against the actual graph before fitting.
DATASETS = {
    "Cora": (2708, 5278, 2630),
    "CiteSeer": (3327, 4552, 2889),
    "PubMed": (19717, 44324, 19716),
    "Flickr": (89250, 449878, 89249),
    "ogbn-arxiv": (169343, 1157799, None),
    "Synthetic": (24, 45, 22),
}
RETENTIONS = (1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1)


@dataclass(frozen=True)
class Method:
    strategy: str
    graph: str = "full"
    score: str = "cosine"
    operator: str = "gcn"
    cost: str = "operator_v1"
    selection: str = "accuracy_band"


METHODS = {
    "fixed_gcn": Method("fixed"),
    "fixed_gat": Method("fixed", operator="gat"),
    "fixed_sage": Method("fixed", operator="sage"),
    "tuned_gcn": Method("tune"),
    "tuned_gat": Method("tune", operator="gat"),
    "tuned_sage": Method("tune", operator="sage"),
    "random_pruning": Method("tune", "random"),
    "dropedge": Method("tune", "dropedge"),
    "ugs_local_raw_v1": Method("ugs", "ugs"),
    "ugs_local_nonnegative_v1": Method("ugs", "ugs"),
    "ugs_official_reference": Method("external", "ugs"),
    "dspar_exact_budget_local": Method("fixed", "dspar"),
    "random_fixed": Method("fixed", "random"),
    "cosine_ranked": Method("fixed", "ranked"),
    "cosine_ranked_forest": Method("fixed", "forest"),
    "learned_ranked": Method("fixed", "ranked", "teacher"),
    "learned_ranked_forest": Method("fixed", "forest", "teacher"),
    "architecture_only": Method("evolution", "full"),
    "graph_only": Method("graph_evolution", "forest"),
    "joint_without_repair": Method("evolution", "unrepaired"),
    "cosine_joint_legacy_selection": Method("evolution", "forest", cost="protocol_v1", selection="legacy"),
    "cosine_joint_protocol": Method("evolution", "forest", cost="protocol_v1"),
    "cosine_joint_operator": Method("evolution", "forest"),
    "learned_joint_protocol": Method("evolution", "forest", "teacher", cost="protocol_v1"),
    "learned_forest_joint_nsga2": Method("evolution", "forest", "teacher"),
    "learned_joint_random": Method("random_search", "forest", "teacher"),
    "cosine_joint_random": Method("random_search", "forest"),
    "learned_fixed_graph_architecture": Method("evolution", "fixed_forest", "teacher"),
}
FAMILIES = {
    "joint_vs_baselines": (
        ("learned_forest_joint_nsga2", "tuned_gcn"),
        ("learned_forest_joint_nsga2", "tuned_gat"),
        ("learned_forest_joint_nsga2", "tuned_sage"),
        ("learned_forest_joint_nsga2", "random_pruning"),
        ("learned_forest_joint_nsga2", "dropedge"),
    ),
    "cosine_joint_vs_baselines": tuple(("cosine_joint_operator", baseline) for baseline in (
        "tuned_gcn", "tuned_gat", "tuned_sage", "random_pruning", "dropedge"
    )),
    "local_ugs": (
        ("learned_forest_joint_nsga2", "ugs_local_nonnegative_v1"),
    ),
    "local_dspar": (
        ("learned_forest_joint_nsga2", "dspar_exact_budget_local"),
    ),
    "forest_vs_heuristics": tuple(("learned_ranked_forest", name) for name in (
        "random_fixed", "cosine_ranked", "cosine_ranked_forest", "learned_ranked", "dspar_exact_budget_local"
    )),
    "scoring": (
        ("learned_forest_joint_nsga2", "cosine_joint_operator"),
        ("learned_joint_protocol", "cosine_joint_protocol"),
    ),
    "evolution_vs_random": (
        ("learned_forest_joint_nsga2", "learned_joint_random"),
        ("cosine_joint_operator", "cosine_joint_random"),
    ),
    "optional_edge_search": (
        ("learned_forest_joint_nsga2", "learned_fixed_graph_architecture"),
        ("learned_forest_joint_nsga2", "learned_ranked_forest"),
        ("cosine_joint_operator", "graph_only"),
        ("cosine_joint_operator", "architecture_only"),
    ),
    "repair": (("cosine_joint_operator", "joint_without_repair"),),
    "objective": (
        ("learned_forest_joint_nsga2", "learned_joint_protocol"),
        ("cosine_joint_operator", "cosine_joint_protocol"),
    ),
}


def fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Job:
    tier: int
    stage: str
    dataset: str
    method: str
    retention: float
    budget_retention: float
    seed: int
    search_budget: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def key(self) -> str:
        return f"t{self.tier}-{self.dataset.lower()}-{self.method}-r{self.budget_retention:g}-s{self.seed}"


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    required = {"version", "population_size", "tournament_size", "crossover_probability",
                "architecture_mutation", "edge_mutation", "tolerance", "tuning_seed",
                "threads", "training", "tiers", "ceiling_scale"}
    if not isinstance(config, dict) or set(config) - {"tuning_selection"} != required or config["version"] != VERSION:
        raise ValueError("Unsupported extension config fields or version")
    if config.get("tuning_selection", "max_accuracy") not in {"max_accuracy", "accuracy_band"}:
        raise ValueError("Unknown tuning selection rule")
    for key in ("population_size", "tournament_size", "tuning_seed", "threads"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"Invalid positive integer {key}")
    if config["tournament_size"] > config["population_size"]:
        raise ValueError("Tournament cannot exceed population")
    if not isinstance(config["ceiling_scale"], (int, float)) or not 0 < config["ceiling_scale"] <= 2:
        raise ValueError("ceiling_scale must be in (0, 2]")
    for key in ("crossover_probability", "architecture_mutation", "edge_mutation", "tolerance"):
        if not isinstance(config[key], (float, int)) or not 0 <= config[key] <= 1:
            raise ValueError(f"Invalid probability or tolerance {key}")
    if set(config["training"]) != {"candidate", "final", "teacher"}:
        raise ValueError("Expected candidate, final and teacher schedules")
    for schedule in config["training"].values():
        if set(schedule) != {"epochs", "patience", "learning_rate", "weight_decay"}:
            raise ValueError("Unexpected training schedule fields")
        if any(type(schedule[k]) is not int or schedule[k] < 1 for k in ("epochs", "patience")):
            raise ValueError("Invalid training epochs or patience")
        if any(not math.isfinite(schedule[k]) for k in ("learning_rate", "weight_decay")) or (
            schedule["learning_rate"] <= 0 or schedule["weight_decay"] < 0
        ):
            raise ValueError("Invalid learning rate or weight decay")
    if not isinstance(config["tiers"], dict) or not config["tiers"]:
        raise ValueError("Configure at least one tier")
    seed_groups = {}
    jobs = plan(config)
    if len({job.key for job in jobs}) != len(jobs):
        raise ValueError("Duplicate jobs")
    for job in jobs:
        seed_groups.setdefault(job.stage, set()).add(job.seed)
    if seed_groups.get("pilot", set()) & seed_groups.get("locked", set()):
        raise ValueError("Pilot and locked seeds must be distinct")
    return config


def feasibility(dataset: str, retention: float, *, protected: bool = True) -> dict[str, Any]:
    nodes, edges, forest = DATASETS[dataset]
    target = retained_edge_count(edges, retention)
    if not protected or forest is not None and target >= forest:
        status = "feasible"
    elif forest is None:
        status = "verify_at_load"
    else:
        status = "infeasible"
    return {
        "dataset": dataset, "nodes": nodes, "original_edges": edges, "forest_edges": forest,
        "retention": retention, "target_edges": target, "feasibility": status,
        "minimum_retention": forest / edges if forest is not None else None,
        "maximum_sparsity": 1 - forest / edges if forest is not None else None,
    }


def plan(config: dict[str, Any]) -> list[Job]:
    jobs = []
    for tier, group in sorted(config["tiers"].items()):
        if type(tier) is not int or tier not in (1, 2, 3, 4, 5):
            raise ValueError("Tier must be an integer between 1 and 5")
        if set(group) != {"stage", "datasets", "methods", "seeds", "retentions", "budget"}:
            raise ValueError(f"Invalid fields in tier {tier}")
        stage = group["stage"]
        if stage not in {"pilot", "locked"}:
            raise ValueError("Tier must declare pilot or locked mode")
        budget = group["budget"]
        if type(budget) is not int or budget < config["population_size"]:
            raise ValueError("Budget must accommodate the population")
        if any(not isinstance(group[k], list) or not group[k] for k in
               ("seeds", "methods", "datasets", "retentions")):
            raise ValueError("Expected nonempty tier lists")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in group["seeds"]):
            raise ValueError("Invalid seed list")
        for dataset in group["datasets"]:
            if dataset not in DATASETS or (dataset == "Synthetic" and stage != "pilot"):
                raise ValueError(f"Unsupported dataset {dataset} for {stage}")
            for retention in group["retentions"]:
                if not isinstance(retention, (int, float)) or not 0 < retention <= 1:
                    raise ValueError("Retention must be in (0, 1]")
                for name in group["methods"]:
                    method = METHODS.get(name)
                    if method is None:
                        raise ValueError(f"Unknown method {name}")
                    realized = 1.0 if method.graph in {"full", "dropedge"} else retention
                    status = feasibility(dataset, realized, protected=method.graph in {
                        "forest", "fixed_forest"
                    })["feasibility"]
                    if method.strategy == "graph_evolution" and config["ceiling_scale"] < 1 and status == "feasible":
                        status = "infeasible_fixed_architecture_ceiling"
                    if method.strategy == "external":
                        status = "external_reference_required"
                    # The auditable optimized arXiv backend lives in scripts/arxiv_study.py.
                    if dataset == "ogbn-arxiv":
                        status = "existing_arxiv_runner_required"
                    fits = 1 if method.strategy in {"fixed", "ugs", "external"} else budget
                    jobs.extend(Job(tier, stage, dataset, name, realized, retention, seed, fits, status)
                                for seed in group["seeds"])
    return jobs


def matrix_rows(config: dict[str, Any], jobs: list[Job]) -> list[dict[str, Any]]:
    rows = []
    for job in jobs:
        method = METHODS[job.method]
        rows.append({
            **job.to_dict(), "protocol": VERSION, "job_id": job.key, "cost_definition": method.cost,
            "split": {"Flickr": "official", "ogbn-arxiv": "official_time",
                      "Synthetic": "synthetic"}.get(job.dataset, "public"),
            "edge_target": retained_edge_count(DATASETS[job.dataset][1], job.retention),
            "candidate_epochs": config["training"]["candidate"]["epochs"] if job.search_budget > 1 else 0,
            "final_epochs": config["training"]["final"]["epochs"],
            "teacher_required": method.score == "teacher",
            "expected_artifact": f"runs/{job.key}.json",
            "historical_reuse": "context_only",
            "ceiling_scale": config["ceiling_scale"], "estimated_runtime_seconds": None,
        })
    return rows
