"""Validation-only Cora optimization jobs and exact prior-checkpoint reproduction."""

from __future__ import annotations

import hashlib
import io
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from joint_gnn_search.config import TrainingConfig
from joint_gnn_search.experiments.extension_fit import fixed_spec, load_graph, tensor_id
from joint_gnn_search.experiments.extension_protocol import ROOT, fingerprint
from joint_gnn_search.experiments.extension_records import (
    atomic_bytes, exclusive, now, read_json, stable_environment, write_csv, write_json,
)
from joint_gnn_search.experiments.extension_search import MaskSpace, edge_scores
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import ArchitectureSpec, ConfigurableGNN, iter_architecture_specs
from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index
from joint_gnn_search.training.distillation import TrainingDistillation
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import fit_with_validation

OUTPUT = ROOT / "results/extension_optimization_pilot"
CONFIG = ROOT / "configs/extension/optimization/cora_v1.yaml"
PRIOR = ROOT / "results/extension_pilot"
GCN, COSINE, RANK, ARCH, RANDOM, JOINT = (
    "tuned_gcn", "cosine_joint_operator", "learned_ranked_forest",
    "learned_fixed_graph_architecture", "learned_joint_random", "learned_forest_joint_nsga2",
)
KD_ROLES = ("small_full", "ranked_small", "ranked_arch", "joint")


class FixedGCNSpec(ArchitectureSpec):
    """Explicit fixed-width GCN controls outside the unchanged search grammar."""

    def __post_init__(self):
        if not (self.operators == ("gcn", "gcn") and self.hidden_channels in {8, 24, 48}
                and self.dropout in {0.0, 0.3, 0.5} and not self.residual):
            super().__post_init__()


def specification(data):
    return FixedGCNSpec(tuple(data["operators"]), data["hidden_channels"], data["dropout"], data["residual"])


def model_for(graph, spec):
    return ConfigurableGNN(graph.features.size(1), graph.classes, spec)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(config, controls):
    rows = []
    for seed in config["seeds"]:
        def add(phase, label, retention=None, temperature=None, weight=None, candidates=0):
            rows.append({"phase": phase, "role": label, "seed": seed, "retention": retention,
                         "temperature": temperature, "kd_weight": weight, "candidate_budget": candidates})

        for label in (*controls, "accuracy_tuned_full_gcn"):
            add("frontier", label, 1.0)
        for method in (GCN, COSINE, RANK, ARCH, RANDOM, JOINT):
            add("replay", method, 1.0 if method == GCN else 0.7)
        add("teacher", "previous_teacher_reconstructed", 1.0)
        for role in ("nsga_arch", "ranked_arch", "small_gcn"):
            for retention in config["retentions"]:
                add("retention", role, retention)
        for role in KD_ROLES:
            for temperature, weight in config["kd_grid"]:
                add("distillation", role, 1.0 if role == "small_full" else 0.7, temperature, weight)
        for method in (JOINT, RANDOM, ARCH):
            for retention in config["search_retentions"]:
                add("matched_search", method, retention, candidates=config["candidate_budget"])
        for role in ("accuracy_tuned", "matched_cost", "distilled_full", "original_cosine", "original_nsga",
                     "ranked_arch", "ranked_arch_kd", "random", "combined"):
            add("combined", role)
    rows.append({"phase": "frontier_tuning", "role": "shared_tuning_grid", "seed": config["tuning_seed"],
                 "retention": 1.0, "candidate_budget": config["candidate_budget"]})
    return rows


def load_prior(graph, config):
    manifest = read_json(PRIOR / "manifest.json")
    prior_config = manifest["configuration"]
    if sorted(prior_config["tiers"]["2"]["seeds"]) != config["seeds"]:
        raise ValueError("Previous pilot seed schedule differs")
    records = {}
    for seed in config["seeds"]:
        for name in (GCN, COSINE, RANK, ARCH, RANDOM, JOINT):
            path = PRIOR / "runs" / f"t2-cora-{name}-r0.7-s{seed}.json"
            row = read_json(path)
            check = {k: v for k, v in row.items() if k != "record_hash"}
            if (row["record_hash"] != fingerprint(check) or row["identity"] != manifest["identity"]
                or row["dataset_id"] != graph.dataset_id or row["split_id"] != graph.split_id
                or row["job"]["stage"] != "pilot" or row["test"] is not None or row["test_reads"] != 0):
                raise ValueError(f"Incompatible previous validation record: {path}")
            records[name, seed] = row
    return prior_config, records


def previous_parameters(row, pilot):
    architecture = row["selection"]["architecture"]
    if row["tuning"]:
        best = row["tuning"]["archive"][row["tuning"]["selected_index"]]
        return architecture, best["learning_rate"], best["weight_decay"]
    return architecture, pilot["training"]["final"]["learning_rate"], pilot["training"]["final"]["weight_decay"]


def reference_controls(config, pilot, prior):
    controls = {
        f"width_{width}": (FixedGCNSpec(("gcn", "gcn"), width, config["reference_dropout"], False).to_dict(),
                           config["reference_rate"], config["reference_decay"])
        for width in config["widths"]
    }
    for (method, seed), row in sorted(prior.items()):
        params = previous_parameters(row, pilot)
        if set(params[0]["operators"]) == {"gcn"} and fingerprint(params) not in {fingerprint(v) for v in controls.values()}:
            name = "previous_tuned" if method == GCN else f"full_clone_{method}_{seed}"
            controls[name] = params
    return controls


def mask_stats(first, final):
    first, final = np.asarray(first, dtype=bool), np.asarray(final, dtype=bool)
    union = (first | final).sum()
    changed = int((first != final).sum())
    return {"optional_jaccard": float((first & final).sum() / union) if union else 1.0,
            "optional_hamming": changed / len(first) if len(first) else 0.0,
            "changed_optional_edges": changed}


def archived_mask(archive_row, size):
    return np.unpackbits(np.frombuffer(bytes.fromhex(archive_row["optional_mask_hex"]), dtype=np.uint8), count=size).astype(bool)


class Pilot:
    def __init__(self, root, config, device):
        self.root = root.resolve()
        if not self.root.is_relative_to(OUTPUT.resolve()):
            raise ValueError(f"Use {OUTPUT} or a dedicated subdirectory")
        if config["dataset"] != "Cora" or config["seeds"] != [9101, 9102, 9103]:
            raise ValueError("The development pilot requires the original Cora seeds")
        self.config, self.device = config, torch.device(device)
        torch.set_num_threads(config["threads"])
        self.graph, _ = load_graph(config["dataset"])
        self.pilot, self.prior = load_prior(self.graph, config)
        self.controls = reference_controls(config, self.pilot, self.prior)
        self.features = self.graph.features.to(self.device)
        self.supervision = self.graph.supervision(self.device)
        self.root.mkdir(parents=True, exist_ok=True)
        environment = stable_environment(device)
        environment["torch_threads"] = config["threads"]
        import subprocess

        try:
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"] if environment["platform"].startswith("macOS") else ["lscpu"]
            cpu_info = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
            environment["cpu_model"] = next((line.split(":", 1)[1].strip() for line in cpu_info.splitlines()
                                             if line.startswith("Model name:")), cpu_info.splitlines()[0])
        except (OSError, IndexError, subprocess.SubprocessError):
            environment["cpu_model"] = environment.get("processor")
        self.identity = fingerprint({"config": config, "dataset_id": self.graph.dataset_id,
                                     "prior_records": sorted(r["record_hash"] for r in self.prior.values()),
                                     "environment": environment})
        protocol = self.root / "protocol.json"
        if protocol.exists():
            if read_json(protocol)["fingerprint"] != self.identity:
                raise ValueError("Configuration, dataset, prior records or device changed; use a new directory")
        else:
            write_json(protocol, {"fingerprint": self.identity, "configuration": config,
                                 "validation_only": True, "graph": self.graph.provenance,
                                 "old_manifest": self.pilot, "fixed_controls": self.controls,
                                 "gcn_tuning": "20 evenly stratified width assignments, homogeneous trials; select max validation accuracy",
                                 "small_gcn_rule": "Closest full two-layer width-sweep cost to old NSGA-II mean, independent of accuracy",
                                 "competitive_cost_rule": "Highest mean validation among full GCNs at or below old NSGA-II mean MACs",
                                 "shared_selection": "Max mean validation, then lowest mean MACs within 0.5 pp; ties use stable group label",
                                 "combined": "Freeze common retention using nsga_arch retention sweep; choose lowest-MAC near-best common KD setting from fixed-70% joint student grid",
                                 "search": "Three separately budgeted 20-fit methods at each retention; unchanged 250.286M ceiling and archived 70% controls",
                                 "latency": "Standard model forwards without new normalization cache; 500 prepared and 100 raw-graph E2E passes in five blocks",
                                 "execution_gate": "Frontier, replay/latency, retention, KD, combined, then optional matched retention search"})
            write_json(self.root / "environment.json", environment)
            write_json(self.root / "resolved_configs/configuration.json", config)
            write_json(self.root / "resolved_configs/previous_pilot.json", self.pilot)
            write_csv(self.root / "experiment_matrix.csv", matrix(config, self.controls))
        self._teachers = {}
        self._spaces = {}

    def event(self, payload):
        with exclusive(self.root / "execution_logs/.lock"):
            with (self.root / "execution_logs/events.jsonl").open("a") as handle:
                handle.write(json.dumps({"time": now(), **payload}, allow_nan=False) + "\n")

    def train(self, arch, pairs, seed, schedule, rate, decay, kd=None):
        configure_reproducibility(seed, True, self.config["threads"])
        model = model_for(self.graph, specification(arch)).to(self.device)
        edge_index = symmetric_edge_index(pairs, self.graph.nodes).to(self.device)
        fit = fit_with_validation(
            model, self.features, edge_index, *self.supervision, self.graph.classes,
            TrainingConfig(learning_rate=rate, weight_decay=decay, max_epochs=schedule["epochs"],
                           patience=schedule["patience"], seeds=[seed]), training_objective=kd,
        )
        if not np.isfinite(fit.best_validation_loss):
            raise ValueError("Nonfinite validation loss")
        return model, fit, edge_index

    def fit(self, role, seed, arch, pairs, rate, decay, temperature=1, kd_weight=0.0, *, stage):
        schedule = self.pilot["training"]["final"]
        teacher = self.teacher(seed) if kd_weight else None
        recipe = {"protocol": self.identity, "seed": seed, "architecture": arch, "undirected_graph": tensor_id(pairs),
                  "optimizer": {"rate": rate, "decay": decay}, "schedule": schedule,
                  "temperature": temperature, "kd_weight": kd_weight, "teacher": teacher["id"] if teacher else None}
        key = fingerprint(recipe)
        meta = self.root / "checkpoints" / f"{key}.json"
        binary = meta.with_suffix(".pt")
        with exclusive(meta.with_suffix(".lock")):
            reused = meta.exists()
            if reused:
                result = read_json(meta)
                if result["id"] != key or result["checkpoint_sha256"] != digest(binary):
                    raise ValueError(f"Invalid cached fit: {role}, {seed}")
            else:
                self.event({"stage": stage, "role": role, "seed": seed, "status": "start", "id": key})
                begun = time.perf_counter()
                try:
                    objective = TrainingDistillation(teacher["logits"][self.graph.training[0]], temperature, kd_weight).to(
                        self.device) if teacher else None
                    net, fit, edge_index = self.train(arch, pairs, seed, schedule, rate, decay, objective)
                    state = {name: value.detach().cpu() for name, value in net.state_dict().items()}
                    data = io.BytesIO()
                    torch.save({"model": state, "pairs": pairs}, data)
                    atomic_bytes(binary, data.getvalue())
                    costs = self.graph.cost(specification(arch), len(pairs))
                    structure = graph_structure_metrics(edge_index, self.graph.nodes, len(self.graph.edges))
                    result = {**recipe, "id": key, "validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                              "validation_loss": fit.best_validation_loss, "best_epoch": fit.best_epoch,
                              "epochs": fit.epochs_completed, "fit_seconds": fit.training_wall_time_seconds,
                              "job_seconds": time.perf_counter() - begun, "parameters": sum(p.numel() for p in net.parameters()),
                              "unique_edges": len(pairs), "directed_edges": edge_index.size(1),
                              "directed_messages_by_layer": [
                                  (edge_index.size(1) + (self.graph.nodes if op != "sage" else 0))
                                  * (4 if op == "gat" and i < len(arch["operators"]) - 1 else 1)
                                  for i, op in enumerate(arch["operators"])],
                              "components": structure["connected_components"],
                              "new_isolates": structure["isolated_nodes"] - self.graph.structure["isolated_nodes"],
                              "checkpoint_sha256": hashlib.sha256(data.getbuffer()).hexdigest(), **costs}
                    write_json(meta, result)
                except Exception as error:
                    self.event({"stage": stage, "role": role, "seed": seed, "status": "failed",
                                "id": key, "error": str(error)})
                    raise
        alias = {**result, "stage": stage, "role": role}
        write_json(self.root / "observations" / stage / f"{role}-{seed}.json", alias)
        self.event({"stage": stage, "role": role, "seed": seed, "id": key,
                    "status": "reused_fit" if reused else "completed_fit"})
        return alias

    def tune_frontier(self):
        path = self.root / "frontier_tuning.json"
        if path.exists():
            cached = read_json(path)
            if cached["protocol"] != self.identity:
                raise ValueError("Incompatible frontier tuning cache")
            return cached
        cap = self.graph.cost(fixed_spec(), retained_edge_count(len(self.graph.edges), 0.7))["operator_v1"]
        options = [a for a in iter_architecture_specs() if set(a.operators) == {"gcn"}]
        options.extend(FixedGCNSpec(("gcn", "gcn"), width, dropout, False)
                       for width in (8, 24, 48) for dropout in (0.0, 0.3, 0.5))
        eligible = [a for a in options if self.graph.cost(a, len(self.graph.edges))["operator_v1"] <= cap]
        widths = sorted({a.hidden_channels for a in eligible})
        rng = random.Random(self.config["tuning_seed"])
        pools = {width: [(a.to_dict(), lr, wd) for a in eligible if a.hidden_channels == width
                         for lr in (0.005, 0.01, 0.02) for wd in (0.0005, 0.005)]
                 for width in widths}
        for pool in pools.values():
            rng.shuffle(pool)
        grid = [pools[widths[i % len(widths)]].pop() for i in range(self.config["candidate_budget"])]
        trials = []
        begun = time.perf_counter()
        for i, (arch, rate, decay) in enumerate(grid):
            candidate_seed = self.config["tuning_seed"] + i
            trial_path = self.root / "observations/frontier_tuning" / f"trial-{i:02d}.json"
            if trial_path.exists():
                trials.append(read_json(trial_path))
                continue
            self.event({"stage": "frontier_tuning", "seed": candidate_seed, "trial": i, "status": "start"})
            try:
                _, fit, _ = self.train(arch, self.graph.edges, candidate_seed, self.pilot["training"]["candidate"], rate, decay)
            except Exception as error:
                self.event({"stage": "frontier_tuning", "seed": candidate_seed, "trial": i,
                            "status": "failed", "error": str(error)})
                raise
            trial = {"architecture": arch, "rate": rate, "decay": decay, "seed": candidate_seed,
                     "validation_accuracy": fit.frozen_validation_metrics["accuracy"],
                     "validation_loss": fit.best_validation_loss, "seconds": fit.training_wall_time_seconds,
                     "operator_v1": self.graph.cost(specification(arch), len(self.graph.edges))["operator_v1"]}
            write_json(trial_path, trial)
            trials.append(trial)
        winner = min(trials, key=lambda v: (-v["validation_accuracy"], v["operator_v1"], v["validation_loss"]))
        outcome = {"protocol": self.identity, "winner": winner, "trials": trials,
                   "seconds": sum(t["seconds"] for t in trials), "invocation_seconds": time.perf_counter() - begun, "ceiling": cap}
        write_json(path, outcome)
        return outcome

    def frontier(self):
        controls = dict(self.controls)
        winner = self.tune_frontier()["winner"]
        controls["accuracy_tuned_full_gcn"] = (winner["architecture"], winner["rate"], winner["decay"])
        for role, (arch, rate, decay) in controls.items():
            for seed in self.config["seeds"]:
                self.fit(role, seed, arch, self.graph.edges, rate, decay, stage="frontier")

    def teacher(self, seed):
        if seed in self._teachers:
            return self._teachers[seed]
        previous = self.prior[RANK, seed]["teacher"]
        reference = PRIOR / "teacher-cache" / f"{previous['teacher_artifact_id']}.npz"
        recipe = {"protocol": self.identity, "seed": seed, "prior_softmax_file_sha256": digest(reference),
                  "architecture": fixed_spec().to_dict(), "schedule": self.pilot["training"]["teacher"]}
        key = fingerprint(recipe)
        path = self.root / "teachers" / f"{key}.pt"
        with exclusive(path.with_suffix(".lock")):
            if path.exists():
                receipt = read_json(path.with_suffix(".json"))
                if receipt["sha256"] != digest(path):
                    raise ValueError("Incompatible teacher cache checksum")
                cached = torch.load(path, map_location="cpu", weights_only=True)
                if fingerprint(cached["recipe"]) != fingerprint(recipe):
                    raise ValueError("Incompatible teacher cache identity")
            else:
                schedule = recipe["schedule"]
                self.event({"stage": "teacher", "seed": seed, "status": "start"})
                start = time.perf_counter()
                model, fit, directed = self.train(recipe["architecture"], self.graph.edges, seed, schedule,
                                                  schedule["learning_rate"], schedule["weight_decay"])
                model.requires_grad_(False).eval()
                with torch.inference_mode():
                    logits = model(self.features, directed).cpu()
                with np.load(reference, allow_pickle=False) as old:
                    original = torch.from_numpy(old["probabilities"])
                probabilities = logits.softmax(1)
                difference = float((probabilities - original).abs().max())
                if not torch.allclose(probabilities, original, atol=2e-5, rtol=2e-5):
                    self.event({"stage": "teacher", "seed": seed, "status": "failed", "difference": difference})
                    raise ValueError(f"Regenerated teacher disagrees with original validation-only cache: {difference}")
                cached = {"recipe": recipe, "id": key, "logits": logits,
                          "checkpoint": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                          "verified_probability_max_difference": difference, "validation": fit.frozen_validation_metrics["accuracy"],
                          "seconds": time.perf_counter() - start, "best_epoch": fit.best_epoch}
                blob = io.BytesIO()
                torch.save(cached, blob)
                atomic_bytes(path, blob.getvalue())
                write_json(path.with_suffix(".json"), {"sha256": digest(path), "recipe": recipe})
                self.event({"stage": "teacher", "seed": seed, "status": "complete", "seconds": cached["seconds"]})
        self._teachers[seed] = cached
        return cached

    def space(self, seed, retention):
        if seed not in self._spaces:
            probs = self.teacher(seed)["logits"].softmax(1)
            start = time.perf_counter()
            scores = edge_scores("teacher", self.graph.edges, self.graph.features, seed, probs)
            scoring = time.perf_counter() - start
            start = time.perf_counter()
            base = MaskSpace.build(self.graph.edges, self.graph.nodes, scores, 0.7, True)
            self._spaces[seed] = (base, scoring, time.perf_counter() - start)
        base, scoring, forest = self._spaces[seed]
        target = retained_edge_count(len(base.edges), retention)
        if target < len(base.forest):
            raise ValueError("Retention is below the protected forest")
        return replace(base, target=target), scoring, forest

    def archived_graph(self, row):
        method, seed = row["job"]["method"], row["job"]["seed"]
        if method == GCN:
            pairs = self.graph.edges
        elif row["search"]:
            search = row["search"]
            item = next(r for r in search["archive"] if r["encoding_signature"] == search["selected"])
            forest = set(search["forests"])
            optional = [i for i in range(len(self.graph.edges)) if i not in forest]
            mask = archived_mask(item, len(optional))
            pairs = self.graph.edges[sorted(forest | {i for i, keep in zip(optional, mask) if keep})]
        else:
            space, _, _ = self.space(seed, 0.7)
            pairs = space.decode(space.mask())
        if tensor_id(symmetric_edge_index(pairs, self.graph.nodes)) != row["selection"]["edge_hash"]:
            raise ValueError("Reconstructed selected graph does not match archived graph hash")
        return pairs

    def replay(self):
        architectures, masks = [], []
        for seed in self.config["seeds"]:
            self.teacher(seed)
            for method in (GCN, COSINE, RANK, ARCH, RANDOM, JOINT):
                original = self.prior[method, seed]
                arch, rate, decay = previous_parameters(original, self.pilot)
                pairs = self.archived_graph(original)
                row = self.fit(method, seed, arch, pairs, rate, decay, stage="replay")
                if abs(row["validation_accuracy"] - original["validation"]["accuracy"]) > 1e-6:
                    raise ValueError(f"Checkpoint reproduction differs on {method} seed {seed}")
                architectures.append({**row, "previous_validation_accuracy": original["validation"]["accuracy"],
                                      "previous_search_seconds": (original["search"] or {}).get("seconds"),
                                      "previous_population": self.pilot["population_size"] if original["search"] else None,
                                      "previous_candidate_budget": original["job"]["search_budget"],
                                      "previous_selector": original["selection"]["selector"]})
                archive = original["search"]
                if archive:
                    width = len(self.graph.edges) - len(archive["forests"])
                    initial = archived_mask(archive["archive"][0], width)
                    selected = next(r for r in archive["archive"] if r["encoding_signature"] == archive["selected"])
                    decoded = archived_mask(selected, width)
                    masks.append({"stage": "replay", "method": method, "seed": seed,
                                  **mask_stats(initial, decoded), "unique_evaluations": len(archive["archive"]),
                                  "unique_candidate_masks": len({r["optional_mask_hex"] for r in archive["archive"]}),
                                  "unique_architectures": len({fingerprint(r["architecture"]) for r in archive["archive"]}),
                                  "proposals_changed_by_repair": sum(r["changed_masks"] for r in archive["diversity"]),
                                  "repair_reversed_bits": None, "repair_bit_note": "Previously logged changed proposals, not bit-level repairs",
                                  "proposal_window_diversity": archive["diversity"]})
        write_csv(self.root / "selected_architectures.csv", architectures)
        write_csv(self.root / "mask_diversity.csv", masks)

    def observations(self, stage):
        return [read_json(p) for p in sorted((self.root / "observations" / stage).glob("*.json"))]

    def checkpoint_model(self, row):
        path = self.root / "checkpoints" / f"{row['id']}.pt"
        if digest(path) != row["checkpoint_sha256"]:
            raise ValueError("Checkpoint does not match its recorded checksum")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = model_for(self.graph, specification(row["architecture"])).to(self.device)
        model.load_state_dict(saved["model"])
        return model.eval(), saved["pairs"]
