"""Shared optional-edge encoding, inference accounting and validation-only search."""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from joint_gnn_search.models.architecture import ArchitectureSpec, revision_guide_macs
from joint_gnn_search.search.architecture import crossover_and_mutate
from joint_gnn_search.search.graph import vary_direct
from joint_gnn_search.search.resource_aware import crowding_distances, non_dominated_fronts, select_population
from joint_gnn_search.sparsification.edges import cosine_edge_scores, retained_edge_count
from joint_gnn_search.sparsification.representations import DirectMaskSpec
from joint_gnn_search.sparsification.topology_aware import build_connectivity_repair_plan


def normalize_scores(scores: Tensor) -> Tensor:
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("Edge scores must be a finite vector")
    if not scores.numel():
        return scores.clone()
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low) if high > low else torch.zeros_like(scores)


def edge_scores(kind: str, edges: Tensor, features: Tensor, seed: int,
                probabilities: Tensor | None = None, chunk_size: int = 8192) -> Tensor:
    """Score only observed edges, with bounded temporary storage."""
    if chunk_size < 1:
        raise ValueError("chunk size must be positive")
    if kind == "random":
        return torch.rand(len(edges), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    if kind == "cosine":
        values = features.detach().cpu().to(torch.float64)
        parts = [cosine_edge_scores(chunk, values) for chunk in edges.split(chunk_size)]
        return normalize_scores(torch.cat(parts))
    if kind != "teacher" or probabilities is None:
        raise ValueError("Expected cosine, random, or a teacher probability matrix")
    probs = probabilities.detach().cpu()
    if (probs.ndim != 2 or probs.shape[0] != len(features) or probs.shape[1] < 2
        or not torch.isfinite(probs).all() or (probs < 0).any()
        or not torch.allclose(probs.sum(dim=1), torch.ones_like(probs[:, 0]), atol=1e-5)):
        raise ValueError("Invalid teacher probabilities")
    return torch.cat([(probs[e[:, 0]] * probs[e[:, 1]]).sum(1) for e in edges.split(chunk_size)])


def inference_cost(spec: ArchitectureSpec, nodes: int, edges: int, features: int, classes: int) -> dict:
    """One forward pass of ConfigurableGNN on a simple undirected graph.

    Includes dense, aggregation and GAT endpoint attention dot products. Bias,
    self-loop insertion, normalization, activations, mean division, softmax,
    attention additions, residual additions and indexing are outside MAC totals.
    """
    if min(nodes, edges, features, classes) < 0:
        raise ValueError("Negative dimensions")
    dense = aggregation = attention = parameters = residual_additions = 0
    width = features
    for i, operator in enumerate(spec.operators):
        last = i == spec.depth - 1
        out = classes if last else spec.hidden_channels
        if operator == "sage":
            dense += 2 * nodes * width * out
            aggregation += 2 * edges * width
            parameters += 2 * width * out + out
        else:
            dense += nodes * width * out
            aggregation += (2 * edges + nodes) * out
            parameters += width * out + out
            if operator == "gat":
                attention += 2 * nodes * out
                parameters += 2 * out
        if not last and i > 0 and spec.residual:
            residual_additions += nodes * out
        width = out
    return {"protocol_v1": revision_guide_macs(spec, nodes, edges),
            "operator_v1": dense + aggregation + attention, "dense_macs": dense,
            "aggregation_mac_equivalents": aggregation, "attention_macs": attention,
            "residual_additions": residual_additions, "parameter_count_estimate": parameters}


@dataclass(frozen=True)
class MaskSpace:
    edges: Tensor
    forest: tuple[int, ...]
    optional: tuple[int, ...]
    add_order: tuple[int, ...]
    remove_order: tuple[int, ...]
    target: int

    @classmethod
    def build(cls, edges: Tensor, nodes: int, scores: Tensor, retention: float, protected: bool):
        pairs = [tuple(pair) for pair in edges.tolist()]
        if pairs != sorted(set(pairs)) or any(not 0 <= u < v < nodes for u, v in pairs):
            raise ValueError("Expected sorted unique canonical observed edges")
        if scores.shape != (len(edges),) or not torch.isfinite(scores).all():
            raise ValueError("Expected one finite score per observed edge")
        forest = build_connectivity_repair_plan(edges, nodes, scores).forest if protected else ()
        target = retained_edge_count(len(edges), retention)
        if target < len(forest):
            raise ValueError(f"Infeasible retention: requested {target} edges, forest needs {len(forest)}")
        excluded = set(forest)
        optional = tuple(i for i in range(len(edges)) if i not in excluded)
        values = scores.tolist()
        order = sorted(range(len(optional)), key=lambda j: (-values[optional[j]], optional[j]))
        reverse = sorted(range(len(optional)), key=lambda j: (values[optional[j]], optional[j]))
        return cls(edges, forest, optional, tuple(order), tuple(reverse), target)

    @property
    def free(self) -> int:
        return self.target - len(self.forest)

    def mask(self, rng: random.Random | None = None) -> tuple[bool, ...]:
        chosen = set(self.add_order[: self.free] if rng is None else rng.sample(range(len(self.optional)), self.free))
        return tuple(index in chosen for index in range(len(self.optional)))

    def repair(self, raw: tuple[bool, ...]) -> tuple[bool, ...]:
        if len(raw) != len(self.optional):
            raise ValueError("Optional mask length mismatch")
        mask = list(raw)
        delta = self.free - sum(mask)
        if delta:
            add = delta > 0
            for index in self.add_order if add else self.remove_order:
                if mask[index] != add:
                    mask[index] = add
                    delta += -1 if add else 1
                    if not delta:
                        break
        return tuple(mask)

    def decode(self, mask: tuple[bool, ...]) -> Tensor:
        if len(mask) != len(self.optional) or sum(mask) != self.free:
            raise ValueError("Invalid optional mask")
        indexes = sorted((*self.forest, *(j for j, take in zip(self.optional, mask) if take)))
        return self.edges[indexes]


def hypervolume(points, reference=(1.0, 1.05)) -> float:
    """Exact two-dimensional minimization hypervolume with a fixed reference."""
    first, second = reference
    best_y, area = second, 0.0
    for x, y in sorted(points):
        if x < first and y < best_y:
            area += (first - x) * (best_y - y)
            best_y = y
    return area


def select_accuracy_band(rows: list[dict], tolerance: float = 0.005) -> dict:
    front = non_dominated_fronts(rows)[0]
    maximum = max(row["validation_accuracy"] for row in front)
    eligible = [row for row in front if row["validation_accuracy"] >= maximum - tolerance - 1e-12]
    return min(eligible, key=lambda row: (row["objectives"][1], -row["validation_accuracy"], row["encoding_signature"]))


def _packed(mask: tuple[bool, ...]) -> str:
    return np.packbits(np.asarray(mask, dtype=np.uint8)).tobytes().hex()


def _diversity(proposals: list[tuple[tuple[bool, ...], tuple[bool, ...], ArchitectureSpec]]) -> dict:
    raw, repaired, architectures = zip(*proposals)
    return {"proposals": len(raw), "optional_masks_before": len(set(raw)),
            "optional_masks_after": len(set(repaired)),
            "architectures": len(set(architectures)),
            "changed_masks": sum(a != b for a, b in zip(raw, repaired))}


def search(space: MaskSpace, architectures: list[ArchitectureSpec], evaluator: Callable,
           cost: Callable, ceiling: int, seed: int, budget: int, config: dict, *,
           random_search: bool = False, fixed_graph: bool = False,
           selection: str = "accuracy_band", track_repair: bool = False) -> tuple[dict, tuple[bool, ...], ArchitectureSpec]:
    """Use existing NSGA-II survival/crowding and variation on feasible chromosomes."""
    started = time.perf_counter()
    rng = random.Random(seed)
    if ceiling <= 0:
        raise ValueError("Search ceiling must be positive")
    architectures = [arch for arch in architectures if cost(arch) <= ceiling]
    if not architectures:
        raise ValueError("No feasible architecture under the cost ceiling")
    if fixed_graph or space.free in (0, len(space.optional)):
        if len(architectures) < budget:
            raise ValueError("Unique candidate budget exceeds the feasible fixed-graph space")
    elif min(space.free, len(space.optional) - space.free) < 12:
        if math.comb(len(space.optional), space.free) * len(architectures) < budget:
            raise ValueError("Unique candidate budget exceeds the feasible graph space")

    allowed = set(architectures)
    rows, population, diversity, proposals = [], [], [], []
    genes, seen = {}, set()
    duplicates, attempts = 0, 0
    repair_bits = parent_bits_reversed = 0
    population_size = config["population_size"]
    ranked = space.mask()

    def parent() -> tuple[tuple[bool, ...], ArchitectureSpec]:
        ranks = {}
        for rank, front in enumerate(non_dominated_fronts(population)):
            crowding = crowding_distances(front)
            ranks.update({id(row): (rank, -crowding[id(row)], row["encoding_signature"]) for row in front})
        aspirants = rng.sample(population, min(config["tournament_size"], len(population)))
        return genes[min(aspirants, key=lambda row: ranks[id(row)])["encoding_signature"]]

    while len(rows) < budget:
        attempts += 1
        if attempts > max(2000, 100 * budget):
            raise RuntimeError("Unique proposal budget could not be reached")
        evolve = not random_search and len(population) >= population_size and attempts % 5 != 0
        if evolve:
            left, left_arch = parent()
            right, right_arch = parent()
            raw = (ranked if fixed_graph or not left else vary_direct(
                DirectMaskSpec(left), DirectMaskSpec(right), rng,
                config["crossover_probability"], config["edge_mutation"],
            ).mask)
            if len(architectures) == 1:
                arch = architectures[0]
            else:
                arch, _ = crossover_and_mutate(left_arch, right_arch, rng,
                    config["crossover_probability"], config["architecture_mutation"])
                if arch not in allowed:
                    arch = rng.choice(architectures)
        else:
            raw = ranked if fixed_graph or attempts == 1 else space.mask(rng)
            arch = rng.choice(architectures)
        mask = space.repair(raw)
        if track_repair:
            repair_bits += sum(x != y for x, y in zip(raw, mask))
            if evolve:
                parent_bits_reversed += sum(a != b and a == c for a, b, c in zip(left, raw, mask))
        proposals.append((raw, mask, arch))
        if len(proposals) == population_size:
            diversity.append(_diversity(proposals))
            proposals = []
        gene = (mask, arch)
        if gene in seen:
            duplicates += 1
            continue
        seen.add(gene)
        packed = _packed(mask)
        signature = hashlib.sha256(f"{packed}:{arch.encode()}".encode()).hexdigest()
        result = evaluator(space.decode(mask), arch, len(rows))
        accuracy = result["validation_accuracy"]
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError("Candidate has invalid validation accuracy")
        row = {**result, "objectives": [1 - accuracy, cost(arch)], "architecture": arch.to_dict(),
               "encoding_signature": signature, "optional_mask_hex": packed,
               "evaluation": len(rows) + 1}
        rows.append(row)
        genes[signature] = gene
        population = select_population(population + [row], population_size)
    if proposals:
        diversity.append(_diversity(proposals))
    front = non_dominated_fronts(rows)[0]
    if selection == "legacy":
        chosen = min(front, key=lambda r: (0.5 * r["objectives"][0] + 0.5 * r["objectives"][1] / ceiling,
                                          r["encoding_signature"]))
    else:
        chosen = select_accuracy_band(rows, config["tolerance"])
    history = []
    for row in rows:
        prefix = rows[:row["evaluation"]]
        history.append({"evaluations": len(prefix), "best_accuracy": max(r["validation_accuracy"] for r in prefix),
                        "hypervolume": hypervolume((r["objectives"][0], r["objectives"][1] / ceiling)
                                                   for r in prefix)})
    mask, arch = genes[chosen["encoding_signature"]]
    return ({"archive": rows, "front": [r["encoding_signature"] for r in front], "selector": selection,
             "selected": chosen["encoding_signature"], "ceiling": ceiling, "forests": list(space.forest),
             "minimum_cost": min(front, key=lambda r: r["objectives"][1])["encoding_signature"],
             "maximum_accuracy": max(front, key=lambda r: r["validation_accuracy"])["encoding_signature"],
             "seconds": time.perf_counter() - started, "duplicate_proposals": duplicates,
             "unique_evaluations": len(rows), "diversity": diversity, "validation_trace": history,
             **({"repair_bits": repair_bits, "parent_bits_reversed": parent_bits_reversed} if track_repair else {})}, mask, arch)
