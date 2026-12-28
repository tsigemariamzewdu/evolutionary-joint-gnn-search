"""Inference-only benchmark with interleaved independently trained checkpoints."""

from __future__ import annotations

import gc
import random
import time
from statistics import fmean, median, stdev

import numpy as np
import torch

from joint_gnn_search.experiments.extension_protocol import fingerprint
from joint_gnn_search.experiments.extension_records import read_json, write_csv, write_json
from joint_gnn_search.sparsification.edges import symmetric_edge_index


def prepare_verified_pairs(pairs, nodes, device):
    """Expand an already validated unique-pair mask without redoing de-duplication."""
    entries = torch.cat((pairs, pairs.flip((1,))), dim=0)
    order = torch.argsort(entries[:, 0] * nodes + entries[:, 1])
    return entries[order].t().contiguous().to(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def measure_block(operation, device, count, clock=time.perf_counter_ns, sync=synchronize):
    samples = []
    for _ in range(count):
        sync(device)
        start = clock()
        operation()
        sync(device)
        samples.append((clock() - start) / 1_000_000)
    return samples


def timing_statistics(samples):
    center = median(samples)
    return {"mean_ms": fmean(samples), "median_ms": center,
            "sd_ms": stdev(samples) if len(samples) > 1 else 0.0,
            "p95_ms": float(np.percentile(samples, 95)), "graphs_per_second": 1000 / center,
            "samples": len(samples)}


def per_seed_timing(values):
    """Deliberately aggregate per-model medians rather than pooling passes."""
    return {"median_seed_ms": median(row["median_ms"] for row in values),
            "mean_seed_p95_ms": fmean(row["p95_ms"] for row in values),
            "model_seeds": len({row["seed"] for row in values})}


@torch.inference_mode()
def benchmark(pilot, rows, batch):
    unique = {row["id"]: row for row in rows}
    config = pilot.config["timing"]
    identity = fingerprint({"models": sorted(unique), "config": config, "protocol": pilot.identity})
    path = pilot.root / "benchmarks" / f"{batch}.json"
    raw_path = path.with_suffix(".csv")
    if path.exists() and raw_path.exists():
        existing = read_json(path)
        if existing["identity"] == identity:
            return existing["rows"], raw_path
        raise ValueError(f"Benchmark batch {batch} has an incompatible model set")
    operations = {}
    for key, row in sorted(unique.items()):
        model, pairs = pilot.checkpoint_model(row)
        x_cpu = pilot.graph.features
        nodes = pilot.graph.nodes
        directed = prepare_verified_pairs(pairs, nodes, pilot.device)
        if not torch.equal(directed.cpu(), symmetric_edge_index(pairs, nodes)):
            raise ValueError("Inference graph reconstruction differs from training")

        def prepared(model=model, directed=directed):
            return model(pilot.features, directed)

        def end_to_end(model=model, pairs=pairs):
            return model(x_cpu.to(pilot.device), prepare_verified_pairs(pairs, nodes, pilot.device))

        operations[key] = {"prepared": prepared, "end_to_end": end_to_end}
    rng = random.Random(config["order_seed"])
    samples = []
    summaries = []
    previous_gc = gc.isenabled()
    gc.disable()
    try:
        for scenario in ("prepared", "end_to_end"):
            timings = {key: [] for key in operations}
            order = sorted(operations)
            rng.shuffle(order)
            for key in order:
                for _ in range(config["warmup"]):
                    operations[key][scenario]()
            synchronize(pilot.device)
            for block in range(config["blocks"]):
                rng.shuffle(order)
                for position, key in enumerate(order):
                    op = operations[key][scenario]
                    op()  # discard one pass after each model switch
                    values = measure_block(op, pilot.device, config[f"{scenario}_per_block"])
                    timings[key].extend(values)
                    samples.extend({"batch": batch, "scenario": scenario, "id": key, "seed": unique[key]["seed"],
                                    "block": block + 1, "block_position": position + 1, "pass": i + 1, "latency_ms": latency}
                                   for i, latency in enumerate(values))
                print(f"Benchmark {batch} {scenario} block {block + 1}/{config['blocks']}", flush=True)
            for key, values in timings.items():
                summaries.append({"batch": batch, "scenario": scenario, "id": key, "seed": unique[key]["seed"],
                                  "device": str(pilot.device), "precision": str(pilot.features.dtype),
                                  "peak_memory_bytes": None,
                                  "memory_note": "Shared process with multiple models; per-model peak not reliably isolated",
                                  **timing_statistics(values)})
    finally:
        if previous_gc:
            gc.enable()
    write_csv(raw_path, samples)
    write_json(path, {"identity": identity, "rows": summaries})
    return summaries, raw_path
