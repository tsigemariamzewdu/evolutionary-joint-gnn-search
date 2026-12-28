"""Plan, run, audit and analyze the journal-extension protocol."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from statistics import median

from joint_gnn_search.experiments.extension_protocol import (
    DATASETS, METHODS, PILOT_OUTPUT, ROOT, VERSION, fingerprint, load_config, matrix_rows, plan,
)
from joint_gnn_search.experiments.extension_records import (
    checkpoint, historical_rows, initialize_run_dir, output_root, read_json, source_fingerprint,
    stable_environment, verify_boundary, verify_record, write_csv, write_json,
)

COMMANDS = ("environment-check", "audit-existing", "validate-configs", "plan", "estimate-runtime", "run",
            "status", "retry-failed", "aggregate", "statistics", "pareto", "figures", "export-paper-artifacts")
ANALYSIS_COMMANDS = {"aggregate", "statistics", "pareto", "figures", "export-paper-artifacts"}


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("command", choices=COMMANDS)
    args.add_argument("--config", type=Path, default=ROOT / "configs/extension/journal_v1.yaml")
    args.add_argument("--output", type=Path, default=ROOT / "results" / VERSION)
    args.add_argument("--existing-results", type=Path, default=ROOT / "results")
    args.add_argument("--matrix", type=Path)
    args.add_argument("--archive", type=Path)
    args.add_argument("--analysis-config", type=Path,
                      help="Optional predefined analysis profile for the same verified run directory")
    args.add_argument("--dataset", choices=DATASETS, action="append")
    args.add_argument("--method", choices=METHODS, action="append")
    args.add_argument("--retention", type=float)
    args.add_argument("--seed-range", metavar="START:END")
    args.add_argument("--tier", type=int, choices=range(1, 6))
    args.add_argument("--device", default="cpu")
    args.add_argument("--workers", type=int, default=1)
    args.add_argument("--search-budget", type=int, help="Pilot-only override used to make a distinct configuration")
    args.add_argument("--time-budget-hours", type=float)
    args.add_argument("--timing-evidence", type=Path, action="append", default=[],
                      help="Other extension output roots containing measured same-device jobs")
    args.add_argument("--timings", action="store_true", help="Measure latency/peak memory with a single worker")
    args.add_argument("--resume", action="store_true")
    args.add_argument("--dry-run", action="store_true")
    args.add_argument("--run-real", action="store_true", help="Explicit authorization for real-dataset training")
    args.add_argument("--locked-test", action="store_true", help="Authorize the planned locked test evaluation")
    return args


def selected_jobs(args, config):
    start, end = (0, 2**32 - 1)
    if args.seed_range:
        start, end = map(int, args.seed_range.split(":"))
        if not 0 <= start <= end < 2**32:
            raise ValueError("Seed range must be START:END with inclusive ordered bounds")
    return [j for j in plan(config) if (args.tier is None or j.tier == args.tier)
            and (not args.dataset or j.dataset in args.dataset) and (not args.method or j.method in args.method)
            and (args.retention is None or j.budget_retention == args.retention) and start <= j.seed <= end]


def check_device(device):
    import torch

    value = torch.device(device)
    if value.type == "mps" and (value.index is not None or not torch.backends.mps.is_available()):
        raise ValueError("Requested MPS device is not available")
    if value.type == "cuda" and (not torch.cuda.is_available() or
                                 (value.index is not None and value.index >= torch.cuda.device_count())):
        raise ValueError("Requested CUDA device is not available")
    if value.type not in {"cpu", "mps", "cuda"}:
        raise ValueError("Use cpu, mps or cuda[:index]")
    return str(value)


def environment_check(args, jobs, output):
    from importlib.util import find_spec

    from joint_gnn_search.experiments.extension_fit import missing_dataset_files

    environment = stable_environment(check_device(args.device))
    datasets = {}
    for name in dict.fromkeys(j.dataset for j in jobs):
        if name == "ogbn-arxiv":
            from arxiv_study import ARCHIVE, CACHE

            datasets[name] = {"historical_runner": True, "archive_present": ARCHIVE.is_file(),
                              "cache_present": CACHE.is_file()}
        else:
            datasets[name] = {"missing_raw_files": [str(p.relative_to(ROOT)) for p in missing_dataset_files(name)]}
    return {"environment": environment, "cpu_count": os.cpu_count(), "datasets": datasets,
            "matplotlib_available": find_spec("matplotlib") is not None, "source_id": source_fingerprint(),
            "output_free_gib": round(shutil.disk_usage(output if output.exists() else output.parent
                                                     if output.parent.exists() else ROOT).free / 2**30, 2)}


def inspect_status(output, jobs, config):
    manifest_path = output / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    identity = manifest.get("identity")
    if identity and identity["configuration_id"] != fingerprint(config):
        raise ValueError("Requested config does not match this output manifest")
    rows = []
    for j in jobs:
        path = output / "runs" / f"{j.key}.json"
        failure = sorted((output / "failed" / j.key).glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
        test_marker = output / "test-boundary" / f"{j.key}.json"
        state = j.status
        last_error = None
        if state == "feasible":
            state = "missing"
            if path.exists():
                try:
                    record = read_json(path)
                    state = "complete" if identity and verify_record(record, j, identity) and verify_boundary(
                        test_marker, record, j) else "invalid"
                except (ValueError, OSError, TypeError, AttributeError):
                    state = "invalid"
            elif test_marker.exists():
                state = "blocked_test_boundary"
            elif failure:
                state = "failed"
            if failure:
                last_error = read_json(failure[-1]).get("message")
        rows.append({**j.to_dict(), "job_id": j.key, "state": state,
                     "failed_attempts": len(failure), "last_error": last_error})
    return rows


def estimate_runtime(args, jobs, config, output, states):
    current = stable_environment(check_device(args.device))
    source = source_fingerprint()
    profiles = {}
    for directory in dict.fromkeys([output, *args.timing_evidence]):
        if not (directory / "manifest.json").exists():
            continue
        manifest = read_json(directory / "manifest.json")
        observed = manifest["environment"]
        comparable = ("host", "platform", "machine", "packages", "execution_device", "backend_flags")
        if manifest["identity"].get("source_id") != source or any(
            observed.get(k) != current.get(k) for k in comparable
        ):
            continue
        settings = manifest["configuration"]
        settings_keys = ("threads", "training", "population_size", "tournament_size", "crossover_probability",
                         "architecture_mutation", "edge_mutation", "tolerance", "ceiling_scale", "tuning_seed")
        if any(settings.get(k) != config[k] for k in settings_keys) or (
            settings.get("tuning_selection", "max_accuracy") != config.get("tuning_selection", "max_accuracy")
        ):
            continue
        saved_config = {**settings, "tiers": {int(tier): group for tier, group in settings["tiers"].items()}}
        planned = {job.key: job for job in plan(saved_config)}
        for path in (directory / "runs").glob("*.json"):
            job = planned.get(path.stem)
            if job is None:
                continue
            try:
                row = read_json(path)
                marker = directory / "test-boundary" / path.name
                if not verify_record(row, job, manifest["identity"]) or not verify_boundary(marker, row, job):
                    continue
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            key = (job.dataset, job.method, job.budget_retention, job.search_budget)
            seconds = row.get("total_seconds")
            if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0:
                profiles.setdefault(key, []).append(seconds)
    pending = Counter((j.dataset, j.method, j.budget_retention, j.search_budget)
                      for j, status in zip(jobs, states) if status["state"] in {"missing", "failed"})
    estimates = []
    for key, count in pending.items():
        times = profiles.get(key, [])
        estimates.append(dict(zip(("dataset", "method", "retention", "budget"), key)) | {
            "pending": count, "observations": len(times), "median_seconds": median(times) if times else None,
            "conservative_serial_seconds": count * max(times) if times else None,
        })
    known = sum(row["conservative_serial_seconds"] or 0 for row in estimates)
    unknown = sum(row["pending"] for row in estimates if not row["observations"])
    budget = args.time_budget_hours
    reserve = max(0.25, budget * 0.15) if budget else None
    return {"known_serial_hours": known / 3600, "unestimated_jobs": unknown,
            "analysis_reserve_hours": reserve, "budget_hours": budget,
            "fits_time_budget": known / 3600 <= budget - reserve if budget and not unknown else None,
            "groups": estimates, "assumption": "Same-device observed seed wall time; no assumed parallel speedup"}


def worker(job, config, device, output, identity, resume, failed_only):
    from joint_gnn_search.experiments.extension_fit import load_graph, run_seed

    graph, locked_targets = load_graph(job.dataset)
    dspar = None
    if job.method == "dspar_exact_budget_local":
        from backbone_study import dspar

    return checkpoint(output, job, identity, graph.dataset_id,
                      lambda mark: run_seed(graph, locked_targets, job, config, device, output, identity, mark, dspar),
                      resume=resume, failed_only=failed_only)


def execute(args, config, jobs, output):
    from joint_gnn_search.experiments.extension_fit import missing_dataset_files

    if args.command == "run" and args.tier is None:
        raise ValueError("Specify one execution tier")
    jobs = [job for job in jobs if job.status == "feasible"]
    if not jobs:
        raise ValueError("No executable jobs matching the request")
    if any(j.dataset != "Synthetic" for j in jobs) and not args.run_real:
        raise ValueError("Real dataset runs require --run-real")
    if any(j.stage == "locked" for j in jobs) and not args.locked_test:
        raise ValueError("Locked runs require --locked-test")
    for dataset in sorted({j.dataset for j in jobs}):
        missing = missing_dataset_files(dataset)
        if missing:
            raise FileNotFoundError(f"Approved data is missing: {missing[0]}")
    device = check_device(args.device)
    if args.workers < 1 or args.workers > (os.cpu_count() or 1):
        raise ValueError("Invalid number of workers")
    if args.timings and args.workers != 1:
        raise ValueError("Run synchronized timings with exactly one worker")
    if device != "cpu" and args.workers != 1:
        raise ValueError("Use one worker per accelerator")
    if args.workers * config["threads"] > (os.cpu_count() or 1):
        raise ValueError("Worker/thread combination exceeds available logical CPUs")
    environment = stable_environment(device)
    identity = current_run_identity(config, environment, args)
    initialize_run_dir(output, config, identity, environment)
    if shutil.disk_usage(output).free < 200 * 2**20:
        raise OSError("Less than 200 MiB free for extension records")
    reserve = max(0.25, args.time_budget_hours * 0.15) if args.time_budget_hours else 0
    stop = time.monotonic() + ((args.time_budget_hours - reserve) * 3600 if args.time_budget_hours else math.inf)
    failed_only = args.command == "retry-failed"
    payload = (config, device, output, identity, args.resume or failed_only, failed_only)
    count = Counter()
    remaining = iter(jobs)
    log = output / "run-log.jsonl"

    def progress(job, outcome, error=None):
        count[outcome] += 1
        message = f"[{sum(count.values())}/{len(jobs)}] {job.key} {outcome}"
        print(f"{message}: {error}" if error else message, flush=True)
        with log.open("a") as handle:
            handle.write(json.dumps({"time": time.time(), "job_id": job.key, "status": outcome,
                                     "error": str(error) if error else None}) + "\n")

    if args.workers == 1:
        for job in remaining:
            if time.monotonic() >= stop:
                break
            try:
                progress(job, worker(job, *payload))
            except Exception as error:
                progress(job, "failed", error)
                if "out of memory" in str(error).lower() or isinstance(error, (FileNotFoundError, MemoryError)):
                    break
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            active = {}
            while True:
                while time.monotonic() < stop and len(active) < args.workers:
                    job = next(remaining, None)
                    if job is None:
                        break
                    active[pool.submit(worker, job, *payload)] = job
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    job = active.pop(future)
                    try:
                        progress(job, future.result())
                    except Exception as error:
                        progress(job, "failed", error)
                        if "out of memory" in str(error).lower() or isinstance(error, MemoryError):
                            stop = time.monotonic()
    print(json.dumps({"states": dict(count), "unstarted": len(jobs) - sum(count.values())}), flush=True)
    return int(count["failed"] > 0)


def current_run_identity(config, environment, args):
    from joint_gnn_search.experiments.extension_records import current_identity

    return current_identity(config, source_fingerprint(), environment, args.timings)


def main():
    args = parser().parse_args()
    if args.analysis_config and args.command not in ANALYSIS_COMMANDS:
        raise ValueError("--analysis-config is only available for analysis commands")
    if args.time_budget_hours is not None and (not math.isfinite(args.time_budget_hours)
                                              or args.time_budget_hours <= 0.25):
        raise ValueError("Time budget must leave more than 15 minutes for analysis")
    config = load_config(args.config)
    if args.search_budget is not None:
        if args.tier not in config["tiers"] or config["tiers"][args.tier]["stage"] != "pilot":
            raise ValueError("Search-budget overrides require a specific pilot tier")
        if args.search_budget < config["population_size"]:
            raise ValueError("Search budget must accommodate the population")
        config["tiers"][args.tier]["budget"] = args.search_budget
    jobs = selected_jobs(args, config)
    output = output_root(args.output)
    if output.is_relative_to(PILOT_OUTPUT) and any(job.stage != "pilot" for job in plan(config)):
        raise ValueError("The pilot results directory requires a validation-only configuration")
    if args.command == "validate-configs":
        files = sorted((ROOT / "configs/extension").glob("*.yaml"))
        print(json.dumps({str(path.relative_to(ROOT)): len(plan(load_config(path))) for path in files}, indent=2))
        return 0
    if args.command == "environment-check":
        print(json.dumps(environment_check(args, jobs, output), indent=2))
        return 0
    if args.command == "audit-existing":
        legacy = historical_rows(args.existing_results.resolve())
        states = inspect_status(output, jobs, config)
        write_csv(output / "audit/historical_inventory.csv", legacy)
        write_csv(output / "audit/extension_missing.csv", [r for r in states if r["state"] != "complete"])
        summary = {"historical_statuses": dict(Counter(x["status"] for x in legacy)),
                   "possible_duplicate_rows": sum(bool(x.get("possible_duplicate")) for x in legacy),
                   "source": str(args.existing_results.resolve()), "historical_reused": 0}
        write_json(output / "audit/summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "plan" or args.dry_run:
        rows = matrix_rows(config, jobs)
        if args.matrix:
            write_csv(args.matrix, rows)
        groups = Counter((j.tier, j.dataset, j.status) for j in jobs)
        for (tier, dataset, state), count in sorted(groups.items()):
            print(f"Tier {tier} | {dataset} | {state} | {count}")
        print(f"{len(jobs)} planned jobs. No training.")
        return 0
    states = inspect_status(output, jobs, config)
    if args.command == "status":
        print(json.dumps(dict(Counter(row["state"] for row in states)), indent=2))
        if args.matrix:
            write_csv(args.matrix, states)
        return 0
    if args.command == "estimate-runtime":
        print(json.dumps(estimate_runtime(args, jobs, config, output, states), indent=2))
        return 0
    if args.command in {"run", "retry-failed"}:
        return execute(args, config, jobs, output)

    from joint_gnn_search.experiments.extension_analysis import analyze

    if jobs != plan(config):
        raise ValueError("Analysis must use the complete configuration to preserve frozen Holm families")
    return analyze(args.command, config, jobs, states, output, args.archive, args.analysis_config)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted. Verified seed checkpoints are available for resume.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(2)
