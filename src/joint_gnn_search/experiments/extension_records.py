"""Provenance, seed checkpoints, and read-only historical data inspection."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import fcntl

from joint_gnn_search.experiments.extension_protocol import Job, PILOT_OUTPUT, ROOT, VERSION, fingerprint


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    atomic_bytes(path, (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())


def write_csv(path: Path, rows: list[dict]) -> None:
    import io

    buffer = io.StringIO(newline="")
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        } for row in rows)
    atomic_bytes(path, buffer.getvalue().encode())


@contextmanager
def exclusive(path: Path):
    """POSIX advisory lock. Releases automatically when a worker exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def source_fingerprint() -> str:
    files = sorted((ROOT / "src/joint_gnn_search").rglob("*.py"))
    files += [ROOT / "scripts/run_extension.py", ROOT / "scripts/backbone_study.py", ROOT / "pyproject.toml"]
    return fingerprint({str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in files})


def stable_environment(device: str) -> dict:
    import torch

    from joint_gnn_search.experiments.reporting import collect_environment

    environment = collect_environment()
    environment.pop("git_status_short", None)
    environment.pop("process_max_rss", None)
    environment.pop("process_max_rss_unit", None)
    environment["host"] = platform.node()
    environment["execution_device"] = device
    environment["mps_available"] = torch.backends.mps.is_available()
    environment["backend_flags"] = {key: os.environ.get(key) for key in (
        "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "CUDA_VISIBLE_DEVICES",
    )}
    if platform.system() == "Darwin":
        from joint_gnn_search.experiments.reporting import _command_output

        environment["apple_cpu"] = _command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    return environment


def output_root(path: Path) -> Path:
    path = path.resolve()
    historical = (ROOT / "results").resolve()
    if path.is_relative_to(historical) and not (
        path.is_relative_to(historical / VERSION) or path.is_relative_to(PILOT_OUTPUT)
    ):
        raise ValueError("New results must be under results/extension_v1, results/extension_pilot or outside the historical tree")
    if path == ROOT or ROOT.is_relative_to(path):
        raise ValueError("Use a dedicated output directory")
    return path


def current_identity(config: dict, source: str, environment: dict, timings: bool) -> dict:
    return {"protocol": VERSION, "configuration_id": fingerprint(config),
            "source_id": source, "environment_id": fingerprint(environment), "timings": timings}


def verify_record(record: dict, job: Job, identity: dict, dataset_id: str | None = None) -> bool:
    def accuracy_ok(metrics):
        value = (metrics or {}).get("accuracy")
        return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1

    expected_reads = int(job.stage == "locked")
    return (
        record.get("status") == "complete" and record.get("job") == job.to_dict()
        and record.get("identity") == identity
        and isinstance(record.get("dataset_id"), str)
        and isinstance(record.get("split_id"), str)
        and record.get("dataset_provenance", {}).get("split_id") == record.get("split_id")
        and (dataset_id is None or dataset_id == record["dataset_id"])
        and record.get("test_reads") == expected_reads
        and accuracy_ok(record.get("validation"))
        and (accuracy_ok(record.get("test")) if expected_reads else record.get("test") is None)
        and isinstance(record.get("cost", {}).get("operator_v1"), int)
        and isinstance(record.get("graph", {}).get("unique_undirected_edges"), int)
        and (job.search_budget == 1 or (
            (record.get("search") or record.get("tuning") or {}).get("unique_evaluations") == job.search_budget
        ))
        and record.get("record_hash") == fingerprint({key: value for key, value in record.items()
                                                      if key != "record_hash"})
    )


def verify_boundary(marker: Path, record: dict, job: Job) -> bool:
    if job.stage != "locked":
        return not marker.exists()
    if not marker.is_file():
        return False
    boundary = read_json(marker)
    return all(fingerprint(boundary.get(field)) == fingerprint(record.get(field)) for field in (
        "job", "identity", "dataset_id", "selection"
    ))


def initialize_run_dir(root: Path, config: dict, identity: dict, environment: dict) -> dict:
    manifest = root / "manifest.json"
    with exclusive(root / ".manifest.lock"):
        if manifest.exists():
            old = read_json(manifest)
            if old.get("identity") != identity:
                raise ValueError("Output directory belongs to a different configuration, source or device")
            return old
        if any(root.glob("runs/*.json")):
            raise ValueError("Found seed records without their manifest")
        value = {"identity": identity, "configuration": config, "environment": environment, "created_at": now()}
        write_json(manifest, value)
    return value


def checkpoint(root: Path, job: Job, identity: dict, dataset_id: str, execute, *,
               resume: bool, failed_only: bool = False) -> str:
    path = root / "runs" / f"{job.key}.json"
    marker = root / "test-boundary" / f"{job.key}.json"
    failed = root / "failed" / job.key
    with exclusive(root / "locks" / f"{job.key}.lock"):
        if path.exists():
            record = read_json(path)
            if not verify_record(record, job, identity, dataset_id) or not verify_boundary(marker, record, job):
                raise ValueError(f"Incompatible or malformed completed record: {path}")
            if not resume:
                raise ValueError(f"Completed record exists: {path}. Use --resume.")
            return "skipped_verified"
        if failed_only and not any(failed.glob("*.json")):
            return "skipped_no_failure"
        if marker.exists():
            raise RuntimeError(f"Locked test may already have been accessed for {job.key}. Review {marker}.")
        started = now()

        def mark_test(selection: dict) -> None:
            if job.stage != "locked" or marker.exists():
                raise RuntimeError("Invalid or duplicate test request")
            write_json(marker, {"job": job.to_dict(), "identity": identity,
                                "dataset_id": dataset_id, "selection": selection, "started_at": now()})

        try:
            payload = execute(mark_test)
            record = {**payload, "job": job.to_dict(), "identity": identity, "dataset_id": dataset_id,
                      "status": "complete", "started_at": started, "completed_at": now()}
            record["record_hash"] = fingerprint(record)
            if not verify_record(record, job, identity, dataset_id) or not verify_boundary(marker, record, job):
                raise ValueError("Invalid seed checkpoint")
            write_json(path, record)
        except (Exception, KeyboardInterrupt) as error:
            write_json(failed / f"{uuid4().hex}.json", {
                "job": job.to_dict(), "identity": identity, "status": "failed", "started_at": started,
                "failed_at": now(), "error_type": type(error).__name__, "message": str(error),
                "out_of_memory": "out of memory" in str(error).lower() or isinstance(error, MemoryError),
                "possibly_read_test": marker.exists(),
            })
            raise
        return "complete"


def historical_rows(root: Path, limit: int | None = None) -> list[dict]:
    """Inventory known seed JSON/JSONL schemas with no reuse into extension_v1."""
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = []
    manifests = {}

    def add(file: Path, row: dict, index: int = 0) -> None:
        parent = file.parent
        if parent not in manifests:
            manifests[parent] = {}
            for name in ("manifest.json", "resolved_config.json"):
                path = parent / name
                if path.is_file():
                    try:
                        manifests[parent][name] = read_json(path)
                    except (ValueError, OSError):
                        manifests[parent][name] = {}
        docs = manifests[parent]
        resolved = docs.get("resolved_config.json", {})
        manifest = docs.get("manifest.json", {})
        dataset = row.get("dataset") or manifest.get("dataset") or resolved.get("dataset")
        if isinstance(dataset, dict):
            dataset = dataset.get("name")
        method = row.get("condition") or row.get("method") or row.get("rule")
        seed = row.get("search_seed", row.get("seed", row.get("final_seed")))
        retention = row.get("retention_ratio", row.get("requested_retention_ratio", row.get("retention")))
        measured = row.get("locked_test_metrics", row.get("test"))
        if isinstance(measured, dict):
            measured = measured.get("accuracy")
        numerical = isinstance(measured, (int, float)) and math.isfinite(measured)
        mode = row.get("protocol_mode") or manifest.get("protocol_mode") or resolved.get("protocol_mode")
        graph = row.get("graph", {})
        normalized = row.get("normalize_features")
        for candidate in (manifest.get("dataset"), resolved.get("dataset"), row.get("dataset"),
                          resolved.get("config", {}).get("dataset"),
                          manifest.get("dataset_statistics"), row.get("dataset_statistics")):
            if isinstance(candidate, dict):
                normalized = candidate.get("normalize_features", normalized)
        status = ("FAILED" if row.get("error") or row.get("status") == "failed" else
                  "INCOMPLETE" if file.stem.endswith("_pretest") else
                  "HISTORICAL_OUTCOME" if numerical else "UNVERIFIED")
        if mode in {"smoke_no_test", "search_only"}:
            status = "DEVELOPMENT_OR_SMOKE"
        rows.append({
            "file": str(file.relative_to(root)), "line": index or None, "dataset": dataset,
            "method": method, "guidance": row.get("guidance"), "seed": seed, "retention": retention,
            "status": status, "test_accuracy": measured if numerical else None,
            "mode": mode, "normalization": normalized, "recorded_edges": graph.get("unique_undirected_edges"),
            "environment_present": bool(manifest.get("environment") or row.get("environment")),
            "resolved_config_present": bool(resolved), "config_id": fingerprint(resolved) if resolved else None,
            "protocol_cost_present": any(k in row for k in ("guide_macs", "protocol_macs")),
            "operator_audit_present": any(k in row for k in ("macs", "operator_audit_macs")),
            "reuse": "context_only", "note": "Legacy cost, split and source are not certified equivalent to extension_v1",
        })

    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = sorted(name for name in subdirectories if name not in {
            "checkpoints", "teacher-cache", "tuning-cache", "locks"
        })
        for name in sorted(names):
            path = Path(directory) / name
            if name == "per_seed_outcomes.jsonl" or name.endswith("outcomes.jsonl"):
                with path.open() as handle:
                    for i, line in enumerate(handle, 1):
                        if limit is not None and len(rows) >= limit:
                            break
                        try:
                            add(path, json.loads(line), i)
                        except (ValueError, TypeError, AttributeError):
                            rows.append({"file": str(path.relative_to(root)), "line": i, "status": "INVALID_JSON"})
            elif name.startswith("seed_") and name.endswith(".json"):
                try:
                    add(path, read_json(path))
                except (OSError, ValueError, TypeError, AttributeError):
                    rows.append({"file": str(path.relative_to(root)), "status": "INVALID_JSON"})
            if limit is not None and len(rows) >= limit:
                break
        if limit is not None and len(rows) >= limit:
            break
    keys = ("dataset", "method", "guidance", "seed", "retention")
    counts = Counter(tuple(row.get(k) for k in keys) for row in rows if row["status"] == "HISTORICAL_OUTCOME")
    for row in rows:
        key = tuple(row.get(k) for k in keys)
        row["possible_duplicate"] = row["status"] == "HISTORICAL_OUTCOME" and counts[key] > 1
        if row.get("dataset") == "Flickr" and row.get("normalization") is True:
            row["note"] = "Superseded row-normalized Flickr baseline/search; do not pool with raw features"
    return rows
