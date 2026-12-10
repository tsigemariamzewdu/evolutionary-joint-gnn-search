"""Structured result writing and execution-environment capture."""

from __future__ import annotations

import json
import platform
import resource
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

import torch


def create_unique_output_directory(root: str | Path, experiment_id: str) -> Path:
    """Atomically create a result directory without overwriting a prior run."""

    output_root = Path(root)
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        name = experiment_id if suffix == 0 else f"{experiment_id}_{suffix:02d}"
        candidate = output_root / name
        try:
            candidate.mkdir(exist_ok=False)
        except FileExistsError:
            suffix += 1
            continue
        return candidate


def _command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def collect_environment() -> dict[str, Any]:
    """Collect versions, hardware identifiers, and auditable Git state."""

    package_versions = {}
    for package in ("numpy", "PyYAML", "scipy", "torch", "torch-geometric"):
        try:
            package_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            package_versions[package] = None

    git_status = _command_output(["git", "status", "--short"])
    usage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss_unit = "bytes" if sys.platform == "darwin" else "KiB"
    environment: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": package_versions,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status_short": git_status.splitlines() if git_status else [],
        "process_max_rss": usage.ru_maxrss,
        "process_max_rss_unit": max_rss_unit,
    }
    if torch.cuda.is_available():
        environment["cuda_devices"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]
    return environment


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Write JSON through a same-directory temporary file to avoid partial records."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary_path = Path(handle.name)
    temporary_path.replace(destination)
