"""Build a reviewable patch and checksummed implementation transfer archive."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = "1e1d2937c8ef730e63fc07b8cee7df02bc96c67d"
FILES = (
    "RUN_ON_EXPERIMENT_MACHINE.md", "pyproject.toml", "docs/RESEARCH_DECISIONS.md",
    "configs/extension/journal_v1.yaml", "configs/extension/journal_minimum_v1.yaml",
    "configs/extension/synthetic.yaml", "configs/extension/cora_real_pilot_v1.yaml",
    "reports/extension_audit.md", "reports/experiment_plan.md", "reports/cora_real_pilot_protocol.md",
    "reports/cora_optimization_pilot_protocol.md", "configs/extension/optimization/cora_v1.yaml",
    "configs/extension/confirmation_a_v1.yaml", "configs/extension/confirmation_b_v1.yaml",
    "configs/extension/confirmation_b_15_v1.yaml", "configs/extension/confirmation_c_v1.yaml",
    "configs/extension/confirmation_timing_v1.yaml", "configs/extension/analysis/no_ugs.yaml",
    "reports/prioritized_execution_plans.md", "reports/scientific_verification.md",
    "reports/baseline_comparison_details.md", "reports/mac_accounting_details.md",
    "reports/controlled_comparisons.csv", "reports/statistical_protocol.md", "reports/pre_run_summary.md",
    "reports/experiment_matrix.csv", "reports/compute_budget_template.csv",
    "scripts/run_extension.py", "scripts/run_extension.sh", "scripts/package_extension.py",
    "scripts/report_cora_real_pilot.py", "scripts/run_optimization_pilot.py",
    "tests/unit/test_extension.py", "tests/unit/test_optimization_pilot.py",
    "src/joint_gnn_search/training/trainer.py", "src/joint_gnn_search/training/distillation.py",
    "src/joint_gnn_search/data/cora.py",
    *(f"src/joint_gnn_search/experiments/{name}.py" for name in (
        "extension_protocol", "extension_records", "extension_search", "extension_fit",
        "extension_analysis", "extension_figures", "optimization_fit", "optimization_latency",
        "optimization_stages", "optimization_report")),
)


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, check=False)


def main():
    if git("rev-parse", "HEAD").stdout.decode().strip() != BASE:
        raise SystemExit("This bundle must be prepared against its pinned base revision")
    patches, packaged = [], {"BASE_REVISION.txt": (BASE + "\n").encode()}
    manifest = []
    for name in FILES:
        path = ROOT / name
        payload = path.read_bytes()
        old = git("cat-file", "-e", f"{BASE}:{name}").returncode == 0
        if old:
            diff = git("diff", "--binary", "--no-ext-diff", BASE, "--", name)
        else:
            diff = git("diff", "--binary", "--no-index", "--no-ext-diff", "--", "/dev/null", name)
        if diff.returncode != (0 if old else 1) or not diff.stdout.startswith(b"diff --git"):
            raise SystemExit(f"Could not build a patch for {name}")
        patches.append(diff.stdout)
        packaged[f"source/{name}"] = payload
        manifest.append({"path": name, "change": "modified" if old else "added",
                         "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)})
    packaged["extension.patch"] = b"".join(patches)
    packaged["FILE_MANIFEST.json"] = (json.dumps({"base_revision": BASE, "files": manifest}, indent=2) + "\n").encode()
    packaged["CHECKSUMS.sha256"] = "".join(
        f"{hashlib.sha256(payload).hexdigest()}  {name}\n" for name, payload in sorted(packaged.items())
    ).encode()
    destination = ROOT / "GROUP16_EXTENSION_IMPLEMENTATION.zip"
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".extension-package-") as temporary:
        candidate = Path(temporary) / destination.name
        with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, payload in sorted(packaged.items()):
                bundle.writestr(name, payload)
        with zipfile.ZipFile(candidate) as bundle:
            if bundle.testzip():
                raise SystemExit("Transfer archive verification failed")
        candidate.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
