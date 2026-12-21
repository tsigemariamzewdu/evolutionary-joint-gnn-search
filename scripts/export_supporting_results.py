"""Export compact per-seed evidence used by the final paper tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


DATASETS = ("Cora", "CiteSeer", "PubMed", "Flickr")
SEEDS = tuple(range(3101, 3116))
FULL_METHODS = ("full_gcn", "full_gat", "full_sage")
SPARSE_METHODS = ("random_pruning", "dropedge", "ugs")
CONDITIONS = (
    "architecture_only",
    "sparsification_only",
    "joint_without_repair",
    "full_repaired_joint",
)


def _canonical_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _collect(root: Path, kind: str) -> dict[tuple, dict[int, dict]]:
    cells: dict[tuple, dict[int, dict]] = {}
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_mode") != "locked_test_once":
            continue
        dataset = str(manifest["dataset"]["name"])
        if kind == "revision":
            key = (
                dataset,
                str(manifest["condition"]),
                str(manifest["guidance"]),
                float(manifest["retention_ratio"]),
            )
        else:
            retention = manifest.get("retention_ratio")
            key = (
                dataset,
                str(manifest["method"]),
                None if retention is None else float(retention),
            )
        for path in sorted(manifest_path.parent.glob("seed_*.json")):
            if path.name.endswith("_pretest.json"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if kind == "revision" and record.get("decision") != "D-022":
                continue
            seed = int(record.get("search_seed", record.get("seed")))
            existing = cells.setdefault(key, {})
            if seed in existing:
                raise ValueError(f"Duplicate seed {seed} for {key}.")
            existing[seed] = record
    return cells


def _required_revision() -> set[tuple]:
    required = set()
    for dataset in DATASETS:
        required.update((dataset, condition, "ga", 0.7) for condition in CONDITIONS)
        required.add((dataset, "full_repaired_joint", "ga", 0.9))
    required.update(
        {
            ("Flickr", "full_repaired_joint", "ga", 0.2),
            ("Flickr", "full_repaired_joint", "aco", 0.2),
        }
    )
    return required


def _required_baseline() -> set[tuple]:
    required = set()
    for dataset in DATASETS:
        required.update((dataset, method, None) for method in FULL_METHODS)
        required.update(
            (dataset, method, retention)
            for method in SPARSE_METHODS
            for retention in (0.7, 0.9)
        )
    return required


def _check(cells: dict[tuple, dict[int, dict]], required: set[tuple]) -> None:
    if set(cells) & required != required:
        raise ValueError(f"Missing cells: {sorted(required - set(cells), key=repr)}")
    for key in required:
        if tuple(sorted(cells[key])) != SEEDS:
            raise ValueError(f"{key} does not contain exactly seeds 3101--3115.")


def _revision_row(key: tuple, seed: int, record: dict) -> dict:
    architecture = record["selected_specification"]["architecture"]
    packed_mask = record["selected_specification"].get("graph_mask_packed_hex", "")
    return {
        "source": "proposed_method",
        "dataset": key[0],
        "condition": key[1],
        "guidance": key[2],
        "retention_ratio": key[3],
        "seed": seed,
        "locked_test_metrics": record["locked_test_metrics"],
        "frozen_validation_metrics": record["fit"]["frozen_validation_metrics"],
        "protocol_macs": record["guide_macs"],
        "protocol_mac_reference": record["guide_mac_reference"],
        "operator_audit_macs": record["macs"],
        "graph": record["graph"],
        "original_graph": record["original_graph"],
        "normalized_dirichlet_energy": record["normalized_dirichlet_energy"],
        "cosine_backbone_edges": record["cosine_backbone_edges"],
        "minimum_feasible_retention": record["minimum_feasible_retention"],
        "architecture": architecture,
        "trainable_parameters": record["trainable_parameters"],
        "search_trace": record["search"]["trace"],
        "test_metric_evaluations": record["test_metric_evaluations"],
        "selected_graph_mask_sha256": hashlib.sha256(
            packed_mask.encode("ascii")
        ).hexdigest(),
        "canonical_source_record_sha256": _canonical_hash(record),
    }


def _baseline_row(key: tuple, seed: int, record: dict) -> dict:
    fit = record.get("fit", {})
    return {
        "source": "strong_baseline",
        "dataset": key[0],
        "method": key[1],
        "retention_ratio": key[2],
        "seed": seed,
        "locked_test_metrics": record["locked_test_metrics"],
        "frozen_validation_metrics": fit.get("frozen_validation_metrics"),
        "training_retention_ratio": record["training_retention_ratio"],
        "inference_graph": record["graph"],
        "training_macs": record["training_macs"],
        "inference_macs": record["inference_macs"],
        "normalized_dirichlet_energy": record["normalized_dirichlet_energy"],
        "architecture": record["architecture"],
        "trainable_parameters": record["trainable_parameters"],
        "nonzero_parameters": record["nonzero_parameters"],
        "inference_edge_index_sha256": record["inference_edge_index_sha256"],
        "test_metric_evaluations": record["test_metric_evaluations"],
        "canonical_source_record_sha256": _canonical_hash(record),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, default=Path("results/phase2_revision"))
    parser.add_argument("--baseline-root", type=Path, default=Path("results/evaluation_baselines"))
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/GROUP16_SUPPORTING_RESULTS_2026-12-20.zip"),
    )
    args = parser.parse_args()
    revisions = _collect(args.revision_root, "revision")
    baselines = _collect(args.baseline_root, "baseline")
    required_revision = _required_revision()
    required_baseline = _required_baseline()
    _check(revisions, required_revision)
    _check(baselines, required_baseline)

    rows = []
    for key in sorted(required_revision, key=repr):
        rows.extend(_revision_row(key, seed, revisions[key][seed]) for seed in SEEDS)
    for key in sorted(required_baseline, key=repr):
        rows.extend(_baseline_row(key, seed, baselines[key][seed]) for seed in SEEDS)
    if len(rows) != 870:
        raise ValueError(f"Expected 870 per-seed outcomes, observed {len(rows)}.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "GROUP16_SUPPORTING_RESULTS_2026-12-20"
        root.mkdir()
        outcomes = root / "per_seed_outcomes.jsonl"
        with outcomes.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        shutil.copy2(args.analysis_root / "analysis.json", root / "analysis.json")
        shutil.copy2(args.analysis_root / "tables.md", root / "tables.md")
        shutil.copy2("configs/evaluation/phase2_revision.yaml", root / "phase2_revision.yaml")
        shutil.copy2("configs/evaluation/baselines.yaml", root / "baselines.yaml")
        shutil.copy2(__file__, root / "export_supporting_results.py")
        manifest = {
            "schema": "group16-paper-supporting-results-v1",
            "experiment_commit": "b1e39023b192d020d40f10d10d69f8f1afc10e4a",
            "experiment_tag": "experiment-b1e3902",
            "submission_tag": "v1.0-submission",
            "proposed_method_outcomes": 330,
            "strong_baseline_outcomes": 540,
            "total_outcomes": 870,
            "seeds": list(SEEDS),
            "analysis_status": "complete",
            "per_seed_outcomes_sha256": hashlib.sha256(outcomes.read_bytes()).hexdigest(),
        }
        (root / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        readme = (
            "# Group 16 supporting results\n\n"
            "This compact archive contains the 870 seed-level outcomes used by the "
            "paper, the complete statistical analysis, and the frozen evaluation "
            "configurations. `per_seed_outcomes.jsonl` contains one JSON object per "
            "locked outcome and is sufficient to recompute reported means, sample "
            "standard deviations, paired tests, cost summaries, and convergence "
            "curves without distributing datasets or model checkpoints.\n"
            "The frozen experiment implementation is commit `b1e39023...` "
            "(`experiment-b1e3902`), and the cleaned repository submission is "
            "tagged `v1.0-submission`.\n"
        )
        (root / "README.md").write_text(readme, encoding="utf-8")
        with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root.parent))


if __name__ == "__main__":
    main()
