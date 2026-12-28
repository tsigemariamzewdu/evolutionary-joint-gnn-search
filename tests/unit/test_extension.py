"""Lightweight checks for the journal extension and its evidence boundary."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from zipfile import ZipFile
import pytest
import torch

from joint_gnn_search.experiments.extension_analysis import (
    add_warnings, comparisons, dominates, package_evidence, pareto_inputs,
)
from joint_gnn_search.experiments.extension_fit import (
    NonnegativeUGS, diagnostics, fixed_spec, load_graph, run_seed, teacher,
)
from joint_gnn_search.experiments.extension_protocol import ROOT, feasibility, load_config, plan
from joint_gnn_search.experiments.extension_records import checkpoint, historical_rows, read_json, write_json
from joint_gnn_search.experiments.extension_search import (
    MaskSpace, edge_scores, hypervolume, inference_cost, normalize_scores, select_accuracy_band,
)
from joint_gnn_search.metrics.graph import graph_structure_metrics
from joint_gnn_search.models.architecture import ArchitectureSpec, ConfigurableGNN
from joint_gnn_search.sparsification.edges import symmetric_edge_index


@pytest.fixture
def setup():
    config = load_config(ROOT / "configs/extension/synthetic.yaml")
    graph, locked_targets = load_graph("Synthetic")
    return config, graph, locked_targets


def test_edge_scoring():
    x = torch.tensor([[0., 0.], [1., 0.], [1., 0.]])
    edges = torch.tensor([[0, 1], [1, 2]])
    assert edge_scores("cosine", edges, x, 4).tolist() == [0, 1]
    assert normalize_scores(torch.tensor([0.4, 0.4])).tolist() == [0, 0]
    probs = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0., 1.]])
    assert edge_scores("teacher", edges, x, 1, probs).tolist() == pytest.approx([0.46, 0.70])
    with pytest.raises(ValueError, match="probabilities"):
        edge_scores("teacher", edges, x, 1, probs * 2)


def test_forest_repair_and_rounding():
    edges = torch.tensor([[0, 1], [0, 2], [1, 2], [3, 4]])
    scores = torch.tensor([0.8, 0.1, 0.9, 0.5])
    space = MaskSpace.build(edges, 6, scores, 0.625, True)
    assert space.target == 3
    assert space.forest == (0, 2, 3)
    for proposal in ((True,), (False,)):
        selected = space.decode(space.repair(proposal))
        structure = graph_structure_metrics(symmetric_edge_index(selected, 6), 6, 4)
        assert structure["connected_components"] == 3
        assert structure["isolated_nodes"] == 1
    with pytest.raises(ValueError, match="Infeasible"):
        MaskSpace.build(edges, 6, scores, 0.5, True)
    with pytest.raises(ValueError, match="sorted unique"):
        MaskSpace.build(edges.flip((0,)), 6, scores, 0.75, True)
    assert feasibility("Flickr", 0.1)["feasibility"] == "infeasible"
    assert feasibility("Flickr", 0.2)["feasibility"] == "feasible"


@pytest.mark.parametrize(("op", "aggregation", "attention", "dense"), [
    ("gcn", 9 * (16 + 2), 0, 3 * (4 * 16 + 16 * 2)),
    ("sage", 6 * (4 + 16), 0, 6 * (4 * 16 + 16 * 2)),
    ("gat", 9 * (16 + 2), 6 * (16 + 2), 3 * (4 * 16 + 16 * 2)),
])
def test_operator_cost_against_manual_counts_and_modules(op, aggregation, attention, dense):
    spec = ArchitectureSpec((op, op), 16, 0.3, False)
    cost = inference_cost(spec, 3, 3, 4, 2)
    assert cost["protocol_v1"] == 2 * (3 * 16**2 + 3 * 16)
    assert cost["operator_v1"] == dense + aggregation + attention
    assert cost["parameter_count_estimate"] == sum(p.numel() for p in ConfigurableGNN(4, 2, spec).parameters())


def test_accuracy_band_and_hypervolume():
    scores = [(0.805, 200, "accurate"), (0.800, 100, "inside"), (0.799, 90, "outside")]
    rows = [{"objectives": [1 - a, c], "validation_accuracy": a, "encoding_signature": k} for a, c, k in scores]
    assert select_accuracy_band(rows)["encoding_signature"] == "inside"
    assert hypervolume([(0.2, 0.8), (0.5, 0.4), (0.6, 0.8)], (1, 1)) == pytest.approx(0.36)
    assert dominates((80, 100), (80, 120))
    assert not dominates((80, 100), (80, 100))


def test_teacher_independent_of_locked_labels_and_resumable_cache(tmp_path, setup):
    config, graph, _ = setup
    job = next(j for j in plan(config) if j.method == "learned_ranked_forest")
    identity = {"timings": False}
    first, metadata = teacher(graph, job, config, torch.device("cpu"), tmp_path, identity)
    second, cached = teacher(graph, job, config, torch.device("cpu"), tmp_path, identity)
    third, changed = teacher(graph, job, config, torch.device("cpu"), tmp_path, {"timings": True})
    assert not metadata["cache_hit"] and cached["cache_hit"] and not changed["cache_hit"]
    assert metadata["teacher_artifact_id"] != changed["teacher_artifact_id"]
    assert torch.equal(first, second) and torch.equal(first, third)
    calls = []
    run_seed(graph, lambda: pytest.fail("pilot must not read test targets"), job, config, "cpu",
             tmp_path, identity, lambda row: calls.append(row))
    assert calls == []


def test_search_controls_use_same_exact_budget_and_reproduce(tmp_path, setup):
    config, graph, locked_targets = setup
    jobs = [j for j in plan(config) if j.seed == 9101 and j.method in {
        "learned_forest_joint_nsga2", "learned_joint_random"
    }]
    results = [run_seed(graph, locked_targets, job, config, "cpu", tmp_path, {"timings": False}, pytest.fail)
               for job in (*jobs, jobs[0])]
    for result in results:
        search = result["search"]
        assert search["unique_evaluations"] == 5
        assert len({r["encoding_signature"] for r in search["archive"]}) == 5
        assert sum(chunk["proposals"] for chunk in search["diversity"]) == 5 + search["duplicate_proposals"]
        assert all(row["objectives"][1] <= search["ceiling"] for row in search["archive"])
        assert result["graph"]["unique_undirected_edges"] == 32
        assert result["graph"]["new_isolates"] == result["graph"]["extra_components"] == 0
    assert results[0]["selection"] == results[2]["selection"]
    assert results[0]["search"]["validation_trace"] == results[2]["search"]["validation_trace"]


def test_nonnegative_ugs_and_diagnostics(setup):
    _, graph, _ = setup
    model = NonnegativeUGS(8, 16, 2, graph.edges, graph.nodes, fixed_spec().dropout)
    with torch.no_grad():
        model.edge_mask_train.fill_(-5)
    assert torch.isfinite(model(graph.features)).all()
    logits = torch.tensor([[2., 1.], [2., 1.], [5., 1.]])
    metrics = diagnostics(logits, torch.arange(3), torch.tensor([0, 0, 1]), 2)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["majority_accuracy"] == pytest.approx(2 / 3)
    assert metrics["prediction_histogram"] == [3, 0]
    assert metrics["prediction_entropy_nats"] == 0
    rows = [{**metrics, "warnings": metrics["warnings"].copy(), "accuracy_pct": 100 * metrics["accuracy"],
             "majority_accuracy_pct": 100 * metrics["majority_accuracy"], "tier": 2,
             "stage": "pilot", "dataset": "Synthetic", "budget_retention": 0.7, "method": "fixed_gcn"}
            for _ in range(2)]
    add_warnings(rows)
    assert all("identical_predictions_across_seeds" in r["warnings"] for r in rows)


def test_checkpoint_resume_and_fail_closed(tmp_path, setup):
    config, graph, locked_targets = setup
    job = replace(next(j for j in plan(config) if j.method == "fixed_gcn"), stage="locked")
    identity = {"timings": False}

    def execute(mark):
        return run_seed(graph, locked_targets, job, config, "cpu", tmp_path, identity, mark)

    assert checkpoint(tmp_path, job, identity, graph.dataset_id, execute, resume=True) == "complete"
    assert checkpoint(tmp_path, job, identity, graph.dataset_id, pytest.fail, resume=True) == "skipped_verified"
    result = tmp_path / "runs" / f"{job.key}.json"
    record = read_json(result)
    assert record["test_reads"] == 1
    with pytest.raises(ValueError, match="Incompatible"):
        checkpoint(tmp_path, job, identity, "another dataset", pytest.fail, resume=True)
    record["test"]["accuracy"] = 1.0 - record["test"]["accuracy"]
    record["test"]["prediction_hash"] = "altered"
    write_json(result, record)
    with pytest.raises(ValueError, match="Incompatible"):
        checkpoint(tmp_path, job, identity, graph.dataset_id, pytest.fail, resume=True)

    def interrupt(mark):
        mark({"epoch": 1})
        raise RuntimeError("interrupted after test boundary")

    next_job = replace(job, seed=job.seed + 2)
    with pytest.raises(RuntimeError, match="interrupted"):
        checkpoint(tmp_path, next_job, identity, graph.dataset_id, interrupt, resume=True)
    with pytest.raises(RuntimeError, match="already have been accessed"):
        checkpoint(tmp_path, next_job, identity, graph.dataset_id, pytest.fail, resume=True, failed_only=True)


def test_historical_inventory_duplicates_and_malformed_rows(tmp_path):
    common = {"dataset": {"name": "Flickr", "normalize_features": True}, "condition": "ugs",
              "seed": 11, "retention": 0.7, "test": {"accuracy": 0.42}}
    for prefix in ("x", "y"):
        write_json(tmp_path / prefix / "seed_11.json", common)
    write_json(tmp_path / "seed_11_pretest.json", common)
    (tmp_path / "seed_bad.json").write_text("{invalid}")
    rows = historical_rows(tmp_path)
    assert len(rows) == 4
    assert sum(r["possible_duplicate"] for r in rows) == 2
    assert sum(r["status"] == "INCOMPLETE" for r in rows) == 1
    assert sum(r["status"] == "INVALID_JSON" for r in rows) == 1


def test_wilcoxon_scope_all_zero_and_missing_seed():
    config = load_config(ROOT / "configs/extension/journal_v1.yaml")
    methods = {"learned_forest_joint_nsga2", "learned_joint_random"}
    jobs = [j for j in plan(config) if j.tier == 3 and j.method in methods]
    rows = [{**j.to_dict(), "split_id": "public", "dataset_id": "abc", "preprocessing": "normalized",
             "accuracy_pct": 80., "operator_v1": 100 if j.method == "learned_forest_joint_nsga2" else 120,
             "passed_ceiling": True}
            for j in jobs]
    tests, _ = comparisons(rows, jobs)
    assert len(tests) == 2
    assert {r["metric"]: r["outcome"] for r in tests} == {"accuracy_pct": "=", "operator_v1": "+"}
    assert all(r["status"] == "unavailable" for r in comparisons(rows[:-1], jobs)[0])
    with pytest.raises(ValueError, match="Duplicate"):
        comparisons([*rows, rows[0]], jobs)


def test_tiers_seed_separation_and_baseline_controls():
    config = load_config(ROOT / "configs/extension/journal_v1.yaml")
    jobs = plan(config)
    assert len({j.seed for j in jobs if j.tier == 3}) == 30
    assert len({j.key for j in jobs}) == len(jobs)
    assert not {j.seed for j in jobs if j.stage == "pilot"} & {j.seed for j in jobs if j.stage == "locked"}
    for job in jobs:
        if job.method == "dropedge":
            assert job.retention == 1 and job.budget_retention < 1


def test_cli_dry_run_does_not_write_seed_records(tmp_path):
    output = tmp_path / "untouched"
    result = subprocess.run(
        [sys.executable, "scripts/run_extension.py", "run", "--dry-run", "--tier", "3",
         "--dataset", "Cora", "--method", "learned_forest_joint_nsga2", "--output", str(output)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    assert "30 planned jobs. No training." in result.stdout
    assert not output.exists()


def test_evidence_archive_has_checksums_and_excludes_files_outside_analysis(tmp_path):
    root = tmp_path / "analysis"
    root.mkdir()
    (root / "README.md").write_bytes(b"Evidence packaging fixture\n")
    (tmp_path / "checkpoint.pt").touch()
    archive = tmp_path / "evidence.zip"
    package_evidence(root, archive)
    with ZipFile(archive) as evidence:
        paths = sorted(evidence.namelist())
        assert paths == ["GROUP16_FINAL_EVIDENCE/CHECKSUMS.sha256", "GROUP16_FINAL_EVIDENCE/README.md"]
        assert evidence.read(paths[0]).decode().split()[0] == hashlib.sha256(evidence.read(paths[1])).hexdigest()
    with pytest.raises(ValueError, match="new archive"):
        package_evidence(root, archive)


def test_single_class_ugs_excludes_whole_pareto_group_without_mutating_diagnostics():
    group = {"tier": 3, "stage": "locked", "dataset": "Cora", "budget_retention": 0.7}
    ugs = {**group, "method": "ugs_local_nonnegative_v1"}
    gcn = {**group, "method": "tuned_gcn"}
    rows = [{**ugs, "seed": 8201, "unique_predicted_classes": 1},
            {**ugs, "seed": 8202, "unique_predicted_classes": 4},
            {**gcn, "seed": 8201, "unique_predicted_classes": 5}]
    seed_rows, means, excluded = pareto_inputs(rows, [ugs, gcn])
    assert seed_rows == [rows[2]]
    assert means == [gcn]
    assert excluded == [{**ugs, "reason": "single_class_ugs_seed"}]
    assert len(rows) == 3


def test_no_ugs_profile_has_separate_manifest_and_exclusion_ledger(tmp_path):
    command = [sys.executable, "scripts/run_extension.py", "statistics", "--config",
               "configs/extension/journal_minimum_v1.yaml", "--output", str(tmp_path)]
    subprocess.run([*command, "--analysis-config", "configs/extension/analysis/no_ugs.yaml"],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    root = tmp_path / "analysis_no_ugs"
    assert not (tmp_path / "analysis").exists()
    assert "ugs_local_nonnegative_v1" not in (root / "experiment_manifest.csv").read_text()
    assert (root / "analysis_profile_exclusions.csv").read_text().count("predeclared_no_ugs_analysis") == 15
    assert read_json(root / "protocol_summary.json")["historical_outcomes_imported"] == 0


@pytest.mark.parametrize(("name", "count", "seeds"), [
    ("a", 165, 15), ("b", 990, 30), ("b_15", 495, 15), ("c", 1920, 30),
])
def test_frozen_confirmation_scopes(name, count, seeds):
    config = load_config(ROOT / f"configs/extension/confirmation_{name}_v1.yaml")
    jobs = plan(config)
    assert len(jobs) == count
    assert {j.seed for j in jobs} == set(range(8201, 8201 + seeds))
    assert all(j.stage == "locked" and j.status == "feasible" for j in jobs)
    assert all(j.search_budget == 40 for j in jobs if j.method == "learned_forest_joint_nsga2")


def test_real_cora_pilot_is_validation_only_and_keeps_equal_budgets():
    config = load_config(ROOT / "configs/extension/cora_real_pilot_v1.yaml")
    jobs = plan(config)
    assert len(jobs) == 18
    assert {j.dataset for j in jobs} == {"Cora"}
    assert {j.seed for j in jobs} == {9101, 9102, 9103}
    assert all(j.stage == "pilot" and j.budget_retention == 0.7 for j in jobs)
    assert {j.search_budget for j in jobs if j.method != "learned_ranked_forest"} == {20}
    assert config["tuning_selection"] == "accuracy_band"


def test_pilot_results_root_rejects_a_locked_configuration():
    completed = subprocess.run(
        [sys.executable, "scripts/run_extension.py", "run", "--dry-run", "--tier", "3",
         "--dataset", "Cora", "--output", "results/extension_pilot"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert completed.returncode == 2
    assert "requires a validation-only configuration" in completed.stderr


def test_runtime_estimate_reads_saved_manifest_and_verified_seed(tmp_path):
    prefix = [sys.executable, "scripts/run_extension.py"]
    options = ["--config", "configs/extension/synthetic.yaml", "--tier", "2", "--method", "fixed_gcn"]
    reference = tmp_path / "reference"
    subprocess.run([*prefix, "run", *options, "--seed-range", "9101:9101", "--output", str(reference)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    estimate = subprocess.run([*prefix, "estimate-runtime", *options, "--output", str(tmp_path / "pending"),
                               "--timing-evidence", str(reference)],
                              cwd=ROOT, check=True, capture_output=True, text=True)
    result = json.loads(estimate.stdout)
    assert result["groups"][0]["observations"] == 1
    assert result["groups"][0]["pending"] == 2
    assert result["known_serial_hours"] > 0
