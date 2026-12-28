import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

from joint_gnn_search.config import DatasetConfig, TrainingConfig
from joint_gnn_search.data import cora
from joint_gnn_search.experiments.extension_analysis import dominates
from joint_gnn_search.experiments.extension_fit import load_graph
from joint_gnn_search.experiments.extension_protocol import fingerprint
from joint_gnn_search.experiments.extension_records import write_json
from joint_gnn_search.experiments.extension_search import MaskSpace, edge_scores, inference_cost
from joint_gnn_search.experiments.optimization_fit import CONFIG, FixedGCNSpec, Pilot, digest, fixed_spec
from joint_gnn_search.experiments.optimization_latency import (
    benchmark, measure_block, per_seed_timing, prepare_verified_pairs, timing_statistics,
)
from joint_gnn_search.sparsification.edges import retained_edge_count, symmetric_edge_index
from joint_gnn_search.training.distillation import TrainingDistillation
from joint_gnn_search.training.trainer import fit_with_validation


def test_kl_direction_temperature_weight_and_no_teacher_gradient():
    teacher = torch.tensor([[0.7, -0.3, 1.1], [2.2, -1.5, 0.6]], requires_grad=True)
    student = torch.tensor([[1.1, 1.6, -0.2], [-0.1, 0.6, 2.3]], requires_grad=True)
    labels = torch.tensor([2, 0])
    t, weight = 2.0, 0.25
    p = (teacher.detach() / t).softmax(1)
    log_q = (student / t).log_softmax(1)
    analytic = (1 - weight) * F.cross_entropy(student, labels) + weight * t**2 * (
        p * (p.log() - log_q)).sum(1).mean()
    loss = TrainingDistillation(teacher, t, weight)(student, labels)
    torch.testing.assert_close(loss, analytic)
    assert not torch.isclose(loss, TrainingDistillation(teacher, 1, weight)(student, labels))
    assert torch.equal(TrainingDistillation(teacher, 4, 0)(student, labels), F.cross_entropy(student, labels))
    loss.backward()
    assert teacher.grad is None and student.grad is not None


def test_only_training_rows_update_and_teacher_not_called_at_inference():
    class Table(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(4, 3) / 4)
            self.calls = 0

        def forward(self, x, edge_index):
            self.calls += 1
            return self.logits

    teacher, student = Table().eval(), Table()
    before_teacher = teacher.logits.detach().clone()
    before_student = student.logits.detach().clone()
    train, validation = torch.tensor([0, 2]), torch.tensor([1])
    x, edges = torch.empty(4, 0), torch.empty(2, 0, dtype=torch.long)
    with torch.inference_mode():
        targets = teacher(x, edges)[train]
    objective = TrainingDistillation(targets, 2, 0.5)
    fit_with_validation(student, x, edges, train, torch.tensor([0, 1]), validation, torch.tensor([0]),
                        3, TrainingConfig(max_epochs=1, patience=1, weight_decay=0),
                        training_objective=objective)
    assert not torch.equal(student.logits[train], before_student[train])
    torch.testing.assert_close(student.logits[[1, 3]], before_student[[1, 3]])
    torch.testing.assert_close(teacher.logits, before_teacher)
    with torch.inference_mode():
        student.eval()(x, edges)
    assert teacher.calls == 1 and teacher.logits.grad is None


def test_retention_grid_nested_exact_and_full_graph():
    config = yaml.safe_load(CONFIG.read_text())
    assert config["search_retentions"] == [0.70, 0.85, 0.95]
    graph, _ = load_graph("Synthetic")
    scores = edge_scores("cosine", graph.edges, graph.features, 9101)
    previous = set()
    for retention in config["retentions"]:
        space = MaskSpace.build(graph.edges, graph.nodes, scores, retention, True)
        selected = space.decode(space.mask())
        pairs = set(map(tuple, selected.tolist()))
        assert len(pairs) == retained_edge_count(len(graph.edges), retention)
        assert previous <= pairs
        assert {tuple(graph.edges[i].tolist()) for i in space.forest} <= pairs
        previous = pairs
    assert torch.equal(selected, graph.edges)
    assert torch.equal(prepare_verified_pairs(selected, graph.nodes, torch.device("cpu")), graph.directed)


def test_mac_reference_and_dominance():
    gcn = FixedGCNSpec(("gcn", "gcn"), 16, 0.5, False)
    co = inference_cost(gcn, 2708, 5278, 1433, 7)
    assert co["operator_v1"] == 62_697_392
    assert co["aggregation_mac_equivalents"] == (2 * 5278 + 2708) * 23
    fixed = inference_cost(fixed_spec(), 2708, 3695, 1433, 7)
    assert fixed["operator_v1"] == 250_286_238
    assert dominates((0.8, 2), (0.8, 3)) and not dominates((0.8, 2), (0.8, 2))


def test_latency_units_and_seed_aggregation():
    clock = iter([0, 1_000_000, 2_000_000, 5_000_000]).__next__
    calls = []
    result = measure_block(lambda: calls.append("forward"), torch.device("cpu"), 2, clock=clock)
    assert calls == ["forward", "forward"] and result == [1.0, 3.0]
    assert timing_statistics(result)["graphs_per_second"] == 500
    medians = [{"seed": 1, "median_ms": 1.0, "p95_ms": 2.0}, {"seed": 2, "median_ms": 3.0, "p95_ms": 4.0}]
    assert per_seed_timing(medians) == {"median_seed_ms": 2.0, "mean_seed_p95_ms": 3.0, "model_seeds": 2}


def test_benchmark_excludes_warmup_and_switching(tmp_path):
    graph, _ = load_graph("Synthetic")
    class CounterModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x, pairs):
            self.calls += 1
            return x

    model = CounterModel().eval()
    pilot = SimpleNamespace(graph=graph, features=graph.features, device=torch.device("cpu"),
                            root=tmp_path, identity="fixture", checkpoint_model=lambda _: (model, graph.edges),
                            config={"timing": {"warmup": 50, "blocks": 5, "prepared_per_block": 3,
                                               "end_to_end_per_block": 2, "order_seed": 5}})
    rows, raw = benchmark(pilot, [{"id": "test", "seed": 9101}], "check")
    assert model.calls == 2 * 50 + 2 * 5 + 25
    assert {r["scenario"]: r["samples"] for r in rows} == {"prepared": 15, "end_to_end": 10}
    with raw.open() as handle:
        assert len(list(csv.DictReader(handle))) == 25
    benchmark(pilot, [{"id": "test", "seed": 9101}], "check")
    assert model.calls == 135
    with pytest.raises(ValueError, match="incompatible"):
        benchmark(pilot, [{"id": "changed", "seed": 9101}], "check")


def test_teacher_cache_identity_and_historical_root_guard(tmp_path, monkeypatch):
    from joint_gnn_search.experiments import optimization_fit

    source = tmp_path / "old"
    (source / "teacher-cache").mkdir(parents=True)
    archive = source / "teacher-cache/old.npz"
    np.savez(archive, probabilities=np.ones((2, 3)))
    monkeypatch.setattr(optimization_fit, "PRIOR", source)
    with pytest.raises(ValueError, match="dedicated"):
        Pilot(source, {}, "cpu")
    pilot = object.__new__(Pilot)
    pilot.root, pilot.identity, pilot._teachers = tmp_path / "new", "identity", {}
    schedule = {"epochs": 1, "patience": 1}
    pilot.pilot = {"training": {"teacher": schedule}}
    pilot.prior = {(optimization_fit.RANK, 9101): {"teacher": {"teacher_artifact_id": "old"}}}
    recipe = {"protocol": pilot.identity, "seed": 9101, "prior_softmax_file_sha256": digest(archive),
              "architecture": fixed_spec().to_dict(), "schedule": schedule}
    path = pilot.root / "teachers" / f"{fingerprint(recipe)}.pt"
    path.parent.mkdir(parents=True)
    torch.save({"recipe": {**recipe, "seed": 9102}}, path)
    write_json(path.with_suffix(".json"), {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="cache identity"):
        pilot.teacher(9101)
    assert archive.is_file()


def test_cora_class_count_never_uses_the_dataset_wide_label_property(monkeypatch):
    class Dataset:
        raw_paths = processed_paths = ()
        num_features = 2

        @property
        def num_classes(self):
            raise AssertionError("Full label vector was accessed for class metadata")

        def __getitem__(self, _):
            return Data(x=torch.zeros(9, 2), edge_index=torch.tensor([[0, 1], [1, 0]]),
                        y=torch.tensor([0, 1, 2, 3, 4, 5, 6, 1, 99]),
                        train_mask=torch.arange(9) < 7, val_mask=torch.arange(9) == 7,
                        test_mask=torch.arange(9) == 8)

    monkeypatch.setattr(cora, "Planetoid", lambda **_: Dataset())
    monkeypatch.setattr(cora, "validate_cora_contract", lambda _: None)
    _, stats = cora.load_cora(DatasetConfig())
    assert stats["num_classes"] == 7
