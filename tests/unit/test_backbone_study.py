import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import backbone_study as study


def ring(n=40):
    return np.array([(i, i + 1) for i in range(n - 1)] + [(0, j) for j in range(2, n)])


def test_dspar_keeps_the_exact_number_of_edges():
    edges = ring()
    for seed in range(20):
        kept, weight = study.dspar(edges, 50, seed, 40)
        assert len(kept) == len(set(kept)) == 50 == len(weight) and (weight > 0).all()
    assert (study.dspar(edges, 50, 1, 40)[0] == study.dspar(edges, 50, 1, 40)[0]).all()


def test_dspar_prefers_edges_between_low_degree_nodes():
    edges = ring()
    degree = np.bincount(edges.ravel())
    p = 1 / degree[edges[:, 0]] + 1 / degree[edges[:, 1]]
    hits = sum(np.bincount(study.dspar(edges, 20, s, 40)[0], minlength=len(edges)) for s in range(400))
    assert np.corrcoef(hits, p)[0, 1] > 0.9


@pytest.mark.parametrize("backbone", study.BACKBONES)
def test_every_backbone_builds_and_learns(backbone):
    config = {"shape": study.SHAPES[backbone][0], "dropout": 0.3}
    model = study.build(backbone, 6, 3, config)
    edges = torch.from_numpy(ring(12)).t()
    out = model(torch.randn(12, 6), torch.cat([edges, edges.flip(0)], 1))
    assert out.shape == (12, 3)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_edge_weights_change_the_output():
    edges = torch.from_numpy(ring(12)).t()
    both, x = torch.cat([edges, edges.flip(0)], 1), torch.randn(12, 6)
    for backbone in ("gcn", "gcnii", "appnp"):
        model = study.build(backbone, 6, 3, {"shape": study.SHAPES[backbone][0], "dropout": 0.0}).eval()
        plain = model(x, both)
        model.weight = torch.ones(both.shape[1])
        assert torch.allclose(model(x, both), plain, atol=1e-5)
        model.weight = torch.linspace(0.1, 3, both.shape[1])
        assert not torch.allclose(model(x, both), plain, atol=1e-3)


def test_analysis_needs_complete_backbones(tmp_path):
    rows = [{"dataset": "Cora", "backbone": b, "rule": q, "seed": s, "edges": 5, "extra_components": 0, "test_reads": 1,
             "test": {"accuracy": 70.0 + s % 7 + (1.0 if q == study.TRAINED else 0.0)}}
            for b in ("gcn", "appnp") for q in study.RULES for s in study.SEEDS]
    path = tmp_path / "outcomes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    study.analyze(path, names=("Cora",))
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["finished"] == ["gcn"] and len(result["tests"]) == 4
    assert {t["outcome"] for t in result["tests"]} == {"win"}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:5]))
    with pytest.raises(SystemExit, match="no score shown"):
        study.analyze(path, names=("Cora",))
