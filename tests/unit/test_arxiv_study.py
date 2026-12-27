import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import arxiv_study as study


@pytest.fixture(autouse=True)
def allow_nondeterministic_ops():
    """Other tests switch strict determinism on; the MPS backend cannot run this gradient with it."""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(before)


def test_matrix_matches_gcn_normalization():
    edges = np.array([[0, 1], [1, 2], [1, 3]])
    dense = study.matrix(edges, 5).to_dense()
    a = torch.eye(5)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    d = a.sum(1).rsqrt()
    assert torch.allclose(dense, d[:, None] * a * d, atol=1e-6)


def test_propagation_and_gradient_match_the_dense_product():
    edges, weight = np.array([[0, 1], [1, 2], [1, 3]]), np.array([1.0, 2.0, 0.5])
    a = study.matrix(edges, 5, weight).to_dense()
    x = torch.randn(5, 3)
    y = x.to(study.device()).requires_grad_()
    out = study.propagation(edges, 5, weight)(y)
    c = torch.randn(5, 3)
    (out * c.to(study.device())).sum().backward()
    assert torch.allclose(out.detach().cpu(), a @ x, atol=1e-5)
    assert torch.allclose(y.grad.cpu(), a.T @ c, atol=1e-5)


def test_analysis_refuses_unfinished_levels(tmp_path):
    row = lambda q, k, s: {"rule": q, "retention": k, "seed": s, "edges": 9, "extra_components": 0, "test_reads": 1,
                           "test": 60 + s % 5 + (1 if q == study.TRAINED else 0)}
    rows = [row(*t) for t in study.tasks(study.SEEDS)]
    path = tmp_path / "outcomes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    study.analyze(path)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["finished"] == [0.2] and [t["outcome"] for t in result["tests"]] == ["win"] * 4
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:20]))
    with pytest.raises(SystemExit, match="no score shown"):
        study.analyze(path)
