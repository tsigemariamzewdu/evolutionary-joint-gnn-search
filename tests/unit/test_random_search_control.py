import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import random_search_control as control


def test_hypervolume_known_areas():
    assert control.hypervolume([]) == 0
    assert control.hypervolume([(0.5, 0.5)]) == pytest.approx(0.25)
    assert control.hypervolume([(0.5, 0.5), (0.25, 0.75), (0.6, 0.6)]) == pytest.approx(0.25 + 0.25 * 0.25)
    assert control.hypervolume([(0.25, 0.75), (0.5, 0.5)]) == control.hypervolume([(0.5, 0.5), (0.25, 0.75)])


def test_analysis_refuses_unfinished_data(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"dataset": "Cora", "kind": "search", "method": "full_repaired_joint:knee_300", "seed": 5101, "test_reads": 1}) + "\n")
    with pytest.raises(SystemExit, match="not finished"):
        control.analyze("Cora", path, tmp_path / "none.jsonl")


def test_analysis_on_synthetic_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "ceiling", lambda name: 100)

    def write(path, kind, gain):
        rows = []
        for i, seed in enumerate(control.rs.SEEDS):
            log = [[0.5 + (gain if k >= 10 else 0) + i / 1000, 50 + k % 7, 60] for k in range(300)]
            for rule in control.RULES:
                rows.append({"dataset": "Cora", "kind": kind, "method": f"full_repaired_joint:{rule}", "seed": seed, "test_reads": 1,
                             "test": {"accuracy": 50 + 100 * gain + i / 10}, **({"evaluations": log} if rule == control.RULES[0] else {})})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write(tmp_path / "evolved.jsonl", "search", 0.02)
    write(tmp_path / "drawn.jsonl", "random_search", 0.0)
    control.analyze("Cora", tmp_path / "evolved.jsonl", tmp_path / "drawn.jsonl")
    result = json.loads((tmp_path / "analysis_Cora.json").read_text())
    assert [t["outcome"] for t in result["tests"]] == ["win", "win"]
    assert result["tests"][0]["difference"] == pytest.approx(2.0)
    assert result["tests"][1]["difference"] == pytest.approx(0.02 * 0.5)
    assert result["curves"]["evolution best validation"][0] == result["curves"]["random best validation"][0]
