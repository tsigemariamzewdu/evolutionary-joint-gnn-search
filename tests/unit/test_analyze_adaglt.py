import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import analyze_adaglt as study


def write(folder, name, seeds, offset):
    for s in seeds:
        (folder / f"{name}_seed{s}.json").write_text(json.dumps({
            "arguments": {"seed": s}, "status": "completed", "test_reads": 1, "official_files_modified": [], "test_accuracy": 70 + s % 4 + offset,
            "kept_percent_without_self_loops": [70, 70], "undirected_edges_used": 7, "undirected_edges": 10}))


def test_refuses_unfinished_runs_and_pairs_by_seed(tmp_path):
    seeds = range(1, 16)
    outcomes = tmp_path / "outcomes.jsonl"
    outcomes.write_text("".join(json.dumps({"dataset": d, "kind": "search", "method": "full_repaired_joint:accuracy_first_300", "seed": s,
                                            "test": {"accuracy": 70 + s % 4}}) + "\n" for d in ("Cora", "CiteSeer") for s in seeds))
    write(tmp_path, "cora", range(1, 15), 1)
    with pytest.raises(SystemExit, match="no score shown"):
        study.analyze(tmp_path, outcomes, seeds)
    write(tmp_path, "cora", seeds, 1)
    study.analyze(tmp_path, outcomes, seeds)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["unfinished"] == ["CiteSeer"] and len(result["tests"]) == 1
    assert result["tests"][0]["outcome"] == "loss" and result["tests"][0]["difference"] == pytest.approx(-1)
