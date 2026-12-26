import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import final_skeleton_test as final  # noqa: E402


def rows(gain):
    return [
        {"dataset": d, "rule": r, "seed": s, "edges": 10, "extra_components": 0,
         "test": 70 + 0.01 * (s % 7) + (gain * (1 + 0.1 * (s % 5)) if r == final.METHOD else 0)}
        for d in final.SETTINGS for r in final.RULES for s in final.FINAL_SEEDS
    ]


def test_locked_without_matching_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "APPROVAL", tmp_path / "approval.json")
    with pytest.raises(SystemExit, match="LOCKED"):
        final.check_approval()
    final.APPROVAL.write_text('{"approved_by": "x", "protocol_sha256": "other"}')
    with pytest.raises(SystemExit, match="LOCKED"):
        final.check_approval()


def test_final_seeds_are_new():
    assert len(final.FINAL_SEEDS) == 15
    assert not set(final.FINAL_SEEDS) & ({11, 22, 33, 44, 55} | set(range(3101, 3116)))


@pytest.mark.parametrize("gain, outcome", [(1.0, "win"), (-1.0, "loss"), (0.0, "tie")])
def test_analysis_outcomes(gain, outcome):
    tests = final.analyze(rows(gain), final.FINAL_SEEDS)["tests"]
    assert len(tests) == 12
    assert {t["outcome"] for t in tests} == {outcome}


def test_analysis_refuses_missing_runs():
    with pytest.raises(SystemExit, match="INCOMPLETE"):
        final.analyze(rows(1.0)[:-1], final.FINAL_SEEDS)
