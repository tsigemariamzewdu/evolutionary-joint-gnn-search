import json
from pathlib import Path

from joint_gnn_search.experiments.reporting import write_json_atomic


def test_atomic_json_writer_leaves_complete_record(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"

    write_json_atomic(destination, {"seed": 11, "complete": True})

    assert json.loads(destination.read_text()) == {"complete": True, "seed": 11}
    assert list(tmp_path.glob("*.tmp")) == []
