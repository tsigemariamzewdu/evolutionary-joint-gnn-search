import json
from pathlib import Path

from joint_gnn_search.experiments.reporting import (
    create_unique_output_directory,
    write_json_atomic,
)


def test_atomic_json_writer_leaves_complete_record(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"

    write_json_atomic(destination, {"seed": 11, "complete": True})

    assert json.loads(destination.read_text()) == {"complete": True, "seed": 11}
    assert list(tmp_path.glob("*.tmp")) == []


def test_output_directory_creation_uses_suffix_on_collision(tmp_path: Path) -> None:
    first = create_unique_output_directory(tmp_path, "experiment_20261210T092059Z")
    second = create_unique_output_directory(tmp_path, "experiment_20261210T092059Z")

    assert first.name == "experiment_20261210T092059Z"
    assert second.name == "experiment_20261210T092059Z_01"
    assert first.is_dir()
    assert second.is_dir()
