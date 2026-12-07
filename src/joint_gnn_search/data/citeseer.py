"""Checksum-validated CiteSeer loading for untouched confirmation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from joint_gnn_search.config import DatasetConfig
from joint_gnn_search.data.cora import edge_statistics, validate_split_masks


EXPECTED_CITESEER_PUBLIC_STATISTICS: dict[str, Any] = {
    "num_nodes": 3327,
    "num_features": 3703,
    "num_classes": 6,
    "stored_edge_entries": 9104,
    "unique_stored_edge_entries": 9104,
    "duplicate_stored_edge_entries": 0,
    "input_self_loop_entries": 0,
    "unique_undirected_edges_excluding_self_loops": 4552,
    "is_undirected": True,
    "split_counts": {
        "train": 120,
        "validation": 500,
        "test": 1000,
        "unassigned": 1707,
    },
}

EXPECTED_CITESEER_RAW_SHA256 = {
    "ind.citeseer.allx": "2ac30345d95c9ec933a817ee0bdd6a5f077f8c184a20e696910192d534414668",
    "ind.citeseer.ally": "f704b2d986dde6c2669934de1f3ae5696a6cf9455c0f6b2646a2d135ea0a1c95",
    "ind.citeseer.graph": "d79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7",
    "ind.citeseer.test.index": "2af990671580b6b2df5d158d1038f8292e30c9cd821b5453f399659b25b723d4",
    "ind.citeseer.tx": "539a8906a2da97628d212f2fdd668c109a8b3f0d36574b59e5d3fd5b5303da21",
    "ind.citeseer.ty": "55e5bd1ba1e733a04598753ad1a8d57957f4b8f89e74519f41f4f4938767e4ce",
    "ind.citeseer.x": "d20de19150741e555de0ed037195630fc194114ebc7fd72ced62810148aa22f6",
    "ind.citeseer.y": "8ba87e515d8e3ee3cf52f6d2c5b86aa73f11ecad825a808455209ec26cd54924",
}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_citeseer_contract(statistics: dict[str, Any]) -> None:
    for field, expected in EXPECTED_CITESEER_PUBLIC_STATISTICS.items():
        observed = statistics.get(field)
        if observed != expected:
            raise ValueError(
                f"CiteSeer public dataset contract mismatch for {field}: "
                f"expected {expected!r}, observed {observed!r}."
            )
    raw_hashes = {
        Path(record["path"]).name: record["sha256"]
        for record in statistics.get("files", [])
        if record.get("kind") == "raw"
    }
    if raw_hashes != EXPECTED_CITESEER_RAW_SHA256:
        raise ValueError("CiteSeer raw-file checksums do not match the frozen Planetoid artifact.")


def load_citeseer(config: DatasetConfig) -> tuple[Data, dict[str, Any]]:
    """Load and validate the frozen PyG Planetoid CiteSeer public split."""

    if config.name != "CiteSeer" or config.split != "public":
        raise ValueError("The confirmation loader requires CiteSeer with the public split.")
    dataset = Planetoid(
        root=config.root,
        name=config.name,
        split=config.split,
        transform=NormalizeFeatures() if config.normalize_features else None,
    )
    data = dataset[0]
    validate_split_masks(data)
    graph_stats = edge_statistics(data.edge_index, data.num_nodes)
    if config.require_undirected and not graph_stats["is_undirected"]:
        raise ValueError("CiteSeer input graph is not symmetric.")
    files = []
    for kind, paths in (("raw", dataset.raw_paths), ("processed", dataset.processed_paths)):
        for path in paths:
            file_path = Path(path)
            if file_path.is_file():
                files.append({"kind": kind, "path": str(file_path), "sha256": _sha256(file_path)})
    statistics: dict[str, Any] = {
        "source": "torch_geometric.datasets.Planetoid",
        "name": config.name,
        "split": config.split,
        "normalize_features": config.normalize_features,
        "num_nodes": int(data.num_nodes),
        "num_features": int(dataset.num_features),
        "num_classes": int(dataset.num_classes),
        "split_counts": {
            "train": int(data.train_mask.sum()),
            "validation": int(data.val_mask.sum()),
            "test": int(data.test_mask.sum()),
            "unassigned": int((~(data.train_mask | data.val_mask | data.test_mask)).sum()),
        },
        "files": files,
        **graph_stats,
    }
    validate_citeseer_contract(statistics)
    return data, statistics
