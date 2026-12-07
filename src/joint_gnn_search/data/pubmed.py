"""Checksum-validated PubMed loading for deadline-scoped feasibility evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from joint_gnn_search.config import DatasetConfig
from joint_gnn_search.data.cora import edge_statistics, validate_split_masks


EXPECTED_PUBMED_PUBLIC_STATISTICS: dict[str, Any] = {
    "num_nodes": 19717,
    "num_features": 500,
    "num_classes": 3,
    "stored_edge_entries": 88648,
    "unique_stored_edge_entries": 88648,
    "duplicate_stored_edge_entries": 0,
    "input_self_loop_entries": 0,
    "unique_undirected_edges_excluding_self_loops": 44324,
    "is_undirected": True,
    "split_counts": {
        "train": 60,
        "validation": 500,
        "test": 1000,
        "unassigned": 18157,
    },
}

EXPECTED_PUBMED_RAW_SHA256 = {
    "ind.pubmed.allx": "508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e",
    "ind.pubmed.ally": "0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e",
    "ind.pubmed.graph": "5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9",
    "ind.pubmed.test.index": "b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5",
    "ind.pubmed.tx": "4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d",
    "ind.pubmed.ty": "ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd",
    "ind.pubmed.x": "fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33",
    "ind.pubmed.y": "e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3",
}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pubmed_contract(statistics: dict[str, Any]) -> None:
    for field, expected in EXPECTED_PUBMED_PUBLIC_STATISTICS.items():
        observed = statistics.get(field)
        if observed != expected:
            raise ValueError(
                f"PubMed public dataset contract mismatch for {field}: "
                f"expected {expected!r}, observed {observed!r}."
            )
    raw_hashes = {
        Path(record["path"]).name: record["sha256"]
        for record in statistics.get("files", [])
        if record.get("kind") == "raw"
    }
    if raw_hashes != EXPECTED_PUBMED_RAW_SHA256:
        raise ValueError("PubMed raw-file checksums do not match the frozen Planetoid artifact.")


def load_pubmed(config: DatasetConfig) -> tuple[Data, dict[str, Any]]:
    """Load and validate the frozen PyG Planetoid PubMed public split."""

    if config.name != "PubMed" or config.split != "public":
        raise ValueError("The PubMed loader requires the public split.")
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
        raise ValueError("PubMed input graph is not symmetric.")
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
    validate_pubmed_contract(statistics)
    return data, statistics
