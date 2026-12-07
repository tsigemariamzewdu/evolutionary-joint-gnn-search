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
