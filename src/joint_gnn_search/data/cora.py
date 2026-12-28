"""Cora loading with explicit split and edge conventions."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from joint_gnn_search.config import DatasetConfig


EXPECTED_CORA_PUBLIC_STATISTICS: dict[str, Any] = {
    "num_nodes": 2708,
    "num_features": 1433,
    "num_classes": 7,
    "stored_edge_entries": 10556,
    "unique_stored_edge_entries": 10556,
    "duplicate_stored_edge_entries": 0,
    "input_self_loop_entries": 0,
    "unique_undirected_edges_excluding_self_loops": 5278,
    "is_undirected": True,
    "split_counts": {
        "train": 140,
        "validation": 500,
        "test": 1000,
        "unassigned": 1068,
    },
}

EXPECTED_CORA_RAW_SHA256 = {
    "ind.cora.allx": "9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543",
    "ind.cora.ally": "2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71",
    "ind.cora.graph": "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d",
    "ind.cora.test.index": "297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875",
    "ind.cora.tx": "b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a",
    "ind.cora.ty": "41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad",
    "ind.cora.x": "23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab",
    "ind.cora.y": "94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1",
}


def validate_split_masks(data: Data) -> None:
    """Validate one-dimensional, non-overlapping train/validation/test masks."""

    masks: dict[str, Tensor] = {}
    for split in ("train", "val", "test"):
        attribute = f"{split}_mask"
        if not hasattr(data, attribute):
            raise ValueError(f"Dataset is missing {attribute}.")
        mask = getattr(data, attribute)
        if mask.dtype != torch.bool or mask.ndim != 1 or mask.numel() != data.num_nodes:
            raise ValueError(f"{attribute} must be a 1-D boolean mask with one value per node.")
        if int(mask.sum()) == 0:
            raise ValueError(f"{attribute} cannot be empty.")
        masks[split] = mask

    if torch.any(masks["train"] & masks["val"]):
        raise ValueError("Training and validation masks overlap.")
    if torch.any(masks["train"] & masks["test"]):
        raise ValueError("Training and test masks overlap.")
    if torch.any(masks["val"] & masks["test"]):
        raise ValueError("Validation and test masks overlap.")


def edge_statistics(edge_index: Tensor, num_nodes: int) -> dict[str, Any]:
    """Count stored edges and unique unordered input edges.

    PyG normally stores an undirected edge twice, once in each direction. The
    unique-undirected count canonicalizes each non-self-loop pair as (min, max).
    Model-generated GCN self-loops are not present in this input count.
    """

    if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges] and dtype torch.long.")
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes):
        raise ValueError("edge_index contains a node outside the valid range.")

    edges = edge_index.detach().cpu().t().contiguous()
    unique_stored = torch.unique(edges, dim=0)
    unique_pairs = {tuple(edge) for edge in unique_stored.tolist()}
    structurally_undirected = all(
        (destination, source) in unique_pairs
        for source, destination in unique_pairs
    )
    loops = edges[:, 0] == edges[:, 1]
    non_loops = edges[~loops]
    if non_loops.numel():
        canonical = torch.stack(
            (torch.minimum(non_loops[:, 0], non_loops[:, 1]),
             torch.maximum(non_loops[:, 0], non_loops[:, 1])),
            dim=1,
        )
        unique_undirected = int(torch.unique(canonical, dim=0).shape[0])
    else:
        unique_undirected = 0

    return {
        "stored_edge_entries": int(edges.shape[0]),
        "unique_stored_edge_entries": int(unique_stored.shape[0]),
        "duplicate_stored_edge_entries": int(edges.shape[0] - unique_stored.shape[0]),
        "input_self_loop_entries": int(loops.sum()),
        "unique_undirected_edges_excluding_self_loops": unique_undirected,
        # Symmetry is a property of the unique input-edge set. Duplicate
        # multiplicities are reported separately and do not make an otherwise
        # symmetric graph directed.
        "is_undirected": structurally_undirected,
        "edge_counting_convention": (
            "stored entries count edge_index columns; unique undirected edges canonicalize "
            "non-self-loop pairs; self-loops added inside GCNConv are excluded"
        ),
    }


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cora_contract(statistics: dict[str, Any]) -> None:
    """Reject a Cora artifact that differs from the approved public dataset."""

    for field, expected in EXPECTED_CORA_PUBLIC_STATISTICS.items():
        observed = statistics.get(field)
        if observed != expected:
            raise ValueError(
                f"Cora public dataset contract mismatch for {field}: "
                f"expected {expected!r}, observed {observed!r}."
            )

    raw_hashes = {
        Path(record["path"]).name: record["sha256"]
        for record in statistics.get("files", [])
        if record.get("kind") == "raw"
    }
    if raw_hashes != EXPECTED_CORA_RAW_SHA256:
        raise ValueError(
            "Cora raw-file checksums do not match the approved Planetoid public dataset."
        )


def load_cora(config: DatasetConfig) -> tuple[Data, dict[str, Any]]:
    """Load the approved PyG Planetoid Cora public split and validate it."""

    transform = NormalizeFeatures() if config.normalize_features else None
    dataset = Planetoid(
        root=config.root,
        name=config.name,
        split=config.split,
        transform=transform,
    )
    data = dataset[0]
    validate_split_masks(data)
    # The public training split contains every class. PyG's generic
    # num_classes property inspects the complete label vector.
    train_classes = torch.unique(data.y[data.train_mask])
    expected_classes = torch.arange(EXPECTED_CORA_PUBLIC_STATISTICS["num_classes"], device=train_classes.device)
    if not torch.equal(train_classes, expected_classes):
        raise ValueError("The Cora training split does not contain the expected class IDs.")
    graph_stats = edge_statistics(data.edge_index, data.num_nodes)
    if config.require_undirected and not graph_stats["is_undirected"]:
        raise ValueError("Cora input graph is not symmetric under the approved protocol.")

    files = []
    for kind, paths in (("raw", dataset.raw_paths), ("processed", dataset.processed_paths)):
        for path in paths:
            file_path = Path(path)
            if file_path.is_file():
                files.append(
                    {
                        "kind": kind,
                        "path": str(file_path),
                        "sha256": _sha256(file_path),
                    }
                )

    stats: dict[str, Any] = {
        "source": "torch_geometric.datasets.Planetoid",
        "name": config.name,
        "split": config.split,
        "normalize_features": config.normalize_features,
        "num_nodes": int(data.num_nodes),
        "num_features": int(dataset.num_features),
        "num_classes": int(train_classes.numel()),
        "split_counts": {
            "train": int(data.train_mask.sum()),
            "validation": int(data.val_mask.sum()),
            "test": int(data.test_mask.sum()),
            "unassigned": int((~(data.train_mask | data.val_mask | data.test_mask)).sum()),
        },
        "files": files,
        **graph_stats,
    }
    validate_cora_contract(stats)
    return data, stats
