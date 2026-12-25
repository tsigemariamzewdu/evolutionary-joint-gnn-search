"""Official GraphSAINT Flickr loading for the comparative benchmark."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from torch_geometric.data import Data
from torch_geometric.datasets import Flickr

from joint_gnn_search.config import DatasetConfig
from joint_gnn_search.data.cora import edge_statistics, validate_split_masks


# The published Flickr features are used unchanged. Row normalization suits the
# sparse bag-of-words Planetoid features, but it shrinks these dense features to
# a standard deviation of about 0.004 and leaves models badly under-trained.
FLICKR_DATASET_CONFIG = DatasetConfig(
    name="Flickr",
    root="data/Flickr",
    split="official",
    normalize_features=False,
)

EXPECTED_FLICKR_STATISTICS: dict[str, Any] = {
    "num_nodes": 89250,
    "num_features": 500,
    "num_classes": 7,
    "stored_edge_entries": 899756,
    "split_counts": {
        "train": 44625,
        "validation": 22312,
        "test": 22313,
        "unassigned": 0,
    },
}

EXPECTED_FLICKR_RAW_SHA256 = {
    "adj_full.npz": "6740dc59750ef52a8fa18f73fc495332fa6f0ece8576c1db7196539b9adaca5f",
    "feats.npy": "6f9b6a19d0b9abc8afb82150e9e703149f19c9fb5687f4eb0abcec93b1172e1e",
    "class_map.json": "2d61641459b53870e279be2e141363a5bf8b5e11e6b7aace32553734422fe4f3",
    "role.json": "0435cfbd69918fa1f8ec30a6fc2494a32e46734d56c9a796c5ecc1288a88a6b3",
}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_flickr_contract(statistics: dict[str, Any]) -> None:
    """Validate published dimensions and the fixed 50/25/25 split."""

    for field, expected in EXPECTED_FLICKR_STATISTICS.items():
        observed = statistics.get(field)
        if observed != expected:
            raise ValueError(
                f"Flickr dataset contract mismatch for {field}: "
                f"expected {expected!r}, observed {observed!r}."
            )
    if not statistics.get("is_undirected"):
        raise ValueError("Flickr input graph is not symmetric.")
    if statistics.get("input_self_loop_entries") != 0:
        raise ValueError("Flickr input graph unexpectedly contains self-loops.")


def load_flickr(config: DatasetConfig) -> tuple[Data, dict[str, Any]]:
    """Load PyG's official fixed-split Flickr artifact and validate it."""

    if config.name != "Flickr" or config.split != "official":
        raise ValueError("The Flickr loader requires name=Flickr and split=official.")
    if config.normalize_features:
        raise ValueError("Flickr requires raw features: set normalize_features=False.")
    dataset = Flickr(root=config.root)
    data = dataset[0]
    validate_split_masks(data)
    graph_stats = edge_statistics(data.edge_index, data.num_nodes)
    if config.require_undirected and not graph_stats["is_undirected"]:
        raise ValueError("Flickr input graph is not symmetric.")

    files = []
    for kind, paths in (("raw", dataset.raw_paths), ("processed", dataset.processed_paths)):
        for path in paths:
            file_path = Path(path)
            if file_path.is_file():
                sha256 = _sha256(file_path)
                if kind == "raw":
                    expected = EXPECTED_FLICKR_RAW_SHA256[file_path.name]
                    if sha256 != expected:
                        raise ValueError(
                            f"Flickr raw-file checksum mismatch for {file_path.name}: "
                            f"expected {expected}, observed {sha256}."
                        )
                files.append(
                    {"kind": kind, "path": str(file_path), "sha256": sha256}
                )
    statistics: dict[str, Any] = {
        "source": "torch_geometric.datasets.Flickr",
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
            "unassigned": int(
                (~(data.train_mask | data.val_mask | data.test_mask)).sum()
            ),
        },
        "files": files,
        **graph_stats,
    }
    validate_flickr_contract(statistics)
    return data, statistics
