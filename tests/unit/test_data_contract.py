import pytest
import torch
from torch_geometric.data import Data

from joint_gnn_search.data.cora import (
    EXPECTED_CORA_PUBLIC_STATISTICS,
    EXPECTED_CORA_RAW_SHA256,
    edge_statistics,
    validate_cora_contract,
    validate_split_masks,
)
from joint_gnn_search.data.citeseer import (
    EXPECTED_CITESEER_PUBLIC_STATISTICS,
    EXPECTED_CITESEER_RAW_SHA256,
    validate_citeseer_contract,
)
from joint_gnn_search.data.pubmed import (
    EXPECTED_PUBMED_PUBLIC_STATISTICS,
    EXPECTED_PUBMED_RAW_SHA256,
    validate_pubmed_contract,
)


def _data_with_masks() -> Data:
    return Data(
        x=torch.ones((6, 2)),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        train_mask=torch.tensor([True, True, False, False, False, False]),
        val_mask=torch.tensor([False, False, True, True, False, False]),
        test_mask=torch.tensor([False, False, False, False, True, True]),
    )


def test_disjoint_masks_are_accepted() -> None:
    validate_split_masks(_data_with_masks())


def test_overlapping_masks_are_rejected() -> None:
    data = _data_with_masks()
    data.test_mask[0] = True

    with pytest.raises(ValueError, match="Training and test masks overlap"):
        validate_split_masks(data)


def test_edge_statistics_use_unique_undirected_pairs() -> None:
    # Two directions of 0--1, two directions of 1--2, one duplicated entry,
    # and one input self-loop at node 2.
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 1, 2]],
        dtype=torch.long,
    )

    stats = edge_statistics(edge_index, num_nodes=3)

    assert stats["stored_edge_entries"] == 6
    assert stats["unique_stored_edge_entries"] == 5
    assert stats["duplicate_stored_edge_entries"] == 1
    assert stats["input_self_loop_entries"] == 1
    assert stats["unique_undirected_edges_excluding_self_loops"] == 2
    assert stats["is_undirected"] is True


def test_edge_statistics_reject_missing_reverse_edge() -> None:
    edge_index = torch.tensor(
        [[0, 1, 1], [1, 0, 2]],
        dtype=torch.long,
    )

    stats = edge_statistics(edge_index, num_nodes=3)

    assert stats["is_undirected"] is False


def test_cora_contract_rejects_unexpected_statistics() -> None:
    statistics = {
        **EXPECTED_CORA_PUBLIC_STATISTICS,
        "files": [
            {"kind": "raw", "path": name, "sha256": checksum}
            for name, checksum in EXPECTED_CORA_RAW_SHA256.items()
        ],
    }
    statistics["num_nodes"] = 2707

    with pytest.raises(ValueError, match="contract mismatch for num_nodes"):
        validate_cora_contract(statistics)


def test_citeseer_contract_rejects_unexpected_statistics() -> None:
    statistics = {
        **EXPECTED_CITESEER_PUBLIC_STATISTICS,
        "files": [
            {"kind": "raw", "path": name, "sha256": checksum}
            for name, checksum in EXPECTED_CITESEER_RAW_SHA256.items()
        ],
    }
    statistics["num_nodes"] = 3326

    with pytest.raises(ValueError, match="contract mismatch for num_nodes"):
        validate_citeseer_contract(statistics)


def test_pubmed_contract_rejects_unexpected_statistics() -> None:
    statistics = {
        **EXPECTED_PUBMED_PUBLIC_STATISTICS,
        "files": [
            {"kind": "raw", "path": name, "sha256": checksum}
            for name, checksum in EXPECTED_PUBMED_RAW_SHA256.items()
        ],
    }
    statistics["num_nodes"] = 19716

    with pytest.raises(ValueError, match="contract mismatch for num_nodes"):
        validate_pubmed_contract(statistics)
