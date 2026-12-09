import torch

from joint_gnn_search.sparsification.dropedge import DropEdgeSampler
from joint_gnn_search.sparsification.edges import unique_undirected_edges


def _edge_index() -> torch.Tensor:
    pairs = torch.tensor(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        dtype=torch.long,
    )
    return torch.cat((pairs, pairs.flip(dims=(1,))), dim=0).t().contiguous()


def test_dropedge_is_exact_symmetric_and_epoch_deterministic() -> None:
    edge_index = _edge_index()
    sampler = DropEdgeSampler(edge_index, num_nodes=4, retention_ratio=0.5, seed=71)

    first = sampler.sample(1)
    repeated = sampler.sample(1)
    second = sampler.sample(2)

    assert torch.equal(first, repeated)
    assert unique_undirected_edges(first).shape[0] == 3
    assert first.shape[1] == 6
    assert not torch.equal(first, second)
    stored = {tuple(pair) for pair in first.t().tolist()}
    assert all((destination, source) in stored for source, destination in stored)


def test_dropedge_rejects_invalid_epoch_and_retention() -> None:
    edge_index = _edge_index()
    try:
        DropEdgeSampler(edge_index, num_nodes=4, retention_ratio=0.0, seed=1)
    except ValueError as error:
        assert "retention_ratio" in str(error)
    else:
        raise AssertionError("zero retention should fail")

    sampler = DropEdgeSampler(edge_index, num_nodes=4, retention_ratio=0.5, seed=1)
    try:
        sampler.sample(0)
    except ValueError as error:
        assert "one-based" in str(error)
    else:
        raise AssertionError("epoch zero should fail")
