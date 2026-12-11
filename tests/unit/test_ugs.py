import torch

from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.sparsification.edges import unique_undirected_edges


def _model() -> UGSTwoLayerGCN:
    edges = torch.tensor(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        dtype=torch.long,
    )
    return UGSTwoLayerGCN(5, 4, 3, edges, num_nodes=4, dropout=0.0)


def test_ugs_model_ties_directions_and_masks_weights() -> None:
    model = _model()
    features = torch.randn((4, 5), generator=torch.Generator().manual_seed(4))

    logits, embeddings = model.forward_with_embeddings(features)
    edge_penalty, weight_penalty = model.mask_l1()

    assert logits.shape == (4, 3)
    assert embeddings.shape == (4, 4)
    assert edge_penalty.item() == 6
    assert weight_penalty.item() == 32
    assert len(model.base_parameters()) > 0


def test_ugs_pruning_is_exact_global_and_deployment_graph_is_symmetric() -> None:
    model = _model()
    with torch.no_grad():
        model.edge_mask_train.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))
        first, second = model.weight_mask_modules
        first.trainable.copy_(
            torch.arange(1, first.trainable.numel() + 1).reshape_as(first.trainable)
        )
        second.trainable.copy_(
            torch.arange(1, second.trainable.numel() + 1).reshape_as(second.trainable)
        )

    masks = model.prune_by_soft_magnitude(0.5, weight_prune_fraction=0.25)
    sparse_edges = model.sparse_edge_index()

    assert masks.retained_edges == 3
    assert masks.retained_weights == 24
    assert unique_undirected_edges(sparse_edges).shape[0] == 3
    assert sparse_edges.shape[1] == 6


def test_ugs_reset_can_freeze_soft_masks() -> None:
    model = _model()
    model.reset_soft_masks(trainable=False)

    assert all(not parameter.requires_grad for parameter in model.mask_parameters())
    assert all(torch.all(parameter == 1) for parameter in model.mask_parameters())


def test_ugs_uses_physically_sparse_graph_after_mask_discovery() -> None:
    model = _model()
    model.eval()
    features = torch.randn((4, 5), generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        model.edge_mask_train.zero_()
        soft_mask_logits = model(features)
        sparse_graph_logits = model(features, model.sparse_edge_index())

    assert not torch.allclose(soft_mask_logits, sparse_graph_logits)
