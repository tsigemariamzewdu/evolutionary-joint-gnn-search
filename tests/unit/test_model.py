import torch

from joint_gnn_search.config import ModelConfig
from joint_gnn_search.models.gcn import GCN
from joint_gnn_search.training.trainer import parameter_count


def test_gcn_output_shape_and_parameter_count() -> None:
    model = GCN(4, 3, ModelConfig(hidden_channels=5, dropout=0.0))
    features = torch.randn(6, 4)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4]],
        dtype=torch.long,
    )

    output = model(features, edge_index)

    assert output.shape == (6, 3)
    # (4 * 5 + 5 bias) + (5 * 3 + 3 bias)
    assert parameter_count(model) == 43
