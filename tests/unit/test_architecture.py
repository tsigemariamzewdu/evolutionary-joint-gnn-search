import pytest
import torch

from joint_gnn_search.models.architecture import (
    ArchitectureSpec,
    ConfigurableGNN,
    architecture_cost,
    architecture_macs,
    architecture_space_cardinality,
    iter_architecture_specs,
    revision_guide_macs,
)


def _tiny_graph() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.randn((4, 6), generator=torch.Generator().manual_seed(7))
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long
    )
    return features, edge_index


def test_space_has_2025_unique_round_trippable_specifications() -> None:
    specifications = list(iter_architecture_specs())
    encodings = [specification.encode() for specification in specifications]

    assert architecture_space_cardinality() == 2025
    assert len(specifications) == 2025
    assert len(set(encodings)) == 2025
    assert [ArchitectureSpec.decode(value) for value in encodings] == specifications


@pytest.mark.parametrize(
    "specification",
    [
        ArchitectureSpec(("gcn", "gcn"), 16, 0.5, False),
        ArchitectureSpec(("sage", "sage"), 32, 0.3, False),
        ArchitectureSpec(("gat", "gat"), 64, 0.0, False),
        ArchitectureSpec(("gcn", "sage", "gat"), 32, 0.3, True),
        ArchitectureSpec(("gat", "gcn", "sage", "gat"), 16, 0.5, True),
    ],
)
def test_representative_models_complete_forward_and_backward(
    specification: ArchitectureSpec,
) -> None:
    features, edge_index = _tiny_graph()
    model = ConfigurableGNN(6, 3, specification)

    logits = model(features, edge_index)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 1])).backward()

    assert logits.shape == (4, 3)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_invalid_specifications_and_encodings_fail_clearly() -> None:
    with pytest.raises(ValueError, match="depth"):
        ArchitectureSpec(("gcn",), 16, 0.0, False)
    with pytest.raises(ValueError, match="Residual"):
        ArchitectureSpec(("gcn", "gcn"), 16, 0.0, True)
    with pytest.raises(ValueError, match="Unused operator"):
        ArchitectureSpec.decode((2, 0, 0, 1, -1, 0, 0, 0))
    with pytest.raises(ValueError, match="outside the legal range"):
        ArchitectureSpec.decode((2, 0, 3, -1, -1, 0, 0, 0))


@pytest.mark.parametrize(
    ("operators", "expected_parameters", "expected_messages"),
    [
        (("gcn", "gcn"), 23063, 26528),
        (("sage", "sage"), 46103, 21112),
        (("gat", "gat"), 23109, 66320),
    ],
)
def test_parameter_counts_and_cost_proxy_are_independently_checked(
    operators: tuple[str, str],
    expected_parameters: int,
    expected_messages: int,
) -> None:
    specification = ArchitectureSpec(operators, 16, 0.0, False)
    model = ConfigurableGNN(1433, 7, specification)

    cost = architecture_cost(
        model,
        specification,
        stored_directed_edges=10556,
        num_nodes=2708,
    )

    assert cost["trainable_parameters"] == expected_parameters
    assert cost["directed_edge_messages"] == expected_messages


def test_embeddings_and_mac_convention_are_explicit() -> None:
    features, edge_index = _tiny_graph()
    specification = ArchitectureSpec(("gcn", "gcn"), 16, 0.0, False)
    model = ConfigurableGNN(6, 3, specification)

    logits, embeddings = model.forward_with_embeddings(features, edge_index)
    macs = architecture_macs(
        specification,
        stored_directed_edges=6,
        num_nodes=4,
        in_channels=6,
        out_channels=3,
    )

    assert logits.shape == (4, 3)
    assert embeddings.shape == (4, 16)
    assert macs == {
        "message_passing_macs": 190,
        "dense_transformation_macs": 576,
        "reported_total_macs": 766,
    }


def test_revision_guide_mac_equation_is_exact() -> None:
    specification = ArchitectureSpec(("gcn", "sage", "gat"), 32, 0.3, True)

    observed = revision_guide_macs(
        specification,
        num_nodes=100,
        retained_undirected_edges=250,
    )

    assert observed == 3 * (100 * 32**2 + 250 * 32)
    with pytest.raises(ValueError, match="cannot be negative"):
        revision_guide_macs(specification, -1, 250)
