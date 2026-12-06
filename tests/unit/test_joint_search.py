import random

from joint_gnn_search.models.architecture import ArchitectureSpec
from joint_gnn_search.search.joint import (
    JointSpec,
    baseline_architecture,
    evolutionary_joint_search,
    full_graph_spec,
    random_joint_search,
    sequential_joint_search,
    vary_joint,
)
from joint_gnn_search.sparsification.representations import DirectMaskSpec


def _evaluator(specification: JointSpec) -> dict[str, float]:
    return {
        "fitness": float(
            sum(specification.graph.encoding)
            + sum(specification.architecture.encode())
        )
    }


def test_joint_variation_preserves_graph_and_architecture_invariants() -> None:
    left = JointSpec(
        DirectMaskSpec((True, False, True, False)),
        ArchitectureSpec(("gcn", "sage"), 16, 0.0, False),
    )
    right = JointSpec(
        DirectMaskSpec((False, True, False, True)),
        ArchitectureSpec(("gat", "gcn", "sage"), 64, 0.5, True),
    )

    for seed in range(20):
        child, _ = vary_joint(left, right, "joint", random.Random(seed), 0.8, 0.2, 0.2)
        assert len(child.graph.mask) == 4
        assert any(child.graph.mask)
        assert ArchitectureSpec.decode(child.architecture.encode()) == child.architecture


def test_ablation_variation_freezes_the_required_component() -> None:
    architecture = baseline_architecture()
    left = JointSpec(DirectMaskSpec((True, False, True)), architecture)
    right = JointSpec(DirectMaskSpec((False, True, True)), architecture)

    graph_child, _ = vary_joint(left, right, "graph_only", random.Random(1), 0.8, 0.2, 0.2)
    architecture_child, _ = vary_joint(left, right, "architecture_only", random.Random(1), 0.8, 0.2, 0.2)

    assert graph_child.architecture == architecture
    assert architecture_child.graph == left.graph


def test_joint_evolution_is_deterministic_unique_and_budget_exact() -> None:
    first = evolutionary_joint_search(_evaluator, "joint_evolution", "joint", 20, 801, budget=20, population_size=5, elite_count=1)
    second = evolutionary_joint_search(_evaluator, "joint_evolution", "joint", 20, 801, budget=20, population_size=5, elite_count=1)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 20
    assert len({record["encoding_signature"] for record in first.evaluations}) == 20
    for current, following in zip(first.trace, first.trace[1:]):
        assert set(current["elite_signatures"]) <= set(following["population_signatures"])


def test_graph_and_architecture_controls_keep_one_component_fixed() -> None:
    graph_only = evolutionary_joint_search(_evaluator, "graph_only", "graph_only", 20, 801, budget=20, population_size=5, elite_count=1, fixed_architecture=baseline_architecture())
    full = full_graph_spec(20)
    architecture_only = evolutionary_joint_search(_evaluator, "architecture_only", "architecture_only", 20, 801, budget=20, population_size=5, elite_count=1, fixed_graph=full)

    assert {tuple(record["specification"]["architecture_encoding"]) for record in graph_only.evaluations} == {baseline_architecture().encode()}
    assert {tuple(record["specification"]["graph_mask"]) for record in architecture_only.evaluations} == {full.encoding}


def test_sequential_search_splits_budget_and_freezes_stage_one_graph() -> None:
    outcome = sequential_joint_search(_evaluator, edge_count=20, seed=801, budget=40, population_size=5, elite_count=1)

    assert len(outcome.evaluations) == 40
    assert [record["stage"] for record in outcome.evaluations].count("graph") == 20
    assert [record["stage"] for record in outcome.evaluations].count("architecture") == 20
    stage_two_graphs = {tuple(record["specification"]["graph_mask"]) for record in outcome.evaluations if record["stage"] == "architecture"}
    assert len(stage_two_graphs) == 1
    assert len({record["encoding_signature"] for record in outcome.evaluations}) == 40


def test_joint_random_is_deterministic_unique_and_budget_exact() -> None:
    first = random_joint_search(_evaluator, 20, 801, budget=20)
    second = random_joint_search(_evaluator, 20, 801, budget=20)

    assert first.to_dict() == second.to_dict()
    assert len(first.evaluations) == 20
    assert len({record["encoding_signature"] for record in first.evaluations}) == 20
