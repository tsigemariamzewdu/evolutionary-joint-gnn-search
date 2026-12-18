from joint_gnn_search.experiments.phase2_revision_grid import revision_tasks


SEEDS = list(range(3101, 3116))


def test_revision_grid_has_frozen_task_counts() -> None:
    cora = revision_tasks("Cora", "all", SEEDS)
    flickr = revision_tasks("Flickr", "all", SEEDS)

    assert len(cora) == 75
    assert len(flickr) == 105
    assert sum(
        len(revision_tasks(dataset, "all", SEEDS))
        for dataset in ("Cora", "CiteSeer", "PubMed", "Flickr")
    ) == 330


def test_hybrid_grid_is_flickr_only_and_paired() -> None:
    assert revision_tasks("Cora", "hybrid", SEEDS) == []
    tasks = revision_tasks("Flickr", "hybrid", SEEDS)

    assert len(tasks) == 30
    assert {task.guidance for task in tasks} == {"ga", "aco"}
    assert {task.retention_ratio for task in tasks} == {0.2}
    assert {task.seed for task in tasks} == set(SEEDS)
