"""Run the unchanged Phase 1 GCN protocol as post-confirmation CiteSeer context."""

from __future__ import annotations

import argparse

from joint_gnn_search.config import load_citeseer_baseline_config
from joint_gnn_search.data.citeseer import load_citeseer
from joint_gnn_search.experiments.cora_baseline import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/baseline/citeseer_gcn_contextual.yaml",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_citeseer_baseline_config(arguments.config)
    output = run_experiment(
        config,
        arguments.config,
        smoke=arguments.smoke,
        dataset_loader=load_citeseer,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
