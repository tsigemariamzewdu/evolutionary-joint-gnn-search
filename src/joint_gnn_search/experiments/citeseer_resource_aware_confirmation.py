"""Run the frozen Phase 7 method unchanged on untouched CiteSeer."""

from __future__ import annotations

import argparse

from joint_gnn_search.config import load_citeseer_confirmation_config
from joint_gnn_search.data.citeseer import load_citeseer
from joint_gnn_search.experiments.cora_resource_aware_search import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/search/citeseer_resource_aware_confirmation.yaml",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_citeseer_confirmation_config(arguments.config)
    output = run_experiment(
        config,
        arguments.config,
        smoke=arguments.smoke,
        resume_directory=arguments.resume,
        dataset_loader=load_citeseer,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
