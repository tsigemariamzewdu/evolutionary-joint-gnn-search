"""Run the frozen Phase 7 method unchanged on untouched CiteSeer."""

from __future__ import annotations

import argparse

from joint_gnn_search.config import load_citeseer_confirmation_config
from joint_gnn_search.data.citeseer import load_citeseer
from joint_gnn_search.experiments import cora_resource_aware_search as frozen_phase7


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
    original_loader = frozen_phase7.load_cora
    frozen_phase7.load_cora = load_citeseer
    try:
        output = frozen_phase7.run_experiment(
            config,
            arguments.config,
            smoke=arguments.smoke,
            resume_directory=arguments.resume,
        )
    finally:
        frozen_phase7.load_cora = original_loader
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
