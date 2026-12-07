"""Run deadline-scoped PubMed baseline and frozen-method feasibility protocols."""

from __future__ import annotations

import argparse

from joint_gnn_search.config import (
    load_pubmed_baseline_config,
    load_pubmed_feasibility_config,
)
from joint_gnn_search.data.pubmed import load_pubmed
from joint_gnn_search.experiments import cora_baseline as frozen_baseline
from joint_gnn_search.experiments import cora_resource_aware_search as frozen_phase7


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "search"))
    parser.add_argument("--config")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.mode == "baseline":
        if arguments.resume:
            raise ValueError("The baseline runner does not support --resume.")
        config_path = arguments.config or "configs/baseline/pubmed_gcn_contextual.yaml"
        config = load_pubmed_baseline_config(config_path)
        original_loader = frozen_baseline.load_cora
        frozen_baseline.load_cora = load_pubmed
        try:
            output = frozen_baseline.run_experiment(config, config_path, smoke=arguments.smoke)
        finally:
            frozen_baseline.load_cora = original_loader
    else:
        config_path = arguments.config or "configs/search/pubmed_resource_aware_feasibility.yaml"
        config = load_pubmed_feasibility_config(config_path)
        original_loader = frozen_phase7.load_cora
        frozen_phase7.load_cora = load_pubmed
        try:
            output = frozen_phase7.run_experiment(
                config,
                config_path,
                smoke=arguments.smoke,
                resume_directory=arguments.resume,
            )
        finally:
            frozen_phase7.load_cora = original_loader
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
