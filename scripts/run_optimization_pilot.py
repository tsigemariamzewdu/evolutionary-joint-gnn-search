"""Execute frozen phases of the validation-only Cora optimization pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from joint_gnn_search.experiments.optimization_fit import CONFIG, OUTPUT, Pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "frontier", "replay", "latency", "retention", "distillation",
                                         "combined", "combined-ce", "matched-search", "report", "archive", "all"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--primary-only", action="store_true", help="With all, leave optional 85/95% searches for resume")
    args = parser.parse_args()
    pilot = Pilot(args.output, yaml.safe_load(args.config.read_text()), args.device)
    if args.phase == "freeze":
        print(f"Frozen protocol: {pilot.identity}", flush=True)
    elif args.phase in {"frontier", "replay"}:
        getattr(pilot, args.phase)()
        print(f"Completed {args.phase}", flush=True)
    elif args.phase == "archive":
        from joint_gnn_search.experiments.optimization_report import package

        package(pilot.root)
    else:
        from joint_gnn_search.experiments.optimization_stages import execute

        execute(pilot, args.phase, args.primary_only)


if __name__ == "__main__":
    main()
