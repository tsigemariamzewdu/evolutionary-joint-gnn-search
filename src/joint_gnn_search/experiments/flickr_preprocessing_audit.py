"""Validation-only audit of Flickr feature preprocessing.

Test labels are overwritten before any model is built, so this module cannot
produce or select on a test metric.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures

from joint_gnn_search.data.flickr import FLICKR_DATASET_CONFIG, load_flickr
from joint_gnn_search.experiments.reporting import (
    collect_environment,
    write_json_atomic,
)
from joint_gnn_search.experiments.resubmission_baselines import (
    ConfigurableGNN,
    _architecture,
    _sha256,
    load_resubmission_baseline_config,
)
from joint_gnn_search.models.ugs import UGSTwoLayerGCN
from joint_gnn_search.sparsification.edges import unique_undirected_edges
from joint_gnn_search.training.reproducibility import configure_reproducibility
from joint_gnn_search.training.trainer import fit_with_validation
from joint_gnn_search.training.ugs import UGSMaskTrainingConfig, discover_ugs_masks


DEVELOPMENT_SEEDS = (11, 22, 33)
METHODS = ("full_gcn", "ugs")
PREPROCESSING = ("raw", "row_normalized")
UGS_RETENTION = 0.7


def hide_test_split(data: Data) -> Data:
    """Overwrite test labels and drop the test mask."""

    data.y = data.y.clone()
    data.y[data.test_mask] = -1
    del data.test_mask
    return data


def feature_statistics(x: Tensor) -> dict[str, float]:
    values = x.double()
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "standard_deviation": float(values.std()),
        "mean_row_l1_norm": float(values.abs().sum(dim=1).mean()),
        "mean_row_l2_norm": float(values.norm(dim=1).mean()),
    }


def prediction_report(
    predictions: Tensor, targets: Tensor, num_classes: int, majority_class: int
) -> dict[str, Any]:
    """Describe predictions in enough detail to detect class collapse."""

    predicted = torch.bincount(predictions, minlength=num_classes)
    actual = torch.bincount(targets, minlength=num_classes)
    correct = torch.bincount(targets[predictions == targets], minlength=num_classes)
    f1 = 2.0 * correct / (predicted + actual).clamp(min=1)
    accuracy = float((predictions == targets).double().mean())
    majority_accuracy = float((targets == majority_class).double().mean())
    return {
        "accuracy": accuracy,
        "macro_f1": float(f1.mean()),
        "per_class_f1": f1.tolist(),
        "per_class_recall": (correct / actual.clamp(min=1)).tolist(),
        "predicted_class_histogram": predicted.tolist(),
        "actual_class_histogram": actual.tolist(),
        "distinct_predicted_classes": int((predicted > 0).sum()),
        "majority_prediction_rate": float(predicted.max() / predicted.sum()),
        "training_majority_class": majority_class,
        "majority_class_baseline_accuracy": majority_accuracy,
        "beats_majority_class_baseline": accuracy > majority_accuracy,
    }


def run_audit(
    config_path: str | Path,
    method: str,
    preprocessing: str,
    seed: int,
    output_root: str | Path,
) -> Path:
    """Train one development run and record validation evidence only."""

    if method not in METHODS or preprocessing not in PREPROCESSING:
        raise ValueError("Unsupported audit method or preprocessing.")
    if seed not in DEVELOPMENT_SEEDS:
        raise ValueError(f"Audit seeds are fixed to {DEVELOPMENT_SEEDS}.")
    output_path = Path(output_root) / f"{method}_{preprocessing}_seed{seed}.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}.")

    config = load_resubmission_baseline_config(config_path)
    data, statistics = load_flickr(FLICKR_DATASET_CONFIG)
    if preprocessing == "row_normalized":
        data = NormalizeFeatures()(data)
    data = hide_test_split(data)
    num_classes = statistics["num_classes"]
    train_indices = data.train_mask.nonzero().flatten()
    validation_indices = data.val_mask.nonzero().flatten()
    train_targets = data.y[train_indices]
    validation_targets = data.y[validation_indices]

    configure_reproducibility(seed, config.deterministic, config.num_threads)
    edge_index = data.edge_index
    discovery = None
    mask_config = None
    if method == "ugs":
        model: torch.nn.Module = UGSTwoLayerGCN(
            data.num_features,
            config.protocol.hidden_channels,
            num_classes,
            unique_undirected_edges(edge_index),
            data.num_nodes,
            config.protocol.dropout,
        )
        mask_config = UGSMaskTrainingConfig(
            learning_rate=config.training.learning_rate,
            mask_learning_rate=config.ugs.mask_learning_rate,
            weight_decay=config.training.weight_decay,
            max_epochs=config.ugs.mask_epochs,
            patience=config.ugs.mask_patience,
            edge_l1=config.ugs.large_graph_edge_l1,
            weight_l1=config.ugs.large_graph_weight_l1,
            per_round_edge_prune_fraction=config.ugs.per_round_edge_prune_fraction,
            per_round_weight_prune_fraction=config.ugs.per_round_weight_prune_fraction,
        )
        discovery = discover_ugs_masks(
            model,
            data.x,
            train_indices,
            train_targets,
            validation_indices,
            validation_targets,
            UGS_RETENTION,
            mask_config,
        ).to_dict()
        edge_index = model.sparse_edge_index()
    else:
        architecture = _architecture(
            method, config.protocol.hidden_channels, config.protocol.dropout
        )
        model = ConfigurableGNN(data.num_features, num_classes, architecture)

    fit = fit_with_validation(
        model,
        data.x,
        edge_index,
        train_indices,
        train_targets,
        validation_indices,
        validation_targets,
        num_classes,
        config.training,
    )
    model.eval()
    with torch.no_grad():
        predictions = model(data.x, edge_index)[validation_indices].argmax(dim=1)
    majority_class = int(torch.bincount(train_targets, minlength=num_classes).argmax())
    write_json_atomic(
        output_path,
        {
            "audit": "flickr_preprocessing_validation_only",
            "method": method,
            "implementation": "repository" if method == "full_gcn" else "custom_ugs_not_official",
            "preprocessing": preprocessing,
            "seed": seed,
            "retention_ratio": UGS_RETENTION if method == "ugs" else None,
            "test_metric_evaluations": 0,
            "test_labels_hidden": True,
            "source_config": str(config_path),
            "source_config_sha256": _sha256(config_path),
            "training_config": asdict(config.training),
            "ugs_mask_config": asdict(mask_config) if mask_config else None,
            "dataset": statistics,
            "model_input_statistics": feature_statistics(data.x),
            "validation": prediction_report(
                predictions, validation_targets, num_classes, majority_class
            ),
            "fit": fit.to_dict(),
            "ugs_discovery": discovery,
            "environment": collect_environment(),
        },
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation/baselines.yaml")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--preprocessing", choices=PREPROCESSING, required=True)
    parser.add_argument("--seed", type=int, choices=DEVELOPMENT_SEEDS, required=True)
    parser.add_argument(
        "--output-root", default="results/journal_revision/flickr_preprocessing_audit"
    )
    args = parser.parse_args()
    path = run_audit(
        args.config, args.method, args.preprocessing, args.seed, args.output_root
    )
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()
