"""Compare surface-defect inspection models with a calibration-only decision cutoff."""

import argparse
import hashlib
import json
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from inspection_data import ImageBatch, synthetic_partitions
from inspection_models import cnn_scores, fit_cnn, fit_texture, texture_features
from inspection_plot import save_comparison
from kolektor import REFERENCE_URL, official_partitions


def part_scores(
    batch: ImageBatch, image_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject a physical part when any of its available views crosses the cutoff."""
    _, part_indices, inverse = np.unique(batch.part_ids, return_index=True, return_inverse=True)
    labels = batch.labels[part_indices]
    if (batch.labels != labels[inverse]).any():
        raise ValueError("Different views of one part must share the same label.")
    scores = np.full(len(labels), -np.inf)
    np.maximum.at(scores, inverse, image_scores)
    return labels, scores, batch.defect_types[part_indices]


def cutoff_at_false_reject_budget(
    calibration_labels: np.ndarray, scores: np.ndarray, budget: float
) -> float:
    """Choose the lowest strict cutoff satisfying the observed clean-part reject budget."""
    if not 0 <= budget < 1:
        raise ValueError("False reject budget must be in [0, 1).")
    clean = np.sort(scores[calibration_labels == 0])
    if not len(clean):
        raise ValueError("A false-reject cutoff requires clean calibration parts.")
    allowed = int(Decimal(str(budget)) * len(clean))
    # Strict comparison keeps tied clean-part scores from exceeding the budget.
    return float(clean[len(clean) - allowed - 1])


def metrics(
    labels: np.ndarray, scores: np.ndarray, defect_types: np.ndarray, cutoff: float
) -> dict[str, Any]:
    flagged = scores > cutoff
    good, defective = labels == 0, labels == 1
    both_classes = bool(good.any() and defective.any())
    return {
        "units": len(labels),
        "defective_units": int(defective.sum()),
        "flagged_units": int(flagged.sum()),
        "false_rejects": int((flagged & good).sum()),
        "missed_defects": int((~flagged & defective).sum()),
        "false_reject_rate": float(flagged[good].mean()) if good.any() else None,
        "defect_recall": float(flagged[defective].mean()) if defective.any() else None,
        "average_precision": float(average_precision_score(labels, scores))
        if both_classes
        else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "defect_recall_by_type": {
            kind: {
                "units": int((defect_types == kind).sum()),
                "recall": float(flagged[defect_types == kind].mean()),
            }
            for kind in np.unique(defect_types[defective])
        },
    }


def evaluate(
    *,
    seed: int = 42,
    epochs: int = 8,
    false_reject_budget: float = 0.05,
    archive: Path | None = None,
    parts_per_lot: int = 20,
    views: int = 2,
) -> dict[str, Any]:
    if not 0 <= false_reject_budget < 1:
        raise ValueError("False reject budget must be in [0, 1).")
    if archive is None:
        splits = synthetic_partitions(seed=seed, parts_per_lot=parts_per_lot, views=views)
        provenance = {
            "source": "synthetic",
            "decision_unit": "physical part",
            "parts_per_lot": parts_per_lot,
            "views_per_part": views,
        }
    else:
        splits = official_partitions(archive, seed=seed)
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        provenance = {
            "source": "KolektorSDD2",
            "license": "CC BY-NC-SA 4.0",
            "archive_sha256": digest,
            "source_url": REFERENCE_URL,
            "decision_unit": "image",
        }

    train = splits["train"]
    baseline = fit_texture(train, seed)
    cnn = fit_cnn(train, seed=seed, epochs=epochs)
    models = {
        "texture_logistic": lambda batch: baseline.predict_proba(texture_features(batch.images))[
            :, 1
        ],
        "surface_cnn": lambda batch: cnn_scores(cnn, batch),
    }
    results = {}
    for name, score_batch in models.items():
        calibration = splits["calibration"]
        labels, scores, types = part_scores(calibration, score_batch(calibration))
        cutoff = cutoff_at_false_reject_budget(labels, scores, false_reject_budget)
        results[name] = {
            "strict_cutoff": cutoff,
            "calibration": metrics(labels, scores, types, cutoff),
            "test": {
                split: metrics(*part_scores(batch, score_batch(batch)), cutoff)
                for split, batch in splits.items()
                if split == "official_test" or split.startswith("test_")
            },
        }
    return {
        **provenance,
        "seed": seed,
        "cnn_epochs": epochs,
        "validation_false_reject_budget": false_reject_budget,
        "versions": {
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
            "torch": torch.__version__,
        },
        "splits": {
            name: {
                "images": len(batch.images),
                "units": len(np.unique(batch.part_ids)),
                "groups": len(np.unique(batch.groups)) if archive is None else None,
            }
            for name, batch in splits.items()
        },
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolektor-archive", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--false-reject-budget", type=float, default=0.05)
    parser.add_argument("--parts-per-lot", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("artifacts/inspection"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    report = evaluate(
        seed=args.seed,
        epochs=args.epochs,
        false_reject_budget=args.false_reject_budget,
        archive=args.kolektor_archive,
        parts_per_lot=args.parts_per_lot,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_comparison(report, args.output / "comparison.png")
    print(destination)


if __name__ == "__main__":
    main()
