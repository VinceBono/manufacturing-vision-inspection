"""Measure how illumination preprocessing and training augmentation affect inspection."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from camera_robustness_plot import save_robustness
from camera_transforms import (
    GLARE_REPLAY,
    TRAINING_CAMERA,
    augment_camera_views,
    glare_replay,
    remove_illumination_plane,
)
from evaluate_inspection import cutoff_at_false_reject_budget, metrics, part_scores
from inspection_data import CALIBRATION_LOTS, ImageBatch, render_lots, synthetic_partitions
from inspection_models import cnn_scores, fit_cnn
from kolektor import REFERENCE_URL, official_partitions

VARIANTS = {
    "reference": (False, False),
    "normalize": (True, False),
    "augment": (False, True),
    "both": (True, True),
}
REFERENCE_SEEDS = (42, 7, 99)
BOOTSTRAP_DRAWS = 2000


def camera_cohorts(
    seed: int, parts_per_lot: int, archive: Path | None
) -> tuple[ImageBatch, dict[str, tuple[ImageBatch, ImageBatch]]]:
    """Reuse the same units across cameras and keep calibration separate from test."""
    if archive is None:
        splits = synthetic_partitions(seed=seed, parts_per_lot=parts_per_lot)
        test = splits["test_control"]
    else:
        splits = official_partitions(archive, seed=seed)
        test = splits["official_test"]
    calibration = splits["calibration"]
    pairs = {"control": (calibration, test)}
    if archive is None:
        shifted_calibration = render_lots(
            seed=seed, lots=CALIBRATION_LOTS, parts_per_lot=parts_per_lot, views=2, shifted=True
        )
        pairs["shift"] = (shifted_calibration, splits["test_shift"])
    pairs["glare"] = (glare_replay(calibration, seed * 2), glare_replay(test, seed * 2 + 1))
    return splits["train"], pairs


def training_transform(
    seed: int, normalize: bool, augment: bool
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    if not (normalize or augment):
        return None
    rng = np.random.default_rng([seed, 187])

    def transform(tensors: torch.Tensor) -> torch.Tensor:
        images = tensors[:, 0].numpy()
        if augment:
            images = augment_camera_views(images, rng)
        if normalize:
            images = remove_illumination_plane(images)
        return torch.from_numpy(images[:, None])

    return transform


def paired_group_counts(
    labels: np.ndarray, groups: np.ndarray, reference: np.ndarray, candidate: np.ndarray
) -> list[dict[str, int | str]]:
    counts = []
    gained = candidate & ~reference
    lost = reference & ~candidate
    for group in np.unique(groups):
        clean = (groups == group) & (labels == 0)
        defects = (groups == group) & (labels == 1)
        counts.append(
            {
                "group": str(group),
                "clean": int(clean.sum()),
                "defects": int(defects.sum()),
                "fewer_clean_flags": int((clean & lost).sum()),
                "extra_clean_flags": int((clean & gained).sum()),
                "extra_defects_caught": int((defects & gained).sum()),
                "fewer_defects_caught": int((defects & lost).sum()),
            }
        )
    return counts


def fit_and_evaluate(
    *,
    seed: int,
    epochs: int,
    parts_per_lot: int,
    budget: float,
    archive: Path | None,
) -> dict:
    train, cohorts = camera_cohorts(seed, parts_per_lot, archive)
    transformed_cohorts = {
        name: tuple(
            replace(batch, images=remove_illumination_plane(batch.images)) for batch in pair
        )
        for name, pair in cohorts.items()
    }
    results = {}
    reference_flags = {}
    for name, (normalize, augment) in VARIANTS.items():
        model = fit_cnn(
            train, seed=seed, epochs=epochs, transform=training_transform(seed, normalize, augment)
        )
        inputs = transformed_cohorts if normalize else cohorts
        calibration = {}
        for camera, (batch, _) in inputs.items():
            scored = part_scores(batch, cnn_scores(model, batch))
            cutoff = cutoff_at_false_reject_budget(scored[0], scored[1], budget)
            calibration[camera] = {"strict_cutoff": cutoff, **metrics(*scored, cutoff)}

        test = {}
        control_cutoff = calibration["control"]["strict_cutoff"]
        for camera, (_, batch) in inputs.items():
            scored = part_scores(batch, cnn_scores(model, batch))
            flagged = scored[1] > control_cutoff
            if name == "reference":
                reference_flags[camera] = flagged
            _, part_indices = np.unique(batch.part_ids, return_index=True)
            test[camera] = {
                "control_cutoff": metrics(*scored, control_cutoff),
                "matching_cutoff": metrics(*scored, calibration[camera]["strict_cutoff"]),
                "paired_by_group": paired_group_counts(
                    scored[0], batch.groups[part_indices], reference_flags[camera], flagged
                ),
            }
        results[name] = {"calibration": calibration, "test": test}
    return {"seed": seed, "training_images": len(train.images), "variants": results}


def pooled_outcomes(outcomes: list[dict]) -> dict:
    keys = ("units", "defective_units", "false_rejects", "missed_defects")
    totals = {key: sum(outcome[key] for outcome in outcomes) for key in keys}
    clean = totals["units"] - totals["defective_units"]
    defects = totals["defective_units"]
    caught = defects - totals["missed_defects"]
    return {
        **totals,
        "clean_units": clean,
        "defects_caught": caught,
        "false_reject_rate": totals["false_rejects"] / clean if clean else None,
        "defect_recall": caught / defects if defects else None,
    }


def paired_summary(grouped_runs: list[list[dict]], bootstrap_lots: bool) -> dict:
    """Resample matched lot differences within each seed, keeping fitted models fixed."""
    columns = (
        "clean",
        "defects",
        "fewer_clean_flags",
        "extra_clean_flags",
        "extra_defects_caught",
        "fewer_defects_caught",
    )
    tables = [np.array([[row[key] for key in columns] for row in rows]) for rows in grouped_runs]
    counts = np.concatenate(tables).sum(axis=0).tolist()
    result = dict(zip(columns, counts, strict=True))
    if bootstrap_lots:
        rng = np.random.default_rng(640)
        replicated = np.zeros((BOOTSTRAP_DRAWS, len(columns)))
        for table in tables:
            sampled = rng.integers(len(table), size=(BOOTSTRAP_DRAWS, len(table)))
            replicated += table[sampled].sum(axis=1)
        intervals = {}
        for name, added, removed, total in (
            ("false_reject_rate_delta", 3, 2, 0),
            ("defect_recall_delta", 4, 5, 1),
        ):
            valid = replicated[replicated[:, total] > 0]
            delta = (valid[:, added] - valid[:, removed]) / valid[:, total]
            intervals[name] = np.quantile(delta, [0.025, 0.975]).tolist() if len(delta) else None
        result["paired_lot_percentile95"] = intervals
    return result


def evaluate(
    seeds: tuple[int, ...] = REFERENCE_SEEDS,
    *,
    epochs: int = 8,
    parts_per_lot: int = 20,
    budget: float = 0.05,
    archive: Path | None = None,
) -> dict:
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or min(seeds) < 0
        or epochs < 1
        or parts_per_lot < 1
        or not 0 <= budget < 1
    ):
        raise ValueError("Use unique nonnegative seeds, positive sizes, and a budget in [0, 1).")
    if archive is not None and len(seeds) != 1:
        raise ValueError("Use one training seed when evaluating the official test split.")
    runs = [
        fit_and_evaluate(
            seed=seed, epochs=epochs, parts_per_lot=parts_per_lot, budget=budget, archive=archive
        )
        for seed in seeds
    ]
    pooled = {}
    for camera in runs[0]["variants"]["reference"]["test"]:
        pooled[camera] = {}
        for name in VARIANTS:
            per_run = [run["variants"][name]["test"][camera] for run in runs]
            pooled[camera][name] = {
                "control_cutoff": pooled_outcomes([r["control_cutoff"] for r in per_run]),
                "matching_cutoff": pooled_outcomes([r["matching_cutoff"] for r in per_run]),
                "paired_against_reference_at_control_cutoff": paired_summary(
                    [r["paired_by_group"] for r in per_run], archive is None
                ),
            }
    if archive is None:
        provenance = {"source": "synthetic", "unit": "part", "parts_per_lot": parts_per_lot}
    else:
        with archive.open("rb") as source:
            sha = hashlib.file_digest(source, "sha256").hexdigest()
        provenance = {
            "source": "KolektorSDD2",
            "unit": "image",
            "source_url": REFERENCE_URL,
            "archive_sha256": sha,
            "license": "CC BY-NC-SA 4.0",
        }
    return {
        **provenance,
        "epochs": epochs,
        "calibration_false_reject_budget": budget,
        "camera_augmentation": TRAINING_CAMERA,
        "glare_replay": GLARE_REPLAY,
        "versions": {
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit-learn": version("scikit-learn"),
            "torch": torch.__version__,
        },
        "runs": runs,
        "pooled": pooled,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--parts-per-lot", type=int, default=20)
    parser.add_argument("--false-reject-budget", type=float, default=0.05)
    parser.add_argument("--kolektor-archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/camera-robustness"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    seeds = tuple(args.seeds or ((42,) if args.kolektor_archive else REFERENCE_SEEDS))
    report = evaluate(
        seeds,
        epochs=args.epochs,
        parts_per_lot=args.parts_per_lot,
        budget=args.false_reject_budget,
        archive=args.kolektor_archive,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_robustness(report, args.output / "camera-robustness.png")
    print(destination)


if __name__ == "__main__":
    main()
