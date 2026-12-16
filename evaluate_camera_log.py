"""Evaluate recorded camera scores with lot separation and calibration-only cutoffs."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_inspection import cutoff_at_false_reject_budget, metrics

FIELDS = {"split", "camera_id", "lot_id", "part_id", "view_id", "label", "score"}
Unit = tuple[str, str]
PartScores = dict[Unit, tuple[int, float]]


def load_scores(path: Path) -> dict[str, dict[str, PartScores]]:
    batches: dict[str, dict[str, PartScores]] = defaultdict(lambda: defaultdict(dict))
    lot_splits: dict[str, str] = {}
    labels: dict[Unit, int] = {}
    views = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or []) != len(FIELDS) or set(reader.fieldnames or []) != FIELDS:
            raise ValueError("Use the documented camera score CSV columns.")
        for line in reader:
            try:
                if None in line or any(value is None for value in line.values()):
                    raise ValueError("Column count differs from the header.")
                row = {key: value.strip() for key, value in line.items()}
                split, camera, lot, part, view = (
                    row["split"],
                    row["camera_id"],
                    row["lot_id"],
                    row["part_id"],
                    row["view_id"],
                )
                score = float(row["score"])
                if (
                    split not in ("calibration", "test")
                    or not all((camera, lot, part, view))
                    or row["label"] not in ("0", "1")
                    or not math.isfinite(score)
                ):
                    raise ValueError("Invalid split, identifier, label, or score.")
                label = int(row["label"])
                part_key, view_key = (lot, part), (camera, lot, part, view)
                if lot_splits.setdefault(lot, split) != split:
                    raise ValueError(
                        "Calibration and test must use disjoint lots across all cameras."
                    )
                if labels.setdefault(part_key, label) != label:
                    raise ValueError(
                        "Different views of one physical part must share the same label."
                    )
                if view_key in views:
                    raise ValueError("Duplicate camera view.")
                views.add(view_key)
                parts = batches[camera][split]
                parts[part_key] = (label, max(score, parts.get(part_key, (label, -math.inf))[1]))
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num}. {error}") from error
    if not batches:
        raise ValueError("The camera score file has no rows.")
    return batches


def arrays(parts: PartScores, keys: list[Unit]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.array([parts[key][0] for key in keys], dtype=np.int64)
    scores = np.array([parts[key][1] for key in keys], dtype=float)
    return labels, scores, np.where(labels == 1, "defect", "clean")


def evaluate(path: Path, reference: str, budget: float = 0.05) -> dict:
    batches = load_scores(path)
    if reference not in batches:
        raise ValueError("The requested reference camera is absent.")
    if not 0 <= budget < 1 or any(not batch.get("test") for batch in batches.values()):
        raise ValueError("Use a budget in [0, 1) and provide test parts for each camera.")
    cal = {}
    for camera, cohort in batches.items():
        if calibration := cohort.get("calibration"):
            labels, scores, types = arrays(calibration, sorted(calibration))
            if np.any(labels == 0):
                threshold = cutoff_at_false_reject_budget(labels, scores, budget)
                cal[camera] = {
                    "cutoff": threshold,
                    "calibration": metrics(labels, scores, types, threshold),
                }
    if reference not in cal:
        raise ValueError("The reference camera requires at least one clean calibration part.")

    reference_cutoff = cal[reference]["cutoff"]
    reference_test = batches[reference]["test"]
    result = {}
    for camera, cohort in sorted(batches.items()):
        test = cohort["test"]
        local = cal.get(camera)
        full = arrays(test, sorted(test))
        overlap = sorted(reference_test.keys() & test.keys())
        paired = None
        if overlap and camera != reference:
            paired = {
                "parts": len(overlap),
                "reference": metrics(*arrays(reference_test, overlap), reference_cutoff),
                "camera": metrics(*arrays(test, overlap), reference_cutoff),
            }
        result[camera] = {
            "calibration": local,
            "test_at_reference_cutoff": metrics(*full, reference_cutoff),
            "test_at_local_cutoff": metrics(*full, local["cutoff"]) if local else None,
            "matched_test_at_reference_cutoff": paired,
        }
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "source": "input_scores_and_labels",
        "csv_sha256": digest,
        "reference_camera": reference,
        "calibration_false_reject_budget": budget,
        "reference_cutoff": reference_cutoff,
        "camera_results": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_csv", type=Path)
    parser.add_argument("--reference-camera", required=True)
    parser.add_argument("--false-reject-budget", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("artifacts/camera-log.json"))
    args = parser.parse_args()
    if args.output.resolve() == args.score_csv.resolve():
        parser.error("The output path must differ from the score log.")
    report = evaluate(args.score_csv, args.reference_camera, args.false_reject_budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
