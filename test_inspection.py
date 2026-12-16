from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

import kolektor
from evaluate_inspection import cutoff_at_false_reject_budget, evaluate, metrics, part_scores
from inspection_data import ImageBatch, synthetic_partitions


def test_holdouts_use_distinct_lots_and_matched_changed_views():
    folds = synthetic_partitions(parts_per_lot=4)
    train, cal, control, shifted = folds.values()
    assert set(train.groups).isdisjoint(cal.groups)
    assert set(train.groups).isdisjoint(control.groups)
    assert set(cal.groups).isdisjoint(control.groups)
    np.testing.assert_array_equal(control.labels, shifted.labels)
    np.testing.assert_array_equal(control.part_ids, shifted.part_ids)
    assert not np.array_equal(control.images, shifted.images)


def test_part_decision_pools_views_and_enforces_label_consistency():
    views = ImageBatch(
        np.zeros((3, 16, 16)),
        np.array([0, 1, 0]),
        np.array(["p", "q", "p"]),
        np.array(["a", "a", "a"]),
        np.array(["clean", "pit", "clean"]),
    )
    labels, scores, types = part_scores(views, np.array([0.2, 0.7, 0.9]))
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_allclose(scores, [0.9, 0.7])
    np.testing.assert_array_equal(types, ["clean", "pit"])
    types_test = metrics(labels, scores, types, 0.6)
    assert types_test["defect_recall_by_type"] == {"pit": {"units": 1, "recall": 1.0}}
    views.labels[2] = 1
    with pytest.raises(ValueError, match="same label"):
        part_scores(views, np.array([0.2, 0.7, 0.9]))


def test_validation_cutoff_keeps_tied_clean_parts_within_budget():
    labels = np.array([0, 0, 0, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.8, 0.9])
    cutoff = cutoff_at_false_reject_budget(labels, scores, 0.25)
    assert cutoff == 0.8
    assert ((scores > cutoff) & (labels == 0)).sum() == 0


def test_loader_ignores_an_unnumbered_copy_and_uses_the_mask_as_a_label(tmp_path, monkeypatch):
    def png(gray: int) -> bytes:
        buffer = BytesIO()
        Image.new("L", (8, 8), gray).save(buffer, "PNG")
        return buffer.getvalue()

    path = tmp_path / "data.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("test/12345.png", png(64))
        archive.writestr("test/12345_GT.png", png(255))
        archive.writestr("test/12345 (copy).png", png(64))
        archive.writestr("split_weakly_0.pyb", b"unused")
    monkeypatch.setitem(kolektor.EXPECTED_COUNTS, "test", (1, 1))
    with ZipFile(path) as archive:
        batch, _ = kolektor._read_split(archive, "test")
    assert batch.images.shape == (1, 224, 80)
    assert batch.labels.tolist() == [1]
    np.testing.assert_allclose(batch.images.mean(), 64 / 255)


def test_cpu_benchmark_reuses_exactly_the_same_test_population():
    torch.set_num_threads(2)
    report = evaluate(epochs=1, parts_per_lot=5)
    for model in report["models"].values():
        control, shift = model["test"].values()
        assert control["units"] == shift["units"] == 30
        assert control["defective_units"] == shift["defective_units"]
        assert model["calibration"]["false_reject_rate"] <= 0.05
