import json

import numpy as np
import torch

from camera_transforms import augment_camera_views, image_axes, remove_illumination_plane
from evaluate_camera_robustness import camera_cohorts, evaluate


def test_illumination_preprocessing_removes_an_affine_exposure_change():
    frames = np.empty((2, 32, 20), dtype=np.float32)
    x, y = image_axes(frames)
    frames[:] = 0.50 + 0.06 * np.cos(12 * x) * np.cos(8 * y)
    shifted = 0.79 * frames + 0.06 + 0.09 * x - 0.04 * y
    np.testing.assert_allclose(
        remove_illumination_plane(frames), remove_illumination_plane(shifted), atol=2e-6
    )
    flat = remove_illumination_plane(np.full_like(frames, 0.4))
    np.testing.assert_allclose(flat, 0.5, atol=2e-6)


def test_augmentation_is_seeded_and_preserves_inputs_and_batch_size():
    images = np.full((20, 24, 14), fill_value=0.48, dtype=np.float32)
    original = images.copy()
    transformed = augment_camera_views(images, np.random.default_rng(42))
    replay = augment_camera_views(images, np.random.default_rng(42))
    assert transformed.shape == images.shape
    assert transformed.dtype == np.float32
    assert np.all((0 <= transformed) & (transformed <= 1))
    np.testing.assert_array_equal(images, original)
    np.testing.assert_array_equal(transformed, replay)
    changed = np.any(images != transformed, axis=(1, 2))
    assert changed.any() and not changed.all()


def test_camera_calibration_and_test_replay_use_disjoint_matched_lots():
    train, cases = camera_cohorts(seed=42, parts_per_lot=3, archive=None)
    reference_calibration, reference_test = cases["control"]
    for camera, (calibration, test) in cases.items():
        assert set(calibration.groups).isdisjoint(test.groups)
        assert set(train.groups).isdisjoint(calibration.groups)
        assert set(train.groups).isdisjoint(test.groups)
        for before, after in ((reference_calibration, calibration), (reference_test, test)):
            np.testing.assert_array_equal(before.part_ids, after.part_ids)
            np.testing.assert_array_equal(before.labels, after.labels)
            if camera != "control":
                assert not np.allclose(before.images, after.images)


def test_camera_evaluation_reconciles_paired_changes_and_fixed_cutoffs():
    torch.set_num_threads(2)
    report = evaluate((42,), epochs=1, parts_per_lot=3)
    json.dumps(report, allow_nan=False)
    for variant in report["runs"][0]["variants"].values():
        for calibration in variant["calibration"].values():
            assert calibration["false_reject_rate"] <= 0.05
    for camera, variants in report["pooled"].items():
        reference = variants["reference"]["control_cutoff"]
        for outcome in variants.values():
            fixed = outcome["control_cutoff"]
            paired = outcome["paired_against_reference_at_control_cutoff"]
            assert fixed["units"] == 18
            assert fixed["false_rejects"] - reference["false_rejects"] == (
                paired["extra_clean_flags"] - paired["fewer_clean_flags"]
            )
            assert fixed["defects_caught"] - reference["defects_caught"] == (
                paired["extra_defects_caught"] - paired["fewer_defects_caught"]
            )
            if camera == "control":
                assert fixed == outcome["matching_cutoff"]
