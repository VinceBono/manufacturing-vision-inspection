"""Grouped synthetic surface images for a reproducible inspection experiment."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift

SIZE = 64
Y, X = np.mgrid[-1 : 1 : complex(0, SIZE), -1 : 1 : complex(0, SIZE)].astype(np.float32)
CALIBRATION_LOTS = range(12, 17)


@dataclass(frozen=True)
class ImageBatch:
    images: np.ndarray
    labels: np.ndarray
    part_ids: np.ndarray
    groups: np.ndarray
    defect_types: np.ndarray


def _material(rng: np.random.Generator, angle: float, roughness: float) -> np.ndarray:
    direction = X * np.cos(angle) + Y * np.sin(angle)
    texture = gaussian_filter(rng.normal(0, roughness, (SIZE, SIZE)), 1.0)
    grooves = 0.027 * np.sin(direction * rng.uniform(58, 82) + rng.uniform(0, 6.28))
    rim = 0.12 * np.maximum(np.abs(X) - 0.76, 0) / 0.24
    return 0.53 + texture + grooves - rim + rng.uniform(-0.06, 0.06)


def _defect(rng: np.random.Generator, kind: str) -> np.ndarray:
    cx, cy, angle = rng.uniform(-0.65, 0.65, 3)
    if kind == "scratch":
        horizontal = (X - cx) * np.cos(angle) + (Y - cy) * np.sin(angle)
        vertical = -(X - cx) * np.sin(angle) + (Y - cy) * np.cos(angle)
        distance = np.hypot(np.maximum(np.abs(horizontal) - rng.uniform(0.10, 0.36), 0), vertical)
        return -rng.uniform(0.15, 0.34) * np.exp(-0.5 * (distance / 0.016) ** 2)
    if kind == "pit":
        radius = np.hypot(X - cx, Y - cy)
        return -rng.uniform(0.14, 0.31) * np.exp(-0.5 * (radius / rng.uniform(0.03, 0.07)) ** 2)
    if kind == "nick":
        edge = rng.choice([-0.80, 0.80])
        radius = np.hypot(X - edge, 0.72 * (Y - cy))
        return -rng.uniform(0.18, 0.38) * np.exp(-0.5 * (radius / 0.044) ** 2)
    return np.zeros_like(X)


def _photograph(surface: np.ndarray, rng: np.random.Generator, shifted: bool) -> np.ndarray:
    displacement = rng.uniform(-1.3, 1.3, size=2)
    photo = shift(surface, displacement, mode="reflect", order=1)
    # Lighting, blur and noise depend on the camera, independently of the defect label.
    gradient = rng.uniform(-0.06, 0.06) + (0.16 if shifted else 0.0)
    exposure = rng.uniform(0.93, 1.07) * (0.84 if shifted else 1.0)
    blur = rng.uniform(0.28, 0.55) + (0.52 if shifted else 0.0)
    noise = rng.normal(0, 0.016 if shifted else 0.010, surface.shape)
    return np.clip(gaussian_filter(exposure * photo + gradient * X, blur) + noise, 0, 1)


def render_lots(
    *, seed: int, lots: range, parts_per_lot: int, views: int, shifted: bool = False
) -> ImageBatch:
    """Render the same parts under different cameras without changing their labels."""
    if seed < 0 or not lots or parts_per_lot < 1 or views < 1:
        raise ValueError("Require a nonnegative seed, nonempty lots, parts and views.")
    images, labels, part_ids, groups, types = [], [], [], [], []
    for lot in lots:
        lot_rng = np.random.default_rng([seed, lot, 0])
        angle, roughness = lot_rng.uniform(-0.6, 0.6), lot_rng.uniform(0.07, 0.19)
        for part in range(parts_per_lot):
            part_rng = np.random.default_rng([seed, lot, part, 1])
            base = _material(part_rng, angle, roughness)
            kind = part_rng.choice(["clean", "scratch", "pit", "nick"], p=[0.72, 0.12, 0.09, 0.07])
            surface = base + _defect(np.random.default_rng([seed, lot, part, 2]), kind)
            for view in range(views):
                camera = np.random.default_rng([seed, lot, part, view, 3])
                images.append(_photograph(surface, camera, shifted))
                labels.append(kind != "clean")
                part_ids.append(f"lot{lot:02d}-part{part:04d}")
                groups.append(f"lot{lot:02d}")
                types.append(kind)
    return ImageBatch(
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(part_ids),
        np.asarray(groups),
        np.asarray(types),
    )


def synthetic_partitions(
    *, seed: int = 42, parts_per_lot: int = 20, views: int = 2
) -> dict[str, ImageBatch]:
    """Separate production lots and replay the held-out lots with a shifted camera."""

    def render(lots: range, shifted: bool = False) -> ImageBatch:
        return render_lots(
            seed=seed, lots=lots, parts_per_lot=parts_per_lot, views=views, shifted=shifted
        )

    return {
        "train": render(range(12)),
        "calibration": render(CALIBRATION_LOTS),
        "test_control": render(range(17, 23)),
        "test_shift": render(range(17, 23), shifted=True),
    }
