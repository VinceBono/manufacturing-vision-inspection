"""Training perturbations and label-independent camera preprocessing."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter

from inspection_data import ImageBatch

TRAINING_CAMERA = {
    "chance": 0.65,
    "exposure_gain": (0.72, 1.24),
    "axis_gradient": (-0.15, 0.15),
    "blur_sigma_px": (0.0, 0.45, 0.75),
    "additional_noise_std": (0.002, 0.012),
}

GLARE_REPLAY = {
    "gamma": (0.82, 0.94),
    "peak_glare": (0.13, 0.23),
    "corner_falloff": 0.13,
    "horizontal_spread": 0.30,
    "vertical_spread": 0.58,
}


def image_axes(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = images.shape[-2:]
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    return x, y


def remove_illumination_plane(images: np.ndarray) -> np.ndarray:
    """Remove per-image affine illumination and normalize residual RMS contrast."""
    x, y = image_axes(images)
    mean = images.mean(axis=(1, 2), keepdims=True)
    x_slope = (images * x).mean(axis=(1, 2), keepdims=True) / np.mean(x * x)
    y_slope = (images * y).mean(axis=(1, 2), keepdims=True) / np.mean(y * y)
    residual = images - mean - x_slope * x - y_slope * y
    rms = np.sqrt(np.mean(residual * residual, axis=(1, 2), keepdims=True))
    return (0.5 + 0.1 * np.clip(residual / np.maximum(rms, 0.015), -4, 4)).astype(np.float32)


def augment_camera_views(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Perturb a subset of the current training batch without changing its size."""
    settings = TRAINING_CAMERA
    indices = np.flatnonzero(rng.random(len(images)) < settings["chance"])
    if not indices.size:
        return images

    n = len(indices)
    x, y = image_axes(images)
    gain = rng.uniform(*settings["exposure_gain"], (n, 1, 1))
    slopes = rng.uniform(*settings["axis_gradient"], (n, 2, 1, 1))
    frames = (images[indices] * gain + slopes[:, 0] * x + slopes[:, 1] * y).astype(np.float32)
    blur = rng.choice(settings["blur_sigma_px"], n)
    for sigma in settings["blur_sigma_px"][1:]:
        rows = blur == sigma
        if rows.any():
            frames[rows] = gaussian_filter(frames[rows], (0, sigma, sigma))
    noise_scale = rng.uniform(*settings["additional_noise_std"], (n, 1, 1))
    noise = rng.standard_normal(frames.shape, dtype=np.float32) * noise_scale
    result = images.copy()
    result[indices] = np.clip(frames + noise, 0, 1)
    return result


def glare_replay(batch: ImageBatch, seed: int) -> ImageBatch:
    """Replay the same views with a nonplanar highlight and dark corners."""
    settings = GLARE_REPLAY
    rng = np.random.default_rng([seed, 481])
    n = len(batch.images)
    x, y = image_axes(batch.images)
    center_x = rng.uniform(0.30, 0.66, size=(n, 1, 1)).astype(np.float32)
    center_y = rng.uniform(-0.65, -0.22, size=(n, 1, 1)).astype(np.float32)
    gamma = rng.uniform(*settings["gamma"], (n, 1, 1)).astype(np.float32)
    peak = rng.uniform(*settings["peak_glare"], (n, 1, 1)).astype(np.float32)
    distance = ((x - center_x) / settings["horizontal_spread"]) ** 2 + (
        (y - center_y) / settings["vertical_spread"]
    ) ** 2
    highlight = peak * np.exp(-0.5 * distance)
    gain = 1 - settings["corner_falloff"] * (x * x + y * y)
    frames = gain * batch.images**gamma + highlight
    return replace(batch, images=np.clip(frames, 0, 1).astype(np.float32))
