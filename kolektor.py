"""Read labeled images from the official KolektorSDD2 ZIP without extracting it."""

import hashlib
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from inspection_data import ImageBatch

REFERENCE_URL = "https://www2.vicos.si/resources/kolektorsdd2/"
REFERENCE_SIZE = (80, 224)  # PIL expects width, height.
EXPECTED_COUNTS = {"train": (2331, 246), "test": (1004, 110)}


def _png(archive: ZipFile, name: str) -> Image.Image:
    if archive.getinfo(name).file_size > 5 * 1024 * 1024:
        raise ValueError(f"Unexpectedly large PNG entry: {name}")
    with Image.open(BytesIO(archive.read(name))) as image:
        if image.format != "PNG" or image.width * image.height > 4_000_000:
            raise ValueError(f"Unsupported image encoding or dimensions: {name}")
        return image.convert("L")


def _read_split(archive: ZipFile, split: str) -> tuple[ImageBatch, set[str]]:
    numbered_image = re.compile(rf"{split}/[0-9]{{5}}\.png")
    names = sorted(name for name in archive.namelist() if numbered_image.fullmatch(name))
    photos, labels, part_ids, fingerprints = [], [], [], set()
    for name in names:
        mask_name = name[:-4] + "_GT.png"
        try:
            image, mask = _png(archive, name), _png(archive, mask_name)
        except KeyError as error:
            raise ValueError(f"Missing PNG entry for numbered sample {name}.") from error
        if image.size != mask.size:
            raise ValueError(f"Image and annotation sizes differ: {name}")
        fingerprints.add(hashlib.sha256(image.tobytes()).hexdigest())
        # The mask defines an image-level label. It never becomes a model input.
        labels.append(mask.getbbox() is not None)
        photos.append(
            np.asarray(image.resize(REFERENCE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
            / 255
        )
        part_ids.append(name[:-4])
    if (len(labels), sum(labels)) != EXPECTED_COUNTS[split]:
        raise ValueError(f"Unexpected {split} counts. Supply the official KolektorSDD2 archive.")
    return (
        ImageBatch(
            np.asarray(photos, dtype=np.float32),
            np.asarray(labels, dtype=np.int64),
            np.asarray(part_ids),
            np.full(len(labels), "group-unavailable"),
            np.where(labels, "defect", "clean"),
        ),
        fingerprints,
    )


def _subset(batch: ImageBatch, rows: np.ndarray) -> ImageBatch:
    return ImageBatch(
        batch.images[rows],
        batch.labels[rows],
        batch.part_ids[rows],
        batch.groups[rows],
        batch.defect_types[rows],
    )


def official_partitions(path: Path, *, seed: int) -> dict[str, ImageBatch]:
    """Keep the official test split untouched and draw calibration from its training split."""
    with ZipFile(path) as archive:
        training, train_hashes = _read_split(archive, "train")
        test, test_hashes = _read_split(archive, "test")
    if train_hashes & test_hashes:
        raise ValueError("Identical decoded images occur in the official train and test splits.")
    train_rows, calibration_rows = train_test_split(
        np.arange(len(training.labels)),
        test_size=0.2,
        random_state=seed,
        stratify=training.labels,
    )
    return {
        "train": _subset(training, train_rows),
        "calibration": _subset(training, calibration_rows),
        "official_test": test,
    }
