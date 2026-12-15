"""Synthetic image classification baseline, not real defect detection."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def dataset(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    images = rng.normal(0, 0.2, (n, 16, 16))
    labels = rng.integers(0, 2, n)
    # Inject a bright stripe at random columns to represent a simulated defect.
    for i in np.flatnonzero(labels):
        col = rng.integers(1, 15)
        images[i, :, col] += 1
    return images, labels


def features(images):
    # Column means retain stripe evidence regardless of its location.
    return images.mean(axis=1).max(axis=1).reshape(-1, 1)


def evaluate() -> float:
    x, y = dataset(42)
    test_x, test_y = dataset(43)
    model = LogisticRegression().fit(features(x), y)
    return float(balanced_accuracy_score(test_y, model.predict(features(test_x))))


if __name__ == "__main__":
    print({"synthetic_balanced_accuracy": evaluate()})
