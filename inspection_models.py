"""Train a texture baseline and a small CPU CNN from the same training images."""

from collections.abc import Callable

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, sobel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from inspection_data import ImageBatch


def texture_features(images: np.ndarray) -> np.ndarray:
    """Summarize contrast, dark residuals and edge outliers per image."""
    detail = images - gaussian_filter(images, sigma=(0, 1.2, 1.2))
    edge = np.hypot(sobel(images, axis=1), sobel(images, axis=2))
    return np.column_stack(
        [
            images.mean(axis=(1, 2)),
            images.std(axis=(1, 2)),
            detail.std(axis=(1, 2)),
            np.quantile(detail, 0.005, axis=(1, 2)),
            np.quantile(np.abs(detail), 0.995, axis=(1, 2)),
            np.quantile(edge, 0.995, axis=(1, 2)),
        ]
    )


def fit_texture(train: ImageBatch, seed: int) -> Pipeline:
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=600, random_state=seed),
    )
    return baseline.fit(texture_features(train.images), train.labels)


class SurfaceCNN(nn.Module):
    """Pool both localized high responses and distributed texture evidence."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(48, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        maps = self.features(images)
        pooled = torch.cat((maps.amax(dim=(2, 3)), maps.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled).squeeze(1)


def fit_cnn(
    train: ImageBatch,
    *,
    seed: int,
    epochs: int,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> SurfaceCNN:
    """Use fixed epochs and a class weight learned from training labels only."""
    if epochs < 1 or np.unique(train.labels).size != 2:
        raise ValueError("CNN fitting requires positive epochs and both training classes.")
    torch.manual_seed(seed)
    model = SurfaceCNN()
    tensor = TensorDataset(
        torch.from_numpy(train.images[:, None]),
        torch.from_numpy(train.labels.astype(np.float32)),
    )
    loader = DataLoader(
        tensor, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    positives = int(train.labels.sum())
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(train.labels) - positives) / positives)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(epochs):
        for images, labels in loader:
            if transform is not None:
                images = transform(images)
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def cnn_scores(model: SurfaceCNN, batch: ImageBatch) -> np.ndarray:
    images = torch.from_numpy(batch.images[:, None])
    return torch.cat([model(chunk).sigmoid() for chunk in images.split(32)]).numpy()
