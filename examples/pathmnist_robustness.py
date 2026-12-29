"""Phase 3 flagship example: PathMNIST corruption robustness + Grad-CAM.

Downloads pathmnist.npz if needed (about 205 MB), trains a small CNN on a
subset for speed, evaluates blur/noise/brightness/color-shift robustness, and
writes JSON + HTML reports plus a Grad-CAM overlay.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from evallab.evaluate import write_report_json  # noqa: E402
from evallab.image_robustness import (  # noqa: E402
    TorchImageClassifierAdapter,
    evaluate_image_robustness,
    grad_cam_heatmap,
    overlay_grad_cam,
)
from evallab.report import render_image_robustness_report  # noqa: E402

DATA_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
DEFAULT_DATA = Path("/tmp/pathmnist.npz")
CLASSES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
]


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 9) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.ReLU(inplace=True)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.act(self.conv3(x))
        return self.head(x)


def _download(data_path: Path) -> None:
    if data_path.exists():
        return
    data_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading PathMNIST to {data_path} ...")
    with requests.get(DATA_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with data_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def _load_split(npz: np.lib.npyio.NpzFile, split: str, limit: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    images = npz[f"{split}_images"].astype(np.float32) / 255.0
    labels = npz[f"{split}_labels"].astype(np.int64).reshape(-1)
    if limit is not None and limit < len(images):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(images), size=limit, replace=False)
        images = images[idx]
        labels = labels[idx]
    return images, labels


def _train(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float) -> None:
    X_t = torch.from_numpy(np.transpose(X, (0, 3, 1, 2))).float()
    y_t = torch.from_numpy(y).long()
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        print(f"epoch {epoch}/{epochs} — train loss {total_loss / len(X):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to pathmnist.npz")
    parser.add_argument("--train-limit", type=int, default=6000)
    parser.add_argument("--test-limit", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    _download(data_path)
    npz = np.load(data_path)
    X_train, y_train = _load_split(npz, "train", args.train_limit, args.seed)
    X_test, y_test = _load_split(npz, "test", args.test_limit, args.seed)

    torch.manual_seed(args.seed)
    model = SmallCNN(num_classes=9)
    _train(model, X_train, y_train, epochs=args.epochs, batch_size=128, lr=1e-3)

    adapter = TorchImageClassifierAdapter(model)
    payload = evaluate_image_robustness(
        adapter.predict_proba,
        X_test,
        y_test,
        corruptions=("blur", "noise", "brightness", "color_shift"),
        severities=(1, 2, 3, 4, 5),
        seed=args.seed,
    )

    out_json = ROOT / "pathmnist_robustness.json"
    out_html = ROOT / "pathmnist_robustness.html"
    write_report_json(payload, out_json)
    out_html.write_text(render_image_robustness_report(payload), encoding="utf-8")

    # Grad-CAM on one test image (predicted class).
    image = X_test[0]
    tensor = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
    heatmap, cls = grad_cam_heatmap(model, tensor, model.conv3, device="cpu")
    overlay = overlay_grad_cam(image, heatmap)
    out_png = ROOT / "pathmnist_gradcam.png"
    Image.fromarray((overlay * 255).astype(np.uint8)).save(out_png)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_html}")
    print(f"Wrote {out_png}")
    print(f"Clean accuracy: {payload['clean']['accuracy']:.4f}")
    print(f"Mean corrupted accuracy: {payload['summary']['mean_accuracy']:.4f}")
    print(f"Worst condition: {payload['summary']['worst_condition']}")
    print(f"Grad-CAM target class: {cls} ({CLASSES[cls]})")


if __name__ == "__main__":
    main()
