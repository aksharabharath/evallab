"""Image robustness tools for EvalLab Phase 3.

Core corruption functions work on float image arrays in NHWC layout with values
in [0, 1]. PyTorch integration is optional and imported lazily.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import accuracy_score, f1_score

CORRUPTIONS = ("blur", "noise", "brightness", "color_shift")
SEVERITIES = (1, 2, 3, 4, 5)


def _as_float_images(images: Any) -> np.ndarray:
    arr = np.asarray(images)
    if arr.ndim not in (3, 4):
        raise ValueError("images must have shape (N,H,W) or (N,H,W,C)")
    arr = arr.astype(np.float32)
    if arr.size and arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def apply_blur(images: Any, severity: int) -> np.ndarray:
    arr = _as_float_images(images)
    sigma = 0.5 * float(severity)
    if arr.ndim == 4:
        return gaussian_filter(arr, sigma=(0.0, sigma, sigma, 0.0), mode="nearest").astype(np.float32)
    return gaussian_filter(arr, sigma=(0.0, sigma, sigma), mode="nearest").astype(np.float32)


def apply_noise(images: Any, severity: int, seed: int = 42) -> np.ndarray:
    arr = _as_float_images(images)
    rng = np.random.default_rng(seed)
    std = 0.05 * float(severity)
    return np.clip(arr + rng.normal(0.0, std, size=arr.shape).astype(np.float32), 0.0, 1.0)


def apply_brightness(images: Any, severity: int) -> np.ndarray:
    arr = _as_float_images(images)
    factor = max(0.2, 1.0 - 0.12 * float(severity))
    return np.clip(arr * factor, 0.0, 1.0).astype(np.float32)


def apply_color_shift(images: Any, severity: int, seed: int = 42) -> np.ndarray:
    arr = _as_float_images(images)
    if arr.ndim == 3:
        return apply_brightness(arr, severity)
    channels = arr.shape[-1]
    rng = np.random.default_rng(seed)
    gains = 1.0 + rng.uniform(-0.1 * float(severity), 0.1 * float(severity), size=(1, 1, 1, channels))
    return np.clip(arr * gains.astype(np.float32), 0.0, 1.0).astype(np.float32)


def apply_corruption(images: Any, corruption: str, severity: int, seed: int = 42) -> np.ndarray:
    if corruption == "blur":
        return apply_blur(images, severity)
    if corruption == "noise":
        return apply_noise(images, severity, seed=seed)
    if corruption == "brightness":
        return apply_brightness(images, severity)
    if corruption == "color_shift":
        return apply_color_shift(images, severity, seed=seed)
    raise ValueError(f"Unknown corruption {corruption!r}. Choose from {CORRUPTIONS}")


def multiclass_metrics(y_true: Any, probs: Any) -> dict[str, Any]:
    y = np.asarray(y_true).astype(int).reshape(-1)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2:
        raise ValueError("probs must have shape (N, C)")
    preds = p.argmax(axis=1)
    confidence = p.max(axis=1)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "mean_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[preds == y].mean()) if np.any(preds == y) else None,
        "mean_confidence_wrong": float(confidence[preds != y].mean()) if np.any(preds != y) else None,
    }


def evaluate_image_robustness(
    predict_proba: Callable[[np.ndarray], np.ndarray],
    images: Any,
    labels: Any,
    corruptions: Iterable[str] = CORRUPTIONS,
    severities: Iterable[int] = SEVERITIES,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a classifier across corruption types and severity levels."""
    arr = _as_float_images(images)
    y = np.asarray(labels).astype(int).reshape(-1)
    clean = multiclass_metrics(y, predict_proba(arr))
    rows: list[dict[str, Any]] = []
    for c_idx, corruption in enumerate(corruptions):
        for severity in severities:
            corrupted = apply_corruption(arr, corruption, int(severity), seed=seed + c_idx * 100 + int(severity))
            metrics = multiclass_metrics(y, predict_proba(corrupted))
            row = {
                "corruption": corruption,
                "severity": int(severity),
                **metrics,
                "accuracy_delta": float(metrics["accuracy"] - clean["accuracy"]),
                "macro_f1_delta": float(metrics["macro_f1"] - clean["macro_f1"]),
            }
            rows.append(row)
    worst = min(rows, key=lambda r: r["accuracy"]) if rows else None
    mean_accuracy = float(np.mean([r["accuracy"] for r in rows])) if rows else clean["accuracy"]
    return {
        "schema_version": "0.3",
        "clean": clean,
        "corruptions": rows,
        "summary": {
            "n_conditions": len(rows),
            "mean_accuracy": mean_accuracy,
            "mean_accuracy_delta": float(mean_accuracy - clean["accuracy"]),
            "worst_condition": None if worst is None else {"corruption": worst["corruption"], "severity": worst["severity"], "accuracy": worst["accuracy"]},
        },
    }


class TorchImageClassifierAdapter:
    """Wrap a PyTorch image classifier as a numpy predict_proba callable."""

    def __init__(
        self,
        model: Any,
        device: str = "cpu",
        mean: Iterable[float] | None = None,
        std: Iterable[float] | None = None,
        input_layout: str = "nhwc",
    ) -> None:
        import torch  # local import keeps torch optional for the core package

        self.torch = torch
        self.model = model.to(device).eval()
        self.device = device
        self.mean = None if mean is None else np.asarray(list(mean), dtype=np.float32).reshape(1, 1, 1, -1)
        self.std = None if std is None else np.asarray(list(std), dtype=np.float32).reshape(1, 1, 1, -1)
        self.input_layout = input_layout

    def predict_proba(self, images: Any) -> np.ndarray:
        arr = _as_float_images(images)
        if arr.ndim == 3:
            arr = arr[..., None]
        if self.mean is not None:
            arr = (arr - self.mean) / (self.std if self.std is not None else 1.0)
        if self.input_layout == "nhwc":
            arr = np.transpose(arr, (0, 3, 1, 2))
        tensor = self.torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        with self.torch.no_grad():
            logits = self.model(tensor)
            probs = self.torch.softmax(logits, dim=1)
        return probs.detach().cpu().numpy()


def grad_cam_heatmap(
    model: Any,
    input_tensor: Any,
    target_layer: Any,
    target_class: int | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, int]:
    """Compute a Grad-CAM heatmap for a single image tensor (C,H,W) or (1,C,H,W)."""
    import torch

    model = model.to(device).eval()
    x = input_tensor.to(device).float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x.requires_grad_(True)
    activations: dict[str, Any] = {}
    gradients: dict[str, Any] = {}

    def forward_hook(_module: Any, _inputs: Any, output: Any) -> None:
        activations["value"] = output.detach()

        def _capture_grad(grad: Any) -> Any:
            gradients["value"] = grad.detach()
            return grad

        output.register_hook(_capture_grad)

    handle_f = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[0, int(target_class)]
        score.backward()
        acts = activations["value"]
        grads = gradients["value"]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy().astype(np.float32), int(target_class)
    finally:
        handle_f.remove()


def overlay_grad_cam(image: Any, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on an RGB image as a red highlight."""
    from PIL import Image

    img = _as_float_images(np.asarray(image)[None, ...])[0]
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    h, w = img.shape[:2]
    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.shape != (h, w):
        heat = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    overlay = img.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] * (1 - alpha) + alpha * heat, 0, 1)
    overlay[..., 1] = overlay[..., 1] * (1 - alpha)
    overlay[..., 2] = overlay[..., 2] * (1 - alpha)
    return np.clip(overlay, 0, 1).astype(np.float32)
