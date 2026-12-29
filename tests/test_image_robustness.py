import unittest

import numpy as np
import torch
from torch import nn

from evallab.image_robustness import (
    TorchImageClassifierAdapter,
    apply_brightness,
    apply_blur,
    apply_color_shift,
    apply_noise,
    evaluate_image_robustness,
    grad_cam_heatmap,
    overlay_grad_cam,
)


class ImageRobustnessTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.images = rng.random((8, 12, 12, 3), dtype=np.float32)
        self.labels = np.array([0, 1, 2, 0, 1, 2, 0, 1])

    def test_corruptions_keep_shape_and_range(self) -> None:
        for fn in (apply_blur, apply_brightness, apply_color_shift):
            out = fn(self.images, 3)
            self.assertEqual(out.shape, self.images.shape)
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)
        out = apply_noise(self.images, 3, seed=1)
        self.assertEqual(out.shape, self.images.shape)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_evaluate_robustness_payload(self) -> None:
        def predict_proba(images: np.ndarray) -> np.ndarray:
            # A toy classifier: class is driven by mean brightness.
            scores = np.stack(
                [images.mean(axis=(1, 2, 3)), 1 - images.mean(axis=(1, 2, 3)), np.full(len(images), 0.2)],
                axis=1,
            )
            return scores / scores.sum(axis=1, keepdims=True)

        payload = evaluate_image_robustness(predict_proba, self.images, self.labels, severities=(1, 2))
        self.assertEqual(payload["schema_version"], "0.3")
        self.assertIn("clean", payload)
        self.assertEqual(len(payload["corruptions"]), 8)
        self.assertIn("worst_condition", payload["summary"])

    def test_torch_adapter_and_gradcam(self) -> None:
        model = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, 3),
        )
        adapter = TorchImageClassifierAdapter(model)
        probs = adapter.predict_proba(self.images)
        self.assertEqual(probs.shape, (8, 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(8), rtol=1e-5, atol=1e-5)

        target_layer = model[0]
        tensor = torch.from_numpy(self.images[0].transpose(2, 0, 1)).float()
        heatmap, cls = grad_cam_heatmap(model, tensor, target_layer)
        self.assertEqual(heatmap.shape, (12, 12))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertIn(cls, (0, 1, 2))

        overlay = overlay_grad_cam(self.images[0], heatmap)
        self.assertEqual(overlay.shape, self.images[0].shape)


if __name__ == "__main__":
    unittest.main()
