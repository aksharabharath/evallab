# Case study: PathMNIST robustness

## Question

Can a small histology image classifier stay reliable when the input images are blurry, noisy, brighter, or color-shifted?

PathMNIST is a 9-class colorectal histology benchmark. A model can look reasonable on clean test images while relying on color and brightness cues that break under realistic scanner or stain variation.

## Setup

- **Dataset:** PathMNIST (28×28 RGB histology patches)
- **Model:** small 3-convolution CNN
- **Training subset:** 6,000 images, 3 epochs
- **Test subset:** 1,500 images
- **Corruptions:** blur, Gaussian noise, brightness reduction, color shift
- **Severities:** 1–5 for each corruption
- **Tooling:** `evallab.image_robustness` + `TorchImageClassifierAdapter`

The corruption suite is **generic**: blur, Gaussian noise, brightness reduction, and channel color shift. It is not a validated histology stain-shift or scanner-shift model. This is a deliberately small demo run, not a clinical model or a full benchmark.

## Clean result

| Metric | Value |
|---|---:|
| Accuracy | 57.3% |
| Macro-F1 | 44.2% |
| Mean confidence | 45.2% |
| Mean confidence on correct predictions | 56.1% |
| Mean confidence on wrong predictions | 30.6% |

## Robustness result

Mean accuracy across the 20 corruption conditions dropped to **31.9%** — a **25.4 percentage-point** drop from clean accuracy.

| Corruption | Severity 1 | Severity 2 | Severity 3 | Severity 4 | Severity 5 |
|---|---:|---:|---:|---:|---:|
| Blur | 57.3% | 56.8% | 56.7% | 56.7% | 56.4% |
| Noise | 53.7% | 47.2% | 37.7% | 26.3% | 19.0% |
| Brightness | 33.3% | 11.2% | 11.1% | 11.1% | 11.1% |
| Color shift | 20.7% | 24.6% | 18.5% | 17.7% | 11.3% |

**Worst condition:** brightness at severity 3 — **11.1% accuracy**.

The interesting finding is not just that accuracy dropped. The model was surprisingly blur-tolerant but collapsed under brightness and color shift. That points to a specific failure mode: it was relying heavily on color/brightness cues rather than shape and texture alone.

## Grad-CAM

![Grad-CAM overlay on a PathMNIST test patch](assets/pathmnist-gradcam.png)

The overlay highlights the region contributing most to the predicted class. Grad-CAM is a debugging aid, not a clinical explanation.

## What this shows

- A clean accuracy number can hide a brittle model.
- Robustness should be measured by corruption type and severity, not one aggregate score.
- Image models need to be evaluated across brightness and color shifts, not just blur or noise.
- The report should make failure modes obvious enough to act on.

## Limitations

- Small training subset and only 3 epochs
- Single seed
- Not hyperparameter-tuned
- PathMNIST is a benchmark; these results do not imply clinical usefulness
- Corruption severities are synthetic, not a substitute for real scanner/stain variation

## Reproduce

From a clone of the repository:

```bash
pip install -e ".[image]"
python examples/pathmnist_robustness.py
```

The script writes `examples/pathmnist_robustness.html`, `examples/pathmnist_robustness.json`, and `examples/pathmnist_gradcam.png` (ignored by git).
