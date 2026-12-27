# Fiducio

**Fiducio** is a model-agnostic Python library for **post-hoc calibration of 2D
and 3D semantic segmentation** models. It turns the logits or probabilities of
any segmentation model into better-calibrated probabilities, using a small
labelled calibration set and no retraining.

Fiducio does not depend on any particular architecture: a PyTorch U-Net,
nnU-Net, SegFormer or any other model that produces logits can be calibrated.
It accompanies the paper
[*Rethinking Post-Hoc Calibration in Semantic Segmentation*](https://openreview.net/forum?id=xwNoSNxgxV)
(Kirscher et al., Transactions on Machine Learning Research, 2026; preprint
[arXiv:2607.01902](https://arxiv.org/abs/2607.01902)), which introduces the
translation-invariant and class-conditional calibrators (MSc, CDC, CMSap, CMSop)
implemented here.

## Why calibrate?

Segmentation networks can be **over-confident**: predictions with confidence
0.99 need not be correct 99% of the time. Post-hoc calibration learns a
lightweight transform on a held-out calibration set that aims to make predicted
probabilities match observed frequencies, without retraining the model. See
[Concepts](concepts.md) for the setup and
[Calibrators](calibrators.md) for the decision and ordering guarantees.

## Install

```bash
pip install fiducio
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.10. See
[Installation](installation.md) for extras, the GitHub install and the security
rationale for the PyTorch floor.

## Core calibrators

Fiducio ships nine parametric calibrators plus a binary isotonic map. They
differ in expressiveness, cost and what they guarantee.

| Class | Alias | Translation-invariant | Decision preservation | Use when |
|-------|-------|:---------------------:|-----------------------|----------|
| [`TemperatureScaling`](calibrators.md) | `TS` | yes | argmax and full order | Start here: one scalar, cheapest |
| [`EnsembleTemperatureScaling`](calibrators.md) | `ETS` | yes | argmax and full order | You combine several models |
| [`VectorScaling`](calibrators.md) | `VS` | no | — | Per-class scale and bias suffice |
| [`MatrixScaling`](calibrators.md) | `MS` | no | — | Full `C × C` affine map |
| [`TranslationInvariantMatrixScaling`](calibrators.md) | `MSc` | yes | — | A matrix that respects logit shifts |
| [`DirichletCalibration`](calibrators.md) | `DC` | yes | — | Matrix fitted on log-probabilities |
| [`ClassConditionalMatrixScaling`](calibrators.md) | `CMS` / `CDC` | yes | — | One affine map per top class |
| [`ArgmaxPreservingMatrixScaling`](calibrators.md) | `CMSAP` / `CMSap` | yes | argmax | The predicted class must not change |
| [`OrderPreservingMatrixScaling`](calibrators.md) | `CMSOP` / `CMSop` | yes | argmax and full order | The full ranking must not change |

Decision and ordering guarantees hold in exact arithmetic and are subject to
floating-point ties and rounding; see [Calibrators](calibrators.md) for the
details, including binary isotonic calibration.

## Reliability before/after

![Reliability before/after calibration](assets/reliability_before_after.png "Reliability diagrams before and after applying TemperatureScaling and CMSop")

## Audit first

```python
import fiducio

report = fiducio.diagnose(model, val_loader)
print(report)  # class balance, calibration intervals, low-Dice classes/images
```

The v0.8.0 workflow runs end to end: `diagnose` -> `fit_loader` (bounded
streaming fit; see `collect_voxel_sample`) or `compare_calibrators` ->
`segmentation_audit` (DSC delta and flip rate) and `boundary_aware_ece` (alias
`ba_ece`, default `n_bins=15`). See the [nnU-Net v2 guide](guides/nnunet.md),
[MONAI guide](guides/monai.md) and
[SegFormer Colab quickstart](https://colab.research.google.com/github/fiducio-ai/Fiducio/blob/main/notebooks/quickstart_segformer_colab.ipynb).

## A 30-second example

```python
import torch
from fiducio import TemperatureScaling

torch.manual_seed(0)
logits = torch.randn(8, 4, 64, 64)  # (B, C, H, W) from your model
labels = torch.randint(0, 4, (8, 64, 64))  # (B, H, W) calibration labels

calibrator = TemperatureScaling(device="cpu").fit(logits, labels)
new_logits = torch.randn(2, 4, 64, 64)  # separate cases
probs = calibrator.transform(new_logits)  # calibrated probabilities
```

These random tensors demonstrate the API, not a calibration benchmark. Continue
with the [Quickstart](quickstart.md) or see
[before/after reliability diagrams](plots.md).

## Documentation

Start with the [Quickstart](quickstart.md), then
[Concepts](concepts.md), [Calibrators](calibrators.md) and the
[Examples](examples.md). The
[paper project page](https://fiducio-ai.github.io/Fiducio/paper/) has
interactive illustrations and published results.

## Project status

Fiducio is **beta** (`0.x`). The API is usable and tested, but may still change
before `1.0`. It is not certified for safety-critical clinical use.
