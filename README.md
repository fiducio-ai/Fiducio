# Fiducio

[![Tests](https://github.com/fiducio-ai/Fiducio/actions/workflows/tests.yml/badge.svg)](https://github.com/fiducio-ai/Fiducio/actions/workflows/tests.yml)
[![Docs](https://github.com/fiducio-ai/Fiducio/actions/workflows/docs.yml/badge.svg)](https://fiducio-ai.github.io/Fiducio/)
[![PyPI version](https://img.shields.io/pypi/v/fiducio)](https://pypi.org/project/fiducio/)
[![PyPI downloads](https://img.shields.io/pypi/dm/fiducio)](https://pypi.org/project/fiducio/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/fiducio-ai/Fiducio/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/TMLR-2026-b31b1b)](https://openreview.net/forum?id=xwNoSNxgxV)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fiducio-ai/Fiducio/blob/main/notebooks/quickstart_segformer_colab.ipynb)
[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/fiducio-ai/Fiducio?utm_source=badge)

**Fiducio** is a model-agnostic Python library of **post-hoc calibrators for 2D
and 3D semantic segmentation**. It fits a probability transform on the logits or
probabilities of any segmentation model, using a held-out labelled calibration
set, without retraining the model. It implements temperature, vector, matrix and
Dirichlet scaling, the translation-invariant matrix-scaling variant (MSc), and
the class-conditional calibrators (CDC, CMSap, CMSop) introduced in the paper
[*Rethinking Post-Hoc Calibration in Semantic Segmentation*](https://arxiv.org/abs/2607.01902)
(TMLR 2026).

Fiducio only sees `(B, C, *spatial)` tensors, so it works with a PyTorch U-Net,
nnU-Net, SegFormer or any model that produces logits. Whether the segmentation
is preserved depends on the calibrator; see the guarantees below.

![Reliability diagrams of an over-confident model before and after calibration with TemperatureScaling and CMSop](https://raw.githubusercontent.com/fiducio-ai/Fiducio/main/docs/assets/reliability_before_after.png)

*Top-1 reliability diagrams on held-out synthetic data (regenerate with
[`examples/readme_figure.py`](https://github.com/fiducio-ai/Fiducio/blob/main/examples/readme_figure.py)).*

## Install

Fiducio is available on [PyPI](https://pypi.org/project/fiducio/):

```bash
pip install fiducio
```

or, in a uv application:

```bash
uv add fiducio
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.10 (a security floor, see
[installation](https://github.com/fiducio-ai/Fiducio/blob/main/docs/installation.md#why-pytorch--210)).
The core install depends only on `numpy` and `torch`. Optional extras:
`fiducio[plots]` (matplotlib reliability diagrams), `fiducio[docs]`,
`fiducio[dev]`, `fiducio[all]`.

To install the development version from GitHub:

```bash
pip install "git+https://github.com/fiducio-ai/Fiducio.git"
```

For development from a checkout, use the committed uv lockfile:

```bash
uv sync --locked
uv run --no-sync pytest
```

This uses CPU PyTorch for development. See
[CONTRIBUTING.md](https://github.com/fiducio-ai/Fiducio/blob/main/CONTRIBUTING.md)
for the pinned uv version, documentation and build commands.

## Quick start

Audit any PyTorch segmenter on a held-out labelled `DataLoader` before fitting:

```python
import fiducio

report = fiducio.diagnose(model, val_loader)  # model returns (B, C, *spatial) logits
print(report)  # class balance, calibration with image-bootstrap intervals, failures
```

Then fit a calibrator from a held-out, labelled calibration set:

```python
import torch
from fiducio import TemperatureScaling, load_calibrator

# From a held-out, labelled calibration set:
torch.manual_seed(0)
logits = torch.randn(8, 4, 64, 64)  # (B, C, H, W) model logits
labels = torch.randint(0, 4, (8, 64, 64))  # (B, H, W) labels

calibrator = TemperatureScaling(input_type="logits", device="cpu").fit(logits, labels)

# Apply to new predictions (returns calibrated probabilities):
probs = calibrator.transform(torch.randn(2, 4, 64, 64))

# Save and reload (loads on CPU by default):
calibrator.save("calibrator.pt")
calibrator = load_calibrator("calibrator.pt")
```

The random tensors demonstrate the API. Measure calibration on separate test
cases; see the [Quickstart](https://fiducio-ai.github.io/Fiducio/quickstart/).

Every calibrator exposes the same API:
`fit(predictions, targets, mask=None)`, `fit_loader(model, loader, ...)`,
`transform`, `predict_proba`, `fit_transform`, `save`, and the top-level
`load_calibrator`. `transform` returns probabilities; `decision_function`
returns calibrated logits. `device=None` (the default) selects CPU; pass
`device="cuda"` for a GPU. See
[Concepts](https://fiducio-ai.github.io/Fiducio/concepts/).

## Why Fiducio?

Feature comparison with the libraries evaluated on the
[Benchmark](https://fiducio-ai.github.io/Fiducio/benchmark/) page (synthetic
voxels):

| | Fiducio | netcal | torch-uncertainty | dirichletcal |
|---|:-:|:-:|:-:|:-:|
| Native `(B, C, *spatial)` input, 2D and 3D | yes | no (flatten to `(N, C)`) | temperature only (other scalers need `(N, C)`) | no (flatten to `(N, C)`) |
| `mask` and `ignore_index` | yes | no (index before `fit`) | no mask (`-100` ignored by the loss) | no (index before `fit`) |
| Logits as input | yes | no, probabilities only | yes | no, probabilities only |
| Save and reload a fitted calibrator | yes | yes (`save_model`) | manual (`state_dict` + `set_model`) | not evaluated |
| Per-class bias in vector scaling | yes | n/a | no | n/a |
| Class-conditional calibrators (CDC, CMSap, CMSop) | yes | none among the methods tested | none among the methods tested | none among the methods tested |
| Multi-rater MHR targets | yes | not evaluated | not evaluated | not evaluated |
| Streaming 3D `fit_loader` / `collect_voxel_sample` | yes | not evaluated | not evaluated | not evaluated |
| Boundary-aware ECE (`ba_ece`) and DSC/flip-rate audit | yes | not evaluated | not evaluated | not evaluated |

"not evaluated" means the capability was not tested for the benchmark page,
not that the library lacks it; "n/a" means no vector-scaling method was tested
for that library. The committed benchmark results and timings were measured on
Fiducio 0.8.1; see the
[Benchmark](https://fiducio-ai.github.io/Fiducio/benchmark/) for the protocol,
recorded versions and caveats.

## Accepted tensor shapes

The class axis is **always** dimension 1.

| Use case | `predictions` | `targets` |
|----------|---------------|-----------|
| 2D segmentation | `(B, C, H, W)` | `(B, H, W)` |
| 3D segmentation | `(B, C, D, H, W)` | `(B, D, H, W)` |
| general n-D | `(B, C, *spatial)` | `(B, *spatial)` |
| per-pixel table | `(N, C)` | `(N,)` |

Inputs may be `logits` or `probs` (set `input_type`). Binary segmentation is two
channels (`C = 2`). Floating class-distribution targets, including MHR, have the
same shape as predictions. Use `mask` to exclude soft targets; `ignore_index`
applies to hard labels.

## Calibrators

This is a summary; the canonical table, with parameters and API links, is in
[Calibrators](https://fiducio-ai.github.io/Fiducio/calibrators/).

| Class | Alias | Translation-invariant | Decision preservation |
|-------|-------|:---------------------:|-----------------------|
| `TemperatureScaling` | `TS` | yes | argmax and full order |
| `EnsembleTemperatureScaling` | `ETS` | yes | argmax and full order¹ |
| `VectorScaling` | `VS` | no | — |
| `MatrixScaling` | `MS` | no | — |
| `TranslationInvariantMatrixScaling` | `MSc` | yes | — |
| `DirichletCalibration` | `DC` | yes | — |
| `ClassConditionalMatrixScaling` | `CMS` / `CDC` | yes | — |
| `ArgmaxPreservingMatrixScaling` | `CMSAP` / `CMSap` | yes | argmax |
| `OrderPreservingMatrixScaling` | `CMSOP` / `CMSop` | yes | argmax and full order |
| `BinaryIsotonicCalibration` | — | yes | none; may change the decision at 0.5 |

¹ In exact arithmetic; in `float32` the mixture can resolve near-ties differently
once it collapses towards the uniform component.

Translation-invariant means the output is unchanged when the same constant is
added to every input logit of a voxel. Every calibrator exposes
`decision_function` (calibrated logits, or log-probabilities for isotonic
calibration). The nine parametric methods have a configurable `optimizer` (`"adam"` or
`"lbfgs"`): eight default to `"adam"`, while `TemperatureScaling()` defaults to
`optimizer="lbfgs"` when early stopping is unset, and to `"adam"` when
`patience`/`lr_patience` is passed without an explicit `optimizer`. Isotonic
fitting uses weighted PAVA instead.
The paper method mapping is in [Calibrators](https://fiducio-ai.github.io/Fiducio/calibrators/#paper-method-mapping);
LTS is not included in this release.

### Early stopping

Adam-fitted calibrators support early stopping on a validation set, with an
optional learning-rate decay on plateaus:

```python
from fiducio import OrderPreservingMatrixScaling

calibrator = OrderPreservingMatrixScaling(max_iter=2000, patience=20, lr_patience=10)
calibrator.fit(
    logits,
    labels,
    val_predictions=val_logits,
    val_targets=val_labels,  # held out from both
)
```

The iterate with the best validation NLL is kept. The default `max_iter` is
short, so it can underfit expressive calibrators; prefer a larger `max_iter`
together with `patience` for CDC, CMSap and CMSop. This reproduces only the
Adam + validation-NLL recipe; the paper's case batching, class weighting,
schedules, clipping and hyperparameter search are not part of the library (see
the [implementation guide](https://github.com/fiducio-ai/Fiducio/blob/main/reproducibility/README.md)).
Details are in [Concepts](https://fiducio-ai.github.io/Fiducio/concepts/#early-stopping).

### Large 3D volumes

For large 3D datasets (for example nnU-Net or MONAI pipelines),
`Calibrator.fit_loader(model, loader, ...)` streams `(model, DataLoader)` batches
and fits on a bounded voxel sample instead of materialising every voxel;
`collect_voxel_sample` exposes the sampled voxels for reuse. The sample is
subsampled, not the full voxel population, so choose and record the sampling
policy. See the
[nnU-Net v2 guide](https://fiducio-ai.github.io/Fiducio/guides/nnunet/) and
[MONAI guide](https://fiducio-ai.github.io/Fiducio/guides/monai/).

## Metrics and diagnostics

Calibration metrics are included: `negative_log_likelihood`,
`expected_calibration_error` (ECE, population-weighted over voxels),
`unweighted_calibration_error` (ACE, unweighted over the same bins),
`brier_score`, `reliability_curve`, `boundary_aware_ece` (alias `ba_ece`,
default `n_bins=15`) for boundary calibration (`boundary_mask` selects the
boundary voxels), plus an optional reliability-diagram plot
(`fiducio.plots.reliability_diagram`, needs `fiducio[plots]`).
`expected_calibration_error`,
`unweighted_calibration_error`, `negative_log_likelihood` and `brier_score`
default to `reduction="voxel"`; pass `reduction="case"` to aggregate per case
instead of pooling voxels. `compare_calibrators` evaluates candidate calibrators
on shared splits and returns a `ComparisonResult` of `ComparisonRow`s.

Before calibrating, `fiducio.diagnose(logits, labels)` — or
`fiducio.diagnose(model, loader)` for a streamed `DataLoader` — returns a
`ReliabilityReport` describing the model on the calibration set: class balance,
global calibration with bootstrap intervals over images, per-class calibration,
and images or classes where the Dice is close to zero. It does not print by
itself; call `print(fiducio.diagnose(...))` to read it
([guide](https://github.com/fiducio-ai/Fiducio/blob/main/docs/diagnostics.md)).
Its intervals are not the paper's hierarchical-bootstrap tests.

After calibrating, `segmentation_audit` returns a `SegmentationAudit` with the
DSC delta and argmax flip rate against the uncalibrated model; preserving
calibrators should show zero change up to floating-point ties. The paper's
paired hierarchical-bootstrap tests are not included.
`unweighted_calibration_error` is the unweighted mean over non-empty uniform
bins, so each non-empty bin weighs the same (not the adaptive ACE of other work);
it is also available under the backwards-compatible alias
`average_calibration_error`. Decision and ordering guarantees hold in exact
arithmetic and are subject to floating-point ties and rounding; they do not cover
thresholded or post-processed segmentations.

## Multi-rater calibration

[TwinTrack](https://arxiv.org/abs/2604.15950v2) (Kirscher et al., MIDL 2026,
short paper) motivates binary isotonic calibration towards the mean human
response (MHR). Fiducio also extends its nine parametric methods to accept
class distributions. Missing annotations are excluded from the vote counts.

```python
from fiducio import BinaryIsotonicCalibration, mean_human_response

mhr, annotated = mean_human_response(annotations, num_classes=2)  # (B,C,*spatial)
cal = BinaryIsotonicCalibration(input_type="probs").fit(probabilities, mhr, mask=annotated)
calibrated = cal.transform(test_probabilities)
```

The isotonic map is binary, with at most 250 bins and weighted PAVA. It may
change a segmentation at threshold 0.5. Its tie handling and interpolation are
Fiducio conventions; exact TwinTrack reproduction is not claimed. Fits keep
their selected voxels in memory; see `fit_loader` above for large 3D data. See
the [multi-rater guide](https://fiducio-ai.github.io/Fiducio/multi_rater/).

## Documentation

Full guide and API reference: **https://fiducio-ai.github.io/Fiducio/**

- [Installation](https://fiducio-ai.github.io/Fiducio/installation/)
- [Quickstart](https://fiducio-ai.github.io/Fiducio/quickstart/)
- [Concepts](https://fiducio-ai.github.io/Fiducio/concepts/)
- [Multi-rater calibration](https://fiducio-ai.github.io/Fiducio/multi_rater/)
- [Calibrators](https://fiducio-ai.github.io/Fiducio/calibrators/)
- [Reliability diagnostics](https://fiducio-ai.github.io/Fiducio/diagnostics/)
- [Benchmark](https://fiducio-ai.github.io/Fiducio/benchmark/)
- [Examples](https://fiducio-ai.github.io/Fiducio/examples/)
- [Tutorial (Oxford Pets)](https://fiducio-ai.github.io/Fiducio/tutorial/)
- [nnU-Net v2 guide](https://fiducio-ai.github.io/Fiducio/guides/nnunet/)
- [MONAI guide](https://fiducio-ai.github.io/Fiducio/guides/monai/)
- [SegFormer Colab quickstart](https://colab.research.google.com/github/fiducio-ai/Fiducio/blob/main/notebooks/quickstart_segformer_colab.ipynb)
- [Plotting](https://fiducio-ai.github.io/Fiducio/plots/)

The [paper project page](https://fiducio-ai.github.io/Fiducio/paper/) presents
the methods, interactive illustrations and published results. The
[implementation guide](https://github.com/fiducio-ai/Fiducio/blob/main/reproducibility/README.md)
records method mapping, numerical-reference coverage, fitting limits and the
remaining steps needed to reproduce the paper's experiments.

### Results in the paper

The paper compares these calibrators on real segmentation benchmarks. The
reliability diagrams below show uncalibrated ensemble pooling against the best
calibrator per dataset; the protocol, datasets and metrics are in the paper.
This repository ships the calibrators, not the fitted models, checkpoints or the
paper's exact experiment pipelines, so it does not regenerate these figures.

![Reliability diagrams from the paper on three datasets](https://raw.githubusercontent.com/fiducio-ai/Fiducio/main/docs/assets/paper_reliability.png)

## Citation

Fiducio accompanies the paper *Rethinking Post-Hoc Calibration in Semantic
Segmentation* (Kirscher et al., Transactions on Machine Learning Research, 2026;
[OpenReview](https://openreview.net/forum?id=xwNoSNxgxV), preprint: [arXiv:2607.01902](https://arxiv.org/abs/2607.01902)).
If you use Fiducio in your research, please cite it using the metadata in
[`CITATION.cff`](https://github.com/fiducio-ai/Fiducio/blob/main/CITATION.cff), or:

```bibtex
@article{kirscher2026rethinking,
  title   = {Rethinking Post-Hoc Calibration in Semantic Segmentation},
  author  = {Kirscher, Tristan and Kahl, Kim-Celine and Kovacs, Balint and
             Rokuss, Maximilian and Maier-Hein, Klaus and Coubez, Xavier and
             Meyer, Philippe and Faisan, Sylvain},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=xwNoSNxgxV}
}
```

For work using calibration to MHR or the isotonic approach, also cite
*TwinTrack: Post-hoc Multi-Rater Calibration for Medical Image Segmentation*
(Kirscher et al., MIDL 2026, short paper):

```bibtex
@misc{kirscher2026twintrack,
  title         = {TwinTrack: Post-hoc Multi-Rater Calibration for Medical Image Segmentation},
  author        = {Kirscher, Tristan and Ertl, Alexandra and Maier-Hein, Klaus and
                   Coubez, Xavier and Meyer, Philippe and Faisan, Sylvain},
  year          = {2026},
  eprint        = {2604.15950},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Accepted at MIDL 2026, short paper},
  url           = {https://arxiv.org/abs/2604.15950v2}
}
```

## Status

Fiducio is **beta** (`0.x`): usable and tested, with an API that may still change
before `1.0`. It is not certified for safety-critical or clinical use.

## License

[Apache-2.0](https://github.com/fiducio-ai/Fiducio/blob/main/LICENSE).
