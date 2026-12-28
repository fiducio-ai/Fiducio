# Concepts

## Post-hoc calibration

A trained segmentation model outputs a probability distribution over classes for
each voxel. **Calibration** asks whether those probabilities are trustworthy: of
all voxels predicted with confidence 0.9, are about 90% actually correct?

*Post-hoc* calibration leaves the trained model untouched. It fits a small
transform `g` on top of the frozen model. Whether the class decision changes
depends on the calibrator. Choose a decision-preserving method if the argmax
segmentation, and its Dice/IoU, must remain unchanged, subject to floating-point
ties. Thresholded or post-processed segmentations are not covered; see
[Calibrators](calibrators.md).

## You need a separate, labelled calibration set

Fit calibration on labelled data the model did **not** train on. Reusing the
training set can give an overly optimistic estimate. The usual recipe:

1. Train the model on the training split.
2. Hold out a **calibration split** with labels (a slice of validation data).
3. Collect the model's logits and the labels on that split.
4. `fit` a Fiducio calibrator on them.
5. If choosing a method or hyperparameters, use a separate validation split.
6. Evaluate the selected calibrator on a separate **test split**.

A few dozen labelled volumes are often enough for the simpler calibrators;
the paper fitted 50 held-out cases, and the expressive class-conditional
calibrators (CDC, CMSap, CMSop) need a reasonably sized calibration set.

## Logits versus probabilities

- **Logits** are the raw, unnormalised scores before `softmax`. Pass
  `input_type="logits"` (the default).
- **Probabilities** sum to 1 along the class axis. Pass `input_type="probs"`.

Fiducio converts to each method's internal representation. Keep logits when
available: converting to probabilities can round small values to zero. Use the
same `input_type` for fitting and inference.

## Multi-rater targets

[TwinTrack](https://arxiv.org/abs/2604.15950v2) (Kirscher et al., MIDL 2026,
short paper) calibrates probabilities towards the mean human response: the
proportion of annotators assigning each class to a voxel. Fiducio accepts these
floating distributions on all nine parametric methods and provides binary
isotonic regression inspired by TwinTrack. See the
[multi-rater guide](multi_rater.md) for missing votes, weighting, validation and
metric conventions.

## Tensor convention

Fiducio is channel-first with the **class axis fixed at dimension 1**:

- `predictions`: `(B, C, *spatial)`, or the voxel table `(N, C)`
- `targets`: `(B, *spatial)` integer class indices, or `(B, C, *spatial)` floating distributions
- `mask` (optional): `(B, *spatial)`, `True` = valid

The class axis is never guessed from the shape. 2D, 3D and general n-D inputs
are handled by the same code, which flattens every spatial position into an
`(N, C)` table internally.

## Binary versus multiclass

Multiclass segmentation with `C` classes is the default case. **Binary**
(foreground/background) segmentation should be expressed as **two channels**
(`C = 2`) — the same softmax machinery then applies. If your model produces a
single-channel sigmoid output, convert it first with
[`fiducio.two_channel_from_binary`](api/metrics.md):

```python
from fiducio import two_channel_from_binary

# sigmoid_logits has shape (B, 1, *spatial): the positive-class score.
two_channel = two_channel_from_binary(sigmoid_logits, input_type="logits")  # (B, 2, *spatial)
```

## Masks and `ignore_index`

Two complementary ways to exclude voxels from fitting:

- **`mask`** — a boolean tensor; only `True` positions are used.
- **`ignore_index`** — any label equal to this value is dropped (default
  `-100`, matching PyTorch's cross-entropy convention). It must be an integer
  representable as `int64`: booleans, non-integral numbers, strings and
  out-of-range integers raise `TypeError` or `ValueError`.

In `transform`, masked positions are zero across all classes. Pass the same mask
to metrics, since those zero vectors are not probability distributions.
For soft targets, use a mask; `ignore_index` applies only to hard labels.

## Device and dtype

- Computation runs on the calibrator's `device` (`cpu`/`cuda`); `None` selects
  CPU. Pass `device="cuda"` explicitly to run on a GPU.
- Predictions compute in `float32`; labels use `int64` and distributions remain
  floating. Isotonic coordinates and PAVA use `float64`.
- Saved calibrators **load on CPU by default**; pass `map_location="cuda"` to
  `load_calibrator` to load onto a GPU. The device used when saving is not forced.

## Optimizer

The nine parametric calibrators are fitted by gradient descent and expose an
`optimizer` argument. Binary isotonic regression uses weighted PAVA instead:

- `optimizer="adam"` (default for eight of the nine parametric calibrators) —
  Adam, matching the common reference implementations; robust and the safe
  choice. Temperature scaling (including the first stage of
  `EnsembleTemperatureScaling`) parameterises the temperature as
  `1e-6 + exp(raw)` with Adam betas `(0.9, 0.9)`, so an extreme optimum on
  noisy labels is reachable within the default budget while the `1e-6` floor is
  preserved.
- `optimizer="lbfgs"` (default for `TemperatureScaling` when early stopping is
  unset) — L-BFGS with strong-Wolfe line search, fast and accurate for the
  1-D temperature-scaling objective (evaluated in `float64`) and an alternative
  for full-batch fitting on the other calibrators. When `patience` or
  `lr_patience` is passed to `TemperatureScaling` without an explicit
  `optimizer`, it automatically resolves to `"adam"`. Passing
  `optimizer="lbfgs"` explicitly together with early stopping raises
  `ValueError`.

`lr` and `max_iter` default to per-optimizer values (Adam: `lr=0.1`,
`max_iter=200`; L-BFGS: `lr=1.0`, `max_iter=100`; the class-conditional
calibrators keep `lr=0.01` for Adam), and can be overridden explicitly.

`fit` can be called inside a `torch.no_grad()` or `torch.inference_mode()`
evaluation block: gradients are enabled internally, and the result is identical
to a normal fit. Inference (`transform`, `decision_function`) never builds a
graph.

## Early stopping

With `optimizer="adam"` (the default for eight of the nine parametric
calibrators, and automatically selected by `TemperatureScaling` when
`patience`/`lr_patience` is passed without an explicit `optimizer`), every
parametric calibrator can stop on a
held-out validation set instead of running a fixed number of iterations. This is
the recipe used in the paper (Adam, early stopping on the validation NLL,
learning rate decayed on plateaus):

```python
from fiducio import ClassConditionalMatrixScaling

calibrator = ClassConditionalMatrixScaling(
    max_iter=2000,  # upper bound
    patience=20,  # stop after 20 steps without validation-NLL improvement
    min_delta=0.0,  # minimum decrease that counts as an improvement
    lr_patience=10,  # optional: decay the learning rate on plateaus ...
    lr_factor=0.1,  # ... by this factor
)
calibrator.fit(
    cal_logits,
    cal_labels,
    val_predictions=val_logits,
    val_targets=val_labels,
    val_mask=None,
)
```

This reproduces only the Adam + validation-NLL early-stopping recipe; the paper's
case batching, class weighting, schedules, clipping and hyperparameter search are
not part of the library (see the
[implementation guide](https://github.com/fiducio-ai/Fiducio/blob/main/reproducibility/README.md)).

- The monitored quantity is the plain cross-entropy (NLL) on the validation set,
  without regularization, evaluated after every Adam step. The iterate with the
  best validation NLL is restored.
- Either `patience` or `lr_patience` enables monitoring and then requires
  `val_predictions` and `val_targets` in `fit`; passing validation data without
  either setting is an error. `optimizer="lbfgs"` cannot be combined with early
  stopping.
- The validation set must be disjoint from the calibration set; choose
  hyperparameters and the final test evaluation on data used by neither.
- For the class-conditional calibrators the validation NLL is computed over all
  voxels (joint experts), or per expert on its own routed validation voxels
  (`independent_experts=True`; an expert that receives none runs to `max_iter`).
- The current settings, including those assigned after construction, are stored
  by `get_config` and `save`. Changing them affects the next fit, not the already
  learned probabilities.

The default `max_iter` is a short fixed budget and can underfit expressive
calibrators (for example CDC, CMSap and CMSop with Adam's default `lr=0.01`);
combine a larger `max_iter` with `patience` for those.

## Calibrated probabilities vs logits

`transform` (and its alias `predict_proba`) return calibrated **probabilities**.
If you need the calibrated **logits** instead — for example to feed another loss
— use `decision_function`, which returns pre-softmax scores of the same shape;
`softmax(decision_function(x), dim=1)` equals `transform(x)`. Both run under
`torch.no_grad()` and never build an autograd graph. `decision_function` does not
accept a mask (a logit of 0 is meaningful), so argmax over its output at masked
voxels is meaningless; use `transform` when masks matter.

## Memory and large volumes

For large 3D datasets that do not fit in memory at once, use
`Calibrator.fit_loader(model, loader, max_voxels=..., strategy="stratified")`
(built on `collect_voxel_sample`), which streams batches under `torch.no_grad()`
and retains at most `max_voxels` valid voxels on CPU via bounded online
priority-reservoir sampling (`"stratified"` or `"uniform"`). Direct `fit(...)`
still holds predictions and **all valid voxels** in memory, and isotonic fitting
additionally sorts the retained valid scores. A class-stratified or foreground-balanced
sample changes the target voxel population and may not calibrate complete
volumes; record the strategy and seed with the checkpoint. `transform` maps
large inputs in chunks; `BinaryIsotonicCalibration` still maps the whole input,
so apply it one case at a time when inference memory is limited.

## Behaviour before `fit`

Calling `transform` before `fit` raises `NotFittedError`. After fitting, passing
predictions with a different number of classes than seen at fit time raises a
`ValueError`.

## Integrating with U-Net, nnU-Net and SegFormer

Fiducio is deliberately model-agnostic. The integration is always the same:

1. Run inference with your model to obtain **logits** of shape `(B, C, *spatial)`.
2. Gather the matching **labels** for a calibration split.
3. `fit` a calibrator and `save` it.
4. At deployment, apply `transform` to fresh logits.

For **U-Net** the logits are the network output before softmax. For **nnU-Net**,
standard `nnUNetv2_predict --save_probabilities` exports softmax probabilities
(`input_type="probs"`), while custom heads that expose pre-softmax scores can
use `input_type="logits"`; see the [nnU-Net v2 guide](guides/nnunet.md). For
**MONAI** pipelines, see the [MONAI guide](guides/monai.md). For **SegFormer**
they are the segmentation head logits, upsampled to the label resolution. In
every case Fiducio only sees `(B, C, *spatial)` tensors.

## Validation and numerical behavior

Fitting detaches model outputs from autograd. Invalid labels, probability values
and tensor layouts raise errors; integral floating labels remain accepted.
With a `mask`, values are only checked at valid positions, so masked-out padding
may hold anything (including NaN) and comes out of `transform` as 0. The
sum-to-1 tolerance for probabilities is `1e-3`, widened to twice the machine
epsilon for float16/bfloat16 inputs. A failed refit preserves the complete
previous fitted state. Invalid hyperparameters assigned after construction are
rejected by `fit`, `get_config` and `save` before any file is written.
Non-finite losses or learned parameters raise an error
rather than producing a fitted object.

Adam considers the initial state and every updated state. It restores the true
minimum training/validation loss; `min_delta` controls patience, not which
minimum is saved. ECE/ACE use float64 accumulators and int64 bin counts on the
predictions' device, avoiding drift on large voxel populations. Generic metrics
remain voxel-pooled: these fixes do not reproduce or replace paper experiments.
