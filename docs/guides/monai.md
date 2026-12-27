# Calibrating MONAI segmentation pipelines

Fiducio integrates with MONAI at the tensor boundary: fit a calibrator on a
MONAI `DataLoader` with `fit_loader`, then apply it as a `MapTransform` after
model inference. It is model-agnostic and works for 2D and 3D MONAI networks
that return logits `(B, C, *spatial)`. See [Concepts](../concepts.md) for tensor
and input conventions, [Calibrators](../calibrators.md) for the available
methods and guarantees, [Reliability diagnostics](../diagnostics.md) for the
reliability report, and [Installation](../installation.md) for installing
Fiducio (`fiducio[plots]` adds plotting).

## 1. Stream fit and early stopping on MONAI loaders

MONAI `DataLoader` batches are dictionaries (`{"image": ..., "label": ...}`).
Adapt them to the `(inputs, labels)` tuples expected by Fiducio. If labels are
channel-first `(B, 1, D, H, W)` or `(B, 1, H, W)`, drop the singleton channel
so labels have shape `(B, D, H, W)` or `(B, H, W)`, matching Fiducio's tensor
convention:

```python
import torch

from fiducio import TemperatureScaling


class MonaiBatchAdapter:
    """Yield (image, label) pairs from a MONAI dictionary DataLoader."""

    def __init__(self, loader, image_key="image", label_key="label"):
        self.loader = loader
        self.image_key = image_key
        self.label_key = label_key

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            images = batch[self.image_key]
            labels = batch[self.label_key]
            if labels.ndim == images.ndim and labels.shape[1] == 1:
                labels = labels.squeeze(1)
            yield images, labels


device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

# Calibration and validation cases must be patient- and case-disjoint.
cal_batches = MonaiBatchAdapter(cal_loader)
val_batches = MonaiBatchAdapter(val_loader)

calibrator = TemperatureScaling(
    input_type="logits",  # use "probs" if the model applies softmax internally
    patience=20,
    lr_patience=10,
    device=device,  # v0.7+ defaults to CPU; pass device="cuda" explicitly for GPU
)
calibrator.fit_loader(
    model,
    cal_batches,
    max_voxels=200_000,
    strategy="stratified",
    seed=0,
    inference_device=device,  # run the model forward passes on the GPU
    val_loader=val_batches,  # only when early stopping is configured
    val_max_voxels=100_000,
)
calibrator.save("calibrator.pt")
```

`fit_loader` streams batches through the model under `torch.no_grad()`, keeps
at most `max_voxels` valid voxels on CPU, and never changes `model.training`.
Call `model.eval()` first as above. `TemperatureScaling(patience=..., ...)`
uses Adam for validation-NLL early stopping; without `patience` or `lr_patience`,
`TemperatureScaling()` uses L-BFGS and `val_loader` must be omitted:

```python
calibrator = TemperatureScaling(input_type="logits", device=device)
calibrator.fit_loader(
    model,
    cal_batches,
    max_voxels=200_000,
    inference_device=device,
)
```

For MONAI `UNet(..., softmax=True)` or a network that already applies softmax,
fit and apply with `input_type="probs"`; otherwise keep the default
`input_type="logits"`. Never fit with one input type and transform with the
other.

## 2. Apply the calibrator in a MONAI `Compose`

`ApplyFiducioCalibratord` loads a saved calibrator and runs in post-processing.
It handles single-volume tensors `(C, *spatial)` by adding and removing the
batch dimension, and leaves all other dictionary keys untouched:

```python
import numpy as np
import torch
from monai.transforms import MapTransform

from fiducio import load_calibrator


class ApplyFiducioCalibratord(MapTransform):
    """Apply a Fiducio calibrator to a single-volume or batched tensor."""

    def __init__(
        self,
        keys,
        calibrator=None,
        *,
        calibrator_path=None,
        map_location="cpu",
        batched=False,
        allow_missing_keys=False,
    ):
        super().__init__(keys, allow_missing_keys)
        if calibrator is None:
            if calibrator_path is None:
                raise ValueError("pass calibrator or calibrator_path")
            calibrator = load_calibrator(calibrator_path, map_location=map_location)
        elif calibrator_path is not None:
            raise ValueError("pass only one of calibrator or calibrator_path")
        self.calibrator = calibrator
        self.batched = bool(batched)
        self.name = "ApplyFiducioCalibratord"

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            value = d[key]
            is_numpy = isinstance(value, np.ndarray)
            tensor = torch.as_tensor(value)
            if self.batched:
                if tensor.ndim < 3:
                    raise ValueError(
                        f"{key}: batched tensor must have shape (B, C, *spatial), got {tensor.shape}"
                    )
                output = self.calibrator.transform(tensor)
            else:
                if tensor.ndim < 2:
                    raise ValueError(
                        f"{key}: single tensor must have shape (C, *spatial), got {tensor.shape}"
                    )
                output = self.calibrator.transform(tensor.unsqueeze(0)).squeeze(0)
            d[key] = output.detach().cpu().numpy() if is_numpy else output
        return d
```

Use `batched=False` for a single volume `(C, D, H, W)` or `(C, H, W)` such as
the output of `SlidingWindowInferer` after squeezing the batch, and
`batched=True` for `(B, C, *spatial)`. If the calibrator was fitted on logits,
apply it directly to logits; the transform returns calibrated probabilities.
If it was fitted on probabilities, softmax the model output first (for example
with `Activationsd(keys="pred", softmax=True)`) and then apply the transform.
Load on the inference device with `map_location=device` when running on CUDA:

```python
from monai.inferers import SlidingWindowInferer
from monai.transforms import Compose

calibrator = load_calibrator("calibrator.pt", map_location=device)  # defaults to CPU
post = Compose([ApplyFiducioCalibratord(keys="pred", calibrator=calibrator)])

inferer = SlidingWindowInferer(roi_size=(96, 96, 96), sw_batch_size=4, overlap=0.5)
with torch.no_grad():
    logits = inferer(inputs.to(device), model)  # (B, C, *spatial)

result = post({"pred": logits.squeeze(0)})  # single volume (C, *spatial)
calibrated_probs = result["pred"].cpu().numpy()
```

Append `AsDiscreted(keys="pred", argmax=True)` if you want discrete class
labels instead of probabilities (or write them to a separate key via
`CopyItemsd` to keep both). If your pipeline keeps the batch dimension, pass
`batched=True` instead and skip the `squeeze(0)`. Converting to NumPy preserves
the input container type: a NumPy input returns NumPy, and a tensor input
returns a tensor.

## 3. Diagnose and audit on held-out MONAI volumes

Evaluate on held-out validation or test cases that were not used for fitting or
selection. `diagnose` streams over the model and adapter loader, so use it on
the validation split before setting the calibrator's hyperparameters; see
[Reliability diagnostics](../diagnostics.md) for the report fields:

```python
from fiducio import diagnose

report = diagnose(
    model,
    val_batches,
    input_type="logits",  # or "probs" for a softmax-output MONAI network
    ignore_index=-100,  # match the label encoding your transforms produce
    background_class=0,  # exclude class 0 from per-image mean Dice
    class_names=["background", "lesion", "edge"],
    device=device,
)
print(report)
```

`segmentation_audit` compares uncalibrated and calibrated probabilities on
spatial tensors and reports ECE, BA-ECE, NLL, Brier, Dice and argmax flip rate.
Run it on a held-out volume with the same `ignore_index` and `background_class`:

```python
import torch.nn.functional as F

from fiducio import segmentation_audit

# inputs: (B, C_in, *spatial); labels: (B, 1, *spatial) or (B, *spatial)
model.eval()
with torch.no_grad():
    logits = model(inputs.to(device))  # (B, C, *spatial)
    raw_probs = F.softmax(logits, dim=1)
    calibrated_probs = calibrator.transform(logits)

labels = labels.to(device)
if labels.ndim == raw_probs.ndim and labels.shape[1] == 1:
    labels = labels.squeeze(1)
audit = segmentation_audit(
    raw_probs,
    calibrated_probs,
    labels,
    ignore_index=-100,
    background_class=0,
    class_names=["background", "lesion", "edge"],
)
print(audit.summary())
print(audit.flip_rate, audit.dice_before, audit.dice_after)
```

Call `model.eval()` and wrap inference in `torch.no_grad()` so MONAI dropout,
batch norm and sliding-window inference behave in evaluation mode. If your
pipeline applies softmax inside the model (`UNet(..., softmax=True)`), fit with
`input_type="probs"` and pass the model's probabilities directly instead of
calling `F.softmax` again. `background_class=0` excludes the background from
the reported mean Dice while still listing it in the per-class table; pass
your background class index, or `None` to include all classes in the mean
Dice. `flip_rate` is the fraction of valid
voxels whose argmax changed; `CMSap` and `CMSop` (or `TemperatureScaling`)
should give `0.0` on a held-out test set, up to floating-point ties.

For a runnable end-to-end 2D example without MONAI or downloads, see
[`examples/compare_and_audit.py`](https://github.com/fiducio-ai/Fiducio/blob/main/examples/compare_and_audit.py).
The [SegFormer Colab quickstart](https://colab.research.google.com/github/fiducio-ai/Fiducio/blob/main/notebooks/quickstart_segformer_colab.ipynb)
demonstrates calibration, comparison, audit and spatial plots with a pretrained
model.
