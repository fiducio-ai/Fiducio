# Calibrating nnU-Net v2 predictions

nnU-Net v2 can save per-case softmax probabilities with
`nnUNetv2_predict --save_probabilities`. Fiducio calibrates those saved maps
without retraining or importing nnU-Net. The shared concepts are in
[Concepts](../concepts.md), the calibrator API in [Calibrators](../calibrators.md),
the reliability report in [Reliability diagnostics](../diagnostics.md), and the
install instructions in [Installation](../installation.md).

This guide uses the v0.8.0 APIs: `collect_voxel_sample` for bounded-memory
voxel sampling, `compare_calibrators` for validation-based selection, and
`segmentation_audit` for before/after Dice, ECE and boundary-aware ECE.

## 1. Keep calibration, validation and test patients disjoint

The split that matters is **patient-level**. Slices, patches or cases from the
same patient must stay in one split. For a deployed fold, cases in the fold's
training split are not held out and must not be used for fitting or reporting
the calibrator. Use three disjoint groups:

| Split | Used for | Rules |
| --- | --- | --- |
| calibration | fitting calibrators | patient-disjoint from model training, validation and test |
| validation | `compare_calibrators`, early stopping | patient-disjoint from calibration and test |
| test | final reported metrics only | never used for fitting or selection |

Build the lists from a manifest keyed by patient ID and assert the split is
disjoint before loading any arrays:

```python
from pathlib import Path

# Each entry: (case_id, patient_id, probabilities.npz, labels.nii.gz)
# Build these from your dataset manifest, not by splitting volume slices.
cal_pairs: list[tuple[str, str, str, str]] = []  # populate from your manifest
val_pairs: list[tuple[str, str, str, str]] = []  # populate from your manifest
test_pairs: list[tuple[str, str, str, str]] = []  # populate from your manifest

cal_patients = {patient for _, patient, _, _ in cal_pairs}
val_patients = {patient for _, patient, _, _ in val_pairs}
test_patients = {patient for _, patient, _, _ in test_pairs}
assert cal_patients.isdisjoint(val_patients)
assert cal_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)
```

With nnU-Net's 5-fold cross-validation, a fold's `val.txt` cases are held out
from that fold's training. Divide held-out patients among calibration,
validation and test, or use an external test cohort. Do not fit on cases the
model was trained on, and do not select or early-stop a calibrator on the test
split.

## 2. Read `--save_probabilities` outputs

Run prediction with probability export enabled, for example:

```bash
nnUNetv2_predict -i imagesTs -o predictions -d DATASET_ID -c 3d_fullres -f 0 \
    --save_probabilities
```

This writes one `.npz` per case with a `"probabilities"` array of shape
`(C, D, H, W)` for 3D or `(C, H, W)` for 2D. The array is already softmax
output, so every voxel sums to 1 over the class axis and Fiducio must be called
with `input_type="probs"`. Check that the key and shape are present rather than
assuming a fork's file layout:

```python
import numpy as np
import torch


def load_probabilities(path):
    with np.load(path) as npz:
        if "probabilities" not in npz:
            raise KeyError(f"{path}: expected a 'probabilities' array, got {list(npz.files)}")
        probabilities = np.asarray(npz["probabilities"], dtype=np.float32)
    if probabilities.ndim not in (3, 4):
        raise ValueError(f"{path}: expected (C, H, W) or (C, D, H, W), got {probabilities.shape}")
    return torch.from_numpy(probabilities)  # (C, D, H, W) or (C, H, W)
```

Match the labels to the probability grid before calibrating. nnU-Net reads and
writes NIfTI through SimpleITK in `(Z, Y, X)` array order; if labels are loaded
with nibabel's `(X, Y, Z)` order, verify the affine and transpose explicitly.
Never rely on a blind transpose, and assert the full spatial shapes agree:

```python
def load_labels(path, spatial_shape):
    import SimpleITK as sitk

    labels = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.int64)
    if labels.shape != tuple(spatial_shape):
        raise ValueError(
            f"{path}: label shape {labels.shape} does not match probability spatial shape "
            f"{tuple(spatial_shape)}; reorient the label to the probability grid"
        )
    return torch.from_numpy(labels)  # (D, H, W) or (H, W)
```

If `--save_probabilities` was produced in a cropped or preprocessed grid rather
than the original image geometry, resample the labels to that same grid. For a
single case, Fiducio's batch-first layout is obtained with `unsqueeze(0)`:

```python
probs = load_probabilities(cal_pairs[0][2])  # (C, D, H, W) or (C, H, W)
labels = load_labels(cal_pairs[0][3], probs.shape[1:])

batch_probs = probs.unsqueeze(0)  # (1, C, D, H, W) or (1, C, H, W)
batch_labels = labels.unsqueeze(0)  # (1, D, H, W) or (1, H, W)
```

Pass the same `ignore_index` value your labels use for unlabelled voxels
(default `-100`; e.g. `255` if you encoded ignore as 255). nnU-Net labels
normally use background class `0`; pass `background_class=0` below if that is
the background in your dataset, or the correct index otherwise.

## 3. Stream large volumes with `collect_voxel_sample`

A folded 3D case can hold millions of voxels per class channel, and a full
calibration split can exceed RAM. `fiducio.collect_voxel_sample` streams model
outputs and keeps at most `max_voxels` valid voxels (`O(max_voxels * C)` memory),
stored on CPU in `float32`. Wrap the `.npz` reader in a `Dataset` and use an
identity model; `DataLoader` must use `batch_size=1` when cases have different
spatial shapes:

```python
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from fiducio import collect_voxel_sample


class NpzProbabilityDataset(Dataset):
    """One case per item: probabilities (C, *spatial) and labels (*spatial)."""

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        _, _, probabilities_path, labels_path = self.pairs[index]
        probabilities = load_probabilities(probabilities_path)
        labels = load_labels(labels_path, probabilities.shape[1:])
        return probabilities, labels


def make_loader(pairs):
    # A fixed order keeps the streamed sample reproducible across repeated passes.
    return DataLoader(NpzProbabilityDataset(pairs), batch_size=1)


identity = nn.Identity()
cal_loader = make_loader(cal_pairs)
val_loader = make_loader(val_pairs)

cal_sample = collect_voxel_sample(
    identity,
    cal_loader,
    max_voxels=200_000,
    strategy="stratified",
    seed=0,
    device="cpu",  # pass device="cuda" explicitly for GPU inference
    input_type="probs",
    ignore_index=-100,
)
val_sample = collect_voxel_sample(
    identity,
    val_loader,
    max_voxels=200_000,
    strategy="stratified",
    seed=1,
    device="cpu",
    input_type="probs",
    ignore_index=-100,
)

print(cal_sample.n_images, cal_sample.n_seen)
print(cal_sample.predictions.shape, cal_sample.targets.shape)  # (N, C), (N,)
```

`collect_voxel_sample` validates probabilities, drops `ignore_index` voxels,
and returns `.predictions`, `.targets`, `.n_seen` and `.n_images`.
`strategy="stratified"` preserves rare classes with per-class quotas;
`strategy="uniform"` samples uniformly. The seed and `max_voxels` make the
sample reproducible, but record them with the calibrated model.

Only one case's full arrays are loaded at a time; peak memory is one case plus
the bounded sample, not the whole split. If a single case is itself too large,
sample its voxels before calibrating or calibrate on a region-of-interest mask,
and keep the sampling policy identical across runs.

## 4. Diagnose, compare and audit

`fiducio.diagnose` accepts a model and loader and accumulates per-image
statistics, so it can stream over the same 3D cases without materialising the
calibration split. It needs spatial tensors, which the identity-model loader
already provides:

```python
from fiducio import compare_calibrators, diagnose

report = diagnose(
    identity,
    cal_loader,
    input_type="probs",
    ignore_index=-100,
    background_class=0,  # class 0 is background in this dataset
    device="cpu",  # pass "cuda" explicitly for GPU batches
)
print(report)
```

See [Reliability diagnostics](../diagnostics.md) for how to read the report.
Some diagnostics warnings depend on the dataset size; adjust `min_images` and
the rare-class thresholds to your cohort.

Compare candidates on the calibration split and select using the disjoint
validation sample. Because `VoxelSample` is a voxel table (not spatial),
`compare_calibrators` reports spatial metrics such as BA-ECE as `n/a`; use
`segmentation_audit` on full volumes below for boundary-aware evaluation.

```python
comparison = compare_calibrators(
    cal_sample.predictions,
    cal_sample.targets,
    val_predictions=val_sample.predictions,
    val_targets=val_sample.targets,
    input_type="probs",
    ignore_index=-100,
    background_class=0,
    device="cpu",
    rank_by="nll",
    require_argmax_preserving=False,
)
print(comparison.summary())
print("selected:", comparison.best_name)
```

`compare_calibrators` fits the candidate suite with `input_type="probs"`,
evaluates each on the validation sample, and ranks by validation NLL. The
selected calibrator is `comparison.best` (also available as
`comparison.fitted[comparison.best_name]`). For the v0.8.0 selection API,
validation is also used for early stopping when a calibrator has `patience` or
`lr_patience`; the test split stays untouched until final reporting. With a
large `max_voxels` and several candidate methods, fitting can take minutes on
CPU; lower `max_voxels` or pass a custom `calibrators={name: instance}` mapping
with shorter `max_iter` budgets when iterating.

To audit the effect on a held-out test case, load its probabilities and labels,
apply the chosen calibrator, and compare the probability maps. `transform`
returns probabilities, and `segmentation_audit` expects probabilities for both
arguments (spatial shape `(B, C, *spatial)` for 2D or 3D):

```python
from fiducio import segmentation_audit

test_probs = load_probabilities(test_pairs[0][2]).unsqueeze(0)  # (1, C, *spatial)
test_labels = load_labels(test_pairs[0][3], test_probs.shape[2:]).unsqueeze(0)
calibrated_test_probs = comparison.best.transform(test_probs)

audit = segmentation_audit(
    test_probs,
    calibrated_test_probs,
    test_labels,
    ignore_index=-100,
    background_class=0,
    class_names=["background", "tumour", "oedema"],  # replace with one name per class
)
print(audit.summary())
print(audit.flip_rate, audit.dice_before, audit.dice_after)
print(audit.ba_ece_before, audit.ba_ece_after)
```

`segmentation_audit` reports `ece_before`/`ece_after`,
`ba_ece_before`/`ba_ece_after` (boundary-aware ECE), NLL, Brier, pooled Dice,
`flip_rate`, and `.to_dict()` for logging. It computes boundary bands from the
ground-truth labels by default (`boundary_source="targets"`, `dilation=1`,
`connectivity="full"`). Evaluate every test case, or loop over cases and
average the audit fields; `flip_rate == 0.0` for a preserving calibrator means
the argmax segmentation and Dice are unchanged on that case. `background_class=0`
excludes background from the mean Dice while still showing it per class; pass
your background class index, or `None` to include all classes in the mean
Dice.

## 5. Save, reload and apply to new cases

Fit the selected calibrator on the streaming calibration loader, save it, and
apply the reloaded object to new cases. `save` writes a self-contained checkpoint;
`load_calibrator` loads it on CPU by default, so pass `map_location="cuda"` if
inference runs on a GPU:

```python
from fiducio import TemperatureScaling, load_calibrator

# Earlier stopping on val_loader requires patience/lr_patience; without them
# TemperatureScaling() uses L-BFGS. Use the same input_type for fit and inference.
calibrator = TemperatureScaling(
    input_type="probs",
    device="cpu",  # pass "cuda" explicitly for a GPU fit
)
calibrator.fit_loader(
    identity,
    cal_loader,
    max_voxels=200_000,
    strategy="stratified",
    seed=0,
    inference_device="cpu",
)
calibrator.save("calibrator.pt")

deployed = load_calibrator("calibrator.pt")  # CPU by default
new_probs = load_probabilities("new_case.npz").unsqueeze(0)
calibrated_probs = deployed.transform(new_probs)  # (1, C, *spatial), probabilities
```

If you want validation-NLL early stopping instead, configure it on the
calibrator (for example `TemperatureScaling(patience=20, lr_patience=10, ...)`)
and pass the disjoint `val_loader=val_loader` to `fit_loader`. `TemperatureScaling`
then resolves its optimizer to `"adam"` automatically when no explicit `optimizer`
is passed; `L-BFGS` cannot use early stopping. A fitted calibrator can also be applied through
`fiducio.segmentation_audit` on each new test case before writing post-processed
predictions.

## 6. Probabilities versus raw logits

nnU-Net's `--save_probabilities` stores softmax probabilities, not raw logits.
That has two practical consequences:

- Fiducio fits with `input_type="probs"`; internally logit-space calibrators
  map `log(p)`. Very small probabilities may have underflowed or rounded to
  zero in the saved file, especially if exported in `float16`. Cast to `float32`
  and keep probabilities from the same export format at fit and inference.
- Translation-invariant calibrators (`TS`, `ETS`, `MSc`, `DC`, `CDC`, `CMSap`,
  `CMSop`) are
  invariant to adding a constant to every class logit. Once nnU-Net has applied
  softmax, the per-voxel logit shift is already unobservable: `input_type="probs"`
  works on `log(p)`, and a shift added before softmax produces identical
  probabilities. This is not the same as having the original logits; if your
  nnU-Net export or custom head gives you raw logits, fit with
  `input_type="logits"` and apply the calibrator to logits at inference, never
  mixing `"logits"` and `"probs"` between fit and `transform`.

In both cases measure NLL, ECE, BA-ECE and Dice on the disjoint test split; a
probability-space calibration is not automatically equivalent to a logit-space
fit, especially when the saved probabilities are quantised. For the shared
input convention, see [Concepts](../concepts.md#logits-versus-probabilities).

A runnable end-to-end example on synthetic 2D data is in
[`examples/compare_and_audit.py`](https://github.com/fiducio-ai/Fiducio/blob/main/examples/compare_and_audit.py);
the SegFormer [Colab quickstart](https://colab.research.google.com/github/fiducio-ai/Fiducio/blob/main/notebooks/quickstart_segformer_colab.ipynb)
shows the same selection and audit workflow with a pretrained model.
