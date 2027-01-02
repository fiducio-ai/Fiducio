"""Tensor validation, conversion and (un)flattening helpers.

Fiducio uses a single, explicit tensor convention so that the same calibration
math works for 2D, 3D and general n-D segmentation:

* **predictions** are channel-first with the class axis at dimension 1:
  ``(B, C, *spatial)`` (e.g. ``(B, C, H, W)`` in 2D, ``(B, C, D, H, W)`` in 3D).
  A plain ``(N, C)`` tensor (no spatial axes) is also accepted.
* **targets** are integer class indices ``(B, *spatial)`` or floating class
  distributions ``(B, C, *spatial)`` (including mean human responses).
* **mask**, when given, is a boolean tensor of shape ``(B, *spatial)`` where
  ``True`` marks valid positions.

The class axis is *always* dimension 1. Fiducio never tries to guess it.
"""

from __future__ import annotations

import math
import numbers
import operator

import numpy as np
import torch

ArrayLike = torch.Tensor | np.ndarray

DEFAULT_IGNORE_INDEX = -100
_PROB_SUM_ATOL = 1e-3


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve a device specification to a concrete :class:`torch.device`.

    ``None`` selects CPU, avoiding silent host-to-GPU transfers when callers pass
    CPU tensors on a machine with a GPU. Pass ``"cuda"`` explicitly to use a GPU.
    """
    if device is None:
        return torch.device("cpu")
    return torch.device(device)


def to_tensor(
    x: ArrayLike,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Convert array-like input to a tensor without unnecessary copies.

    Read-only NumPy arrays are copied first: ``torch.from_numpy`` warns on
    non-writeable buffers, which is fatal under the project's
    warnings-as-errors test configuration. Arrays with negative strides are
    copied too, since ``torch.from_numpy`` cannot view them. Complex inputs are
    rejected rather than silently cast to real.
    """
    if isinstance(x, np.ndarray):
        if not x.flags.writeable or any(stride < 0 for stride in x.strides):
            x = x.copy()
        tensor = torch.from_numpy(x)
    elif torch.is_tensor(x):
        tensor = x
    else:
        raise TypeError(f"Expected a torch.Tensor or numpy.ndarray, got {type(x)!r}")
    if tensor.is_complex():
        raise TypeError(f"complex tensors are not supported; got dtype {tensor.dtype}")
    if dtype is not None or device is not None:
        tensor = tensor.to(dtype=dtype, device=device)
    return tensor


def safe_log(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Numerically stable log of probabilities.

    Values are floored at ``eps`` (``1e-12``): a zero probability maps to
    ``log(1e-12) ~ -27.63``, so the NLL is capped at ~27.63 instead of
    ``inf`` and probability-space calibrators map ``p = 0`` to a small non-zero
    probability.
    """
    if probs.dtype in (torch.float16, torch.bfloat16):
        # 1e-12 is subnormal (fp16) or rounds to zero (bf16): clamp in float32
        # so the documented floor survives, then cast back.
        return torch.log(probs.float().clamp_min(eps)).to(probs.dtype)
    return torch.log(probs.clamp_min(eps))


def validate_ignore_index(ignore_index: object) -> int:
    """Validate a hard-label ``ignore_index`` as an int64-representable integer."""
    if isinstance(ignore_index, (bool, np.bool_)) or not isinstance(ignore_index, numbers.Integral):
        raise TypeError(f"ignore_index must be an int, got {ignore_index!r}")
    value = int(ignore_index)
    if not -(1 << 63) <= value <= (1 << 63) - 1:
        raise ValueError("ignore_index must be representable as int64")
    return value


def positive_finite(value: float, name: str, *, allow_zero: bool = False) -> float:
    """Validate a scalar hyperparameter before constructing tensors."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not a bool")
    if not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number")
    domain = "non-negative" if allow_zero else "positive"
    if isinstance(value, numbers.Integral):
        if value < 0 if allow_zero else value <= 0:
            raise ValueError(f"{name} must be finite and {domain}")
        try:
            return float(value)
        except OverflowError:
            raise ValueError(f"{name} must be finite and {domain}") from None
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite and {domain}") from None
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {domain}")
    return value


def inverse_softplus(value: float, device: torch.device) -> torch.Tensor:
    """Stable inverse for a positive, float32-representable softplus value."""
    value = positive_finite(value, "initial value")
    v = torch.tensor(value, dtype=torch.float32, device=device)
    if not torch.isfinite(v) or v <= 0:
        raise ValueError("initial value must be positive and representable in float32")
    return v + torch.log(-torch.expm1(-v))


def integer_targets(targets: ArrayLike, *, device: torch.device) -> torch.Tensor:
    """Reject fractional/non-finite labels before converting to int64."""
    y = to_tensor(targets, device=device)
    if not torch.isfinite(y).all():
        raise ValueError("targets must contain finite integer labels")
    if y.is_floating_point() and (
        not torch.equal(y, y.trunc()) or (y >= 2**63).any() or (y < -(2**63)).any()
    ):
        raise ValueError("targets must contain integer labels representable in int64")
    converted = y.long()
    # uint64 is the only integer dtype whose range exceeds int64; values above
    # 2**63 - 1 wrap to negative labels (possibly onto ignore_index).
    if y.dtype == torch.uint64 and bool((converted < 0).any()):
        raise ValueError("targets must contain integer labels representable in int64")
    return converted


def prepare_targets(predictions: torch.Tensor, targets: ArrayLike) -> torch.Tensor:
    """Preserve class distributions; convert spatial labels only after checking integers."""
    y = to_tensor(targets, device=predictions.device).detach()
    if y.shape == predictions.shape:
        if not y.is_floating_point():
            raise ValueError("soft targets must be floating class distributions")
        return y
    return integer_targets(y, device=predictions.device)


def mean_human_response(
    annotations: ArrayLike, *, num_classes: int, ignore_index: int = DEFAULT_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return empirical class proportions and an annotated-voxel mask.

    ``annotations`` has shape ``(B, R, *spatial)`` with rater axis 1.
    Missing votes equal ``ignore_index``. Unannotated voxels have zero mass;
    pass the returned mask to ``fit`` and metrics. Each valid voxel receives
    equal weight, regardless of how many available raters it has.
    """
    try:
        classes = -1 if isinstance(num_classes, bool) else operator.index(num_classes)
    except TypeError:
        classes = -1
    if classes < 2:
        raise ValueError("num_classes must be an integer >= 2")
    ignore_index = validate_ignore_index(ignore_index)
    a = to_tensor(annotations).detach()
    if a.ndim < 2:
        raise ValueError("annotations must have shape (B, R, *spatial)")
    a = integer_targets(a, device=a.device)
    present = a != ignore_index
    if bool(((a < 0) | (a >= classes))[present].any()):
        raise ValueError(f"annotation labels must lie in [0, {classes - 1}]")
    counts = present.sum(dim=1)
    # Accumulate class by class: a single stack would hold C full int64
    # volumes at once, which dominates peak memory on real segmentation volumes.
    proportions = torch.zeros(
        (a.shape[0], classes, *a.shape[2:]), dtype=torch.float32, device=a.device
    )
    for c in range(classes):
        proportions[:, c] = ((a == c) & present).sum(dim=1)
    proportions /= counts.clamp_min(1).unsqueeze(1)
    return proportions, counts > 0


def _valid_label_positions(
    targets: torch.Tensor, mask: torch.Tensor | None, ignore_index: int
) -> torch.Tensor:
    """Positions with a real label and, when given, a ``True`` mask value."""
    ignore_index = validate_ignore_index(ignore_index)
    valid = targets != ignore_index
    if mask is not None:
        valid = valid & mask.to(torch.bool)
    return valid


def validation_positions(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
    ignore_index: int,
) -> torch.Tensor | None:
    """Return the positions whose predictions must be validated.

    Soft targets (same shape as ``predictions``) are selected by ``mask`` only.
    Hard labels additionally drop positions equal to ``ignore_index``.
    """
    if targets.shape == predictions.shape:
        return mask
    expected = (predictions.shape[0], *predictions.shape[2:])
    # Malformed targets or masks are reported by validate_predictions /
    # validate_targets with their established messages; do not broadcast here.
    if tuple(targets.shape) != expected:
        return mask
    if mask is not None and (not torch.is_tensor(mask) or tuple(mask.shape) != expected):
        return mask
    return _valid_label_positions(targets, mask, ignore_index)


def validate_mask(predictions: torch.Tensor, mask: torch.Tensor | None) -> None:
    """Require the exact spatial layout, never implicit broadcasting."""
    expected = (predictions.shape[0], *predictions.shape[2:])
    if mask is not None and not torch.is_tensor(mask):
        raise TypeError(f"mask must be a torch.Tensor or None, got {type(mask)!r}")
    if mask is not None and tuple(mask.shape) != expected:
        raise ValueError(f"mask must have shape {expected}; got {tuple(mask.shape)}")


def validate_predictions(
    predictions: torch.Tensor,
    *,
    input_type: str,
    expected_num_classes: int | None = None,
    mask: torch.Tensor | None = None,
    context: str = "calibrator",
) -> int:
    """Validate a predictions tensor and return the number of classes.

    When ``mask`` is given, values are only checked at valid (``True``)
    positions, so masked-out padding may hold anything, including NaN. Callers
    that have hard labels should pass :func:`validation_positions` so that
    ``ignore_index`` voxels are skipped too. For
    ``input_type="probs"`` the sum-to-1 tolerance is ``1e-3``, widened for
    half-precision inputs to cover their rounding error.

    ``context`` tailors the advice given when values fall outside ``[0, 1]``:
    calibrators accept ``input_type="logits"``, metrics always take
    probabilities, and soft targets have no ``input_type`` argument to adjust.

    Raises
    ------
    TypeError, ValueError
        If the tensor is malformed for the declared ``input_type``.
    """
    if not torch.is_tensor(predictions):
        raise TypeError("predictions must be a torch.Tensor")
    if not isinstance(input_type, str) or input_type not in {"logits", "probs"}:
        raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}")
    if predictions.ndim < 2:
        raise ValueError(
            "predictions must have shape (B, C, *spatial) with the class axis at "
            f"dimension 1; got a {predictions.ndim}-D tensor"
        )
    num_classes = int(predictions.shape[1])
    if num_classes < 2:
        raise ValueError(
            "the class axis (dimension 1) must contain at least 2 classes; "
            f"got C={num_classes}. Binary segmentation should be provided as 2 channels."
        )
    if expected_num_classes is not None and num_classes != expected_num_classes:
        raise ValueError(
            f"this calibrator was fitted for C={expected_num_classes} classes, "
            f"but received C={num_classes}"
        )
    validate_mask(predictions, mask)
    valid = None if mask is None else mask.to(torch.bool)

    def at_valid(per_voxel: torch.Tensor) -> torch.Tensor:
        # Reduce over the class axis first, so masks never copy (N, C) rows.
        return per_voxel if valid is None else per_voxel[valid]

    acc = torch.float64 if predictions.dtype == torch.float64 else torch.float32
    sums = at_valid(predictions.sum(dim=1, dtype=acc))
    # A finite per-voxel sum proves that voxel finite; on overflow the exact
    # check decides.
    if (
        not torch.isfinite(sums).all()
        and not at_valid(torch.isfinite(predictions).all(dim=1)).all()
    ):
        if context == "targets":
            raise ValueError("targets contain non-finite values (nan/inf)")
        raise ValueError("predictions contain non-finite values (nan/inf)")
    if not sums.numel():
        return num_classes
    # ``.item()`` rather than ``float(...)``: the latter warns on tensors that
    # still require grad, which is fatal under warnings-as-errors.
    lo = at_valid(predictions.amin(dim=1)).min().item()
    hi = at_valid(predictions.amax(dim=1)).max().item()
    if predictions.dtype == torch.float64 and max(-lo, hi) > torch.finfo(torch.float32).max:
        # Calibrators compute in float32, where these values would overflow.
        raise ValueError("predictions exceed the float32 range")
    if input_type == "probs":
        if lo < 0.0 or hi > 1.0:
            if context == "metrics":
                raise ValueError(
                    "values fall outside [0, 1]; metrics take probabilities, so "
                    "apply torch.softmax(logits, dim=1) first"
                )
            if context == "targets":
                raise ValueError("soft targets must lie in [0, 1] along the class axis")
            raise ValueError(
                "input_type='probs' but values fall outside [0, 1]; "
                "pass input_type='logits' for unnormalised scores"
            )
        atol = max(
            _PROB_SUM_ATOL,
            2
            * (torch.finfo(predictions.dtype).eps if predictions.dtype.is_floating_point else 0.0),
        )
        if sums.sub_(1.0).abs_().max().item() > atol:
            if context == "targets":
                raise ValueError("soft targets must sum to 1 along the class axis (dimension 1)")
            raise ValueError(
                "input_type='probs' but probabilities do not sum to 1 along the "
                "class axis (dimension 1)"
            )
    return num_classes


def validate_targets(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    num_classes: int,
    ignore_index: int,
) -> None:
    """Validate hard labels or soft class distributions against predictions."""
    ignore_index = validate_ignore_index(ignore_index)
    if not torch.is_tensor(targets):
        raise TypeError("targets must be a torch.Tensor")
    if targets.shape == predictions.shape:
        if not targets.is_floating_point():
            raise ValueError("soft targets must be floating class distributions")
        validate_predictions(targets, input_type="probs", mask=mask, context="targets")
        return
    expected_shape = (predictions.shape[0],) + tuple(predictions.shape[2:])
    if tuple(targets.shape) != expected_shape:
        raise ValueError(
            f"targets must have shape {expected_shape} (predictions without the "
            f"class axis); got {tuple(targets.shape)}"
        )
    validate_mask(predictions, mask)
    # Production paths pass int64 labels already; other dtypes (float, uint64) are
    # converted here so direct callers cannot smuggle fractional or wrapped labels.
    if targets.dtype != torch.int64:
        targets = integer_targets(targets, device=targets.device)
    valid = _valid_label_positions(targets, mask, ignore_index)
    if valid.any():
        valid_labels = targets if valid.all() else targets[valid]
        lo, hi = (int(v) for v in torch.aminmax(valid_labels))
        if lo < 0 or hi >= num_classes:
            raise ValueError(f"valid labels must lie in [0, {num_classes - 1}]; got [{lo}, {hi}]")


def class_last_flatten(z: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Flatten ``(B, C, *spatial)`` to ``(B*prod(spatial), C)``.

    Returns the flattened tensor and the original shape, which
    :func:`restore_class_first` uses to invert the operation.
    """
    original_shape = tuple(z.shape)
    num_classes = original_shape[1]
    flat = z.movedim(1, -1).reshape(-1, num_classes)
    return flat, original_shape


def restore_class_first(flat: torch.Tensor, original_shape: tuple[int, ...]) -> torch.Tensor:
    """Invert :func:`class_last_flatten`."""
    batch = original_shape[0]
    spatial = original_shape[2:]
    num_classes = flat.shape[1]
    reshaped = flat.reshape((batch, *spatial, num_classes))
    return reshaped.movedim(-1, 1)


def flatten_valid(
    z: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return valid ``(N, C)`` rows and labels ``(N,)`` or distributions ``(N,C)``.

    Positions whose label equals ``ignore_index`` or whose mask is ``False`` are
    dropped. Soft targets use only the mask; exact one-hot targets are reduced
    to labels to preserve the hard-label optimizer path.
    """
    flat, _ = class_last_flatten(z)
    if targets.shape == z.shape:
        soft, _ = class_last_flatten(targets)
        if mask is not None:
            valid = mask.reshape(-1).bool()
            flat, soft = flat[valid], soft[valid]
        # Keep exact one-hot targets on the hard-label kernel for reproducible fits.
        if bool(((soft == 0) | (soft == 1)).all()) and bool((soft.sum(1) == 1).all()):
            return flat, soft.argmax(1)
        target_dtype = soft.dtype if z.dtype in (torch.float16, torch.bfloat16) else z.dtype
        return flat, soft.to(dtype=target_dtype)
    targets_flat = targets.reshape(-1)
    valid = _valid_label_positions(
        targets_flat, None if mask is None else mask.reshape(-1), ignore_index
    )
    return flat[valid], targets_flat[valid].long()


def apply_mask_to_probabilities(probs: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Zero out probabilities at masked-out (``False``) positions.

    ``mask`` has shape ``(B, *spatial)`` and is broadcast across the class axis.
    Masked-out voxels are set to 0 across all classes; valid voxels keep a
    proper distribution that sums to 1.
    """
    if mask is None:
        return probs
    validate_mask(probs, mask)
    return probs.masked_fill(~mask.to(torch.bool).unsqueeze(1), 0.0)


def two_channel_from_binary(scores: ArrayLike, *, input_type: str = "logits") -> torch.Tensor:
    """Convert single-channel binary outputs to the two-channel form Fiducio uses.

    Fiducio represents binary segmentation as two channels (``C = 2``). Use this
    helper to convert a single-channel sigmoid output, whose class axis at
    dimension 1 has size 1 (shape ``(B, 1, *spatial)``), into ``(B, 2, *spatial)``.
    Class 1 is the positive class.

    Parameters
    ----------
    scores:
        ``(B, 1, *spatial)`` score for the positive class.
    input_type:
        ``"logits"`` — a sigmoid logit ``z``; returns logits ``[0, z]`` whose
        softmax equals ``[1 - sigmoid(z), sigmoid(z)]``. ``"probs"`` — a
        probability ``p``; returns ``[1 - p, p]``.
    """
    raw = to_tensor(scores)
    if raw.ndim < 2 or raw.shape[1] != 1:
        raise ValueError(
            "scores must have a singleton class axis at dimension 1, i.e. shape "
            f"(B, 1, *spatial); got {tuple(raw.shape)}"
        )
    if input_type == "logits":
        x = raw.to(dtype=torch.float32)
        return torch.cat([torch.zeros_like(x), x], dim=1)
    if input_type == "probs":
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("scores contain non-finite values (nan/inf)")
        if bool((raw < 0.0).any()) or bool((raw > 1.0).any()):
            raise ValueError(
                "input_type='probs' but scores fall outside [0, 1]; "
                "pass input_type='logits' for unnormalised sigmoid logits"
            )
        x = raw.to(dtype=torch.float32)
        return torch.cat([1.0 - x, x], dim=1)
    raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}")
