"""Segmentation-specific evaluation metrics and pre/post-calibration audit.

Provides pure-PyTorch 2D and 3D morphological boundary extraction
(:func:`boundary_mask`), boundary-aware expected calibration error
(:func:`boundary_aware_ece` / :func:`ba_ece`), and a structured before/after
calibration comparison (:func:`segmentation_audit` / :class:`SegmentationAudit`).
"""

from __future__ import annotations

import dataclasses
import math
import numbers
import operator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..utils import to_tensor, validate_predictions
from ..utils.tensors import integer_targets
from .calibration import (
    _binned_curve,
    _brier_validated,
    _case_mean,
    _nll_validated,
    _select,
    _validate_class_index,
    _validate_n_bins,
    _validate_reduction,
    _voxels,
)

__all__ = [
    "SegmentationAudit",
    "ba_ece",
    "boundary_aware_ece",
    "boundary_mask",
    "segmentation_audit",
]


def _validate_dilation(dilation: Any) -> int:
    try:
        value = -1 if isinstance(dilation, (bool, np.bool_)) else operator.index(dilation)
    except TypeError:
        value = -1
    if value < 1:
        raise ValueError("dilation must be an integer >= 1")
    return value


def _validate_connectivity(connectivity: Any) -> str:
    if not isinstance(connectivity, str) or connectivity not in {"full", "axial"}:
        raise ValueError(f"connectivity must be 'full' or 'axial', got {connectivity!r}")
    return connectivity


def _validate_boundary_source(boundary_source: Any) -> str:
    if not isinstance(boundary_source, str) or boundary_source not in {"targets", "union"}:
        raise ValueError(f"boundary_source must be 'targets' or 'union', got {boundary_source!r}")
    return boundary_source


def _validate_ignore_index(ignore_index: Any) -> int:
    if isinstance(ignore_index, (bool, np.bool_)) or not isinstance(ignore_index, numbers.Integral):
        raise TypeError(f"ignore_index must be an int, got {ignore_index!r}")
    return int(ignore_index)


def _validate_background_class(background_class: Any, num_classes: int) -> int | None:
    if background_class is None:
        return None
    if isinstance(background_class, (bool, np.bool_)) or not isinstance(
        background_class, numbers.Integral
    ):
        raise ValueError(f"background_class must be an integer in [0, {num_classes - 1}]")
    value = int(background_class)
    if not 0 <= value < num_classes:
        raise ValueError(f"background_class must lie in [0, {num_classes - 1}]")
    return value


def _validate_class_names(class_names: Any | None, num_classes: int) -> list[str]:
    if class_names is None:
        return [str(c) for c in range(num_classes)]
    if isinstance(class_names, str):
        raise ValueError("class_names must be a sequence of strings, not a single string")
    try:
        names = list(class_names)
    except TypeError as exc:
        raise ValueError("class_names must be a sequence of strings") from exc
    if not all(isinstance(name, str) for name in names):
        raise ValueError("class_names must contain only strings")
    if len(names) != num_classes:
        raise ValueError(
            f"class_names must have one name per class (expected {num_classes}, got {len(names)})"
        )
    if len(set(names)) != num_classes:
        raise ValueError("class_names must contain unique names")
    return names


def _box_max_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    n = x.shape[dim]
    if n <= 1:
        return x
    out = x.clone()
    torch.maximum(out.narrow(dim, 1, n - 1), x.narrow(dim, 0, n - 1), out=out.narrow(dim, 1, n - 1))
    torch.maximum(out.narrow(dim, 0, n - 1), x.narrow(dim, 1, n - 1), out=out.narrow(dim, 0, n - 1))
    return out


def _box_min_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    n = x.shape[dim]
    if n <= 1:
        return x
    out = x.clone()
    torch.minimum(out.narrow(dim, 1, n - 1), x.narrow(dim, 0, n - 1), out=out.narrow(dim, 1, n - 1))
    torch.minimum(out.narrow(dim, 0, n - 1), x.narrow(dim, 1, n - 1), out=out.narrow(dim, 0, n - 1))
    return out


def _valid_transitions(
    labels: torch.Tensor,
    valid: torch.Tensor,
    connectivity: str,
) -> torch.Tensor:
    """Return valid voxels adjacent to a valid voxel with a different label.

    ``labels`` and ``valid`` have shape ``(B, H, W)`` or ``(B, D, H, W)``.
    Masked-out or ignored voxels never create transitions on valid neighbors.
    """
    if not bool(valid.any()):
        return torch.zeros_like(valid)

    if connectivity == "axial":
        boundary = torch.zeros_like(valid)
        for dim in range(1, labels.ndim):
            n = labels.shape[dim]
            if n <= 1:
                continue
            l0 = labels.narrow(dim, 0, n - 1)
            l1 = labels.narrow(dim, 1, n - 1)
            v0 = valid.narrow(dim, 0, n - 1)
            v1 = valid.narrow(dim, 1, n - 1)
            edge = v0 & v1 & (l0 != l1)
            boundary.narrow(dim, 0, n - 1).logical_or_(edge)
            boundary.narrow(dim, 1, n - 1).logical_or_(edge)
        return boundary

    # Full connectivity (3x3 in 2D, 3x3x3 in 3D) via separable 1D min/max.
    # Filling invalid voxels with the global valid min (for max) and global
    # valid max (for min) guarantees invalid voxels never alter the extremum
    # of any valid voxel's neighborhood.
    all_valid = bool(valid.all())
    valid_vals = labels if all_valid else labels[valid]
    v_min, v_max = torch.aminmax(valid_vals)
    if bool(v_min == v_max):
        return torch.zeros_like(valid)
    a_max = labels if all_valid else labels.masked_fill(~valid, v_min)
    a_min = labels if all_valid else labels.masked_fill(~valid, v_max)
    for dim in range(1, labels.ndim):
        a_max = _box_max_1d(a_max, dim)
        a_min = _box_min_1d(a_min, dim)
    return (a_max != a_min) & valid


def _dilate_bool_once(mask: torch.Tensor, connectivity: str) -> torch.Tensor:
    if connectivity == "full":
        out = mask
        for dim in range(1, mask.ndim):
            n = out.shape[dim]
            if n <= 1:
                continue
            nxt = out.clone()
            nxt.narrow(dim, 1, n - 1).logical_or_(out.narrow(dim, 0, n - 1))
            nxt.narrow(dim, 0, n - 1).logical_or_(out.narrow(dim, 1, n - 1))
            out = nxt
        return out

    # Axial dilation is non-separable: accumulate all axial shifts from the same input.
    nxt = mask.clone()
    for dim in range(1, mask.ndim):
        n = mask.shape[dim]
        if n <= 1:
            continue
        nxt.narrow(dim, 1, n - 1).logical_or_(mask.narrow(dim, 0, n - 1))
        nxt.narrow(dim, 0, n - 1).logical_or_(mask.narrow(dim, 1, n - 1))
    return nxt


def _dilate_within_valid(
    transitions: torch.Tensor,
    valid: torch.Tensor,
    dilation: int,
    connectivity: str,
) -> torch.Tensor:
    out = transitions
    if dilation > 1 and bool(out.any()):
        for _ in range(dilation - 1):
            out = _dilate_bool_once(out, connectivity)
        out = out & valid
    return out


def boundary_mask(
    targets: Any,
    *,
    dilation: int = 1,
    connectivity: str = "full",
    mask: Any | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Extract a boolean morphological boundary mask from 2D or 3D targets.

    A voxel belongs to the ``dilation=1`` boundary if it is valid and at least
    one neighbor (under ``connectivity``) is also valid and carries a different
    class label. Masked-out or ``ignore_index`` voxels never create spurious
    boundaries on adjacent valid voxels. When ``dilation > 1``, the
    valid-transition mask is morphologically dilated by ``dilation - 1`` steps
    using the same ``connectivity`` and intersected with the valid region.

    Parameters
    ----------
    targets:
        Integer hard labels of shape ``(B, H, W)`` (2D) or ``(B, D, H, W)``
        (3D), or floating soft class distributions of shape ``(B, C, H, W)``
        or ``(B, C, D, H, W)``. For soft targets, transitions are derived from
        ``targets.argmax(dim=1)``.
    dilation:
        Boundary band width in voxels (integer ``>= 1``, default ``1``).
    connectivity:
        Neighborhood definition: ``"full"`` (default: 3x3 in 2D / 3x3x3 in 3D)
        or ``"axial"`` (4-connected in 2D / 6-connected in 3D).
    mask:
        Optional boolean tensor of shape ``(B, *spatial)`` marking valid voxels.
    ignore_index:
        Hard-label value excluded from boundary transitions (default ``-100``).
        Ignored for soft targets.

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape ``(B, *spatial)`` on ``targets``'s device.
    """
    d = _validate_dilation(dilation)
    conn = _validate_connectivity(connectivity)
    ign = _validate_ignore_index(ignore_index)

    t = to_tensor(targets).detach()
    if t.is_floating_point():
        if t.ndim not in (4, 5):
            raise ValueError(
                "soft targets must have 2D (B, C, H, W) or 3D (B, C, D, H, W) "
                f"spatial shape; got {tuple(t.shape)}"
            )
        m = None if mask is None else to_tensor(mask, device=t.device).bool()
        validate_predictions(t, input_type="probs", mask=m, context="targets")
        labels = t.argmax(dim=1)
        valid = torch.ones(labels.shape, dtype=torch.bool, device=t.device) if m is None else m
    else:
        if t.dtype == torch.bool:
            raise ValueError("hard targets must have an integer dtype, got torch.bool")
        if t.ndim not in (3, 4):
            raise ValueError(
                "hard targets must have 2D (B, H, W) or 3D (B, D, H, W) "
                f"spatial shape; got {tuple(t.shape)}"
            )
        labels = integer_targets(t, device=t.device)
        m = None if mask is None else to_tensor(mask, device=labels.device).bool()
        if m is not None and tuple(m.shape) != tuple(labels.shape):
            raise ValueError(f"mask must have shape {tuple(labels.shape)}; got {tuple(m.shape)}")
        valid = labels != ign
        if m is not None:
            valid = valid & m

    trans = _valid_transitions(labels, valid, conn)
    return _dilate_within_valid(trans, valid, d, conn)


def boundary_aware_ece(
    probs: Any,
    targets: Any,
    mask: Any | None = None,
    ignore_index: int = -100,
    n_bins: int = 15,
    *,
    class_index: int | None = None,
    dilation: int = 1,
    connectivity: str = "full",
    boundary_source: str = "targets",
    reduction: str = "voxel",
) -> float:
    """Boundary-aware expected calibration error (BA-ECE) on 2D/3D segmentations.

    Evaluates uniform-binned ECE restricted to boundary voxels extracted with
    :func:`boundary_mask`, using the same float32 bin grid and float64
    accumulation as :func:`fiducio.metrics.expected_calibration_error`.

    Parameters
    ----------
    probs:
        Class probabilities of shape ``(B, C, H, W)`` or ``(B, C, D, H, W)``.
    targets:
        Integer hard labels ``(B, *spatial)`` or soft distributions
        ``(B, C, *spatial)``.
    mask, ignore_index:
        Voxel selection, as in :func:`fiducio.metrics.expected_calibration_error`.
    n_bins:
        Number of equal-width confidence bins (default ``15``).
    class_index:
        Optional class index for class-specific calibration instead of top-1.
    dilation:
        Boundary band width in voxels (integer ``>= 1``, default ``1``).
    connectivity:
        ``"full"`` (default) or ``"axial"``.
    boundary_source:
        ``"targets"`` (default: ground-truth boundary) or ``"union"`` (union of
        ground-truth and ``probs.argmax(dim=1)`` boundaries).
    reduction:
        ``"voxel"`` (default: pooled across all boundary voxels) or ``"case"``
        (mean over batch items with at least one valid boundary voxel).

    Returns
    -------
    float
        Boundary-aware ECE, or ``nan`` when no valid boundary voxels exist.
    """
    red = _validate_reduction(reduction)
    n_bins_i = _validate_n_bins(n_bins)
    d = _validate_dilation(dilation)
    conn = _validate_connectivity(connectivity)
    src = _validate_boundary_source(boundary_source)
    ign = _validate_ignore_index(ignore_index)

    p, y, valid = _voxels(probs, targets, mask, ign)
    if p.ndim not in (4, 5):
        raise ValueError(
            "boundary_aware_ece requires 2D (B, C, H, W) or 3D (B, C, D, H, W) "
            f"spatial inputs; got shape {tuple(p.shape)}"
        )
    ci = _validate_class_index(class_index, p.shape[1])

    valid_mask = torch.ones_like(p[:, 0], dtype=torch.bool) if valid is None else valid
    gt_labels = y.argmax(dim=1) if y.shape == p.shape else y
    trans = _valid_transitions(gt_labels, valid_mask, conn)
    if src == "union":
        trans = trans | _valid_transitions(p.argmax(dim=1), valid_mask, conn)
    bmask = _dilate_within_valid(trans, valid_mask, d, conn)

    if red == "case":
        return _case_mean(
            p, y, bmask, lambda pb, yb, vb: _binned_curve(pb, yb, vb, n_bins_i, ci).ece
        )
    return _binned_curve(p, y, bmask, n_bins_i, ci).ece


ba_ece = boundary_aware_ece


def _fmt_float(x: float) -> str:
    return "n/a" if not math.isfinite(x) else f"{x:.4f}"


def _fmt_delta(x: float) -> str:
    return "n/a" if not math.isfinite(x) else f"{x:+.4f}"


def _fmt_table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [
        "  "
        + "  ".join(
            cell.ljust(w) if i == 0 else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(rows_row, widths, strict=True))
        )
        for rows_row in rows
    ]


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


@dataclass
class SegmentationAudit:
    """Before/after calibration audit for 2D or 3D semantic segmentation.

    Produced by :func:`segmentation_audit`. Tracks voxel-level argmax stability
    (``flip_rate``), pooled Dice scores before and after calibration, and global
    plus boundary-aware calibration metrics.
    """

    n_images: int
    n_valid: int
    n_boundary: int
    n_classes: int
    flip_rate: float
    dice_before: float
    dice_after: float
    dice_delta: float
    per_class_dice_before: dict[str, float]
    per_class_dice_after: dict[str, float]
    per_class_dice_delta: dict[str, float]
    ece_before: float
    ece_after: float
    ba_ece_before: float
    ba_ece_after: float
    nll_before: float
    nll_after: float
    brier_before: float
    brier_after: float

    def summary(self) -> str:
        """Plain-text summary table comparing uncalibrated and calibrated predictions."""
        flip_str = "n/a" if not math.isfinite(self.flip_rate) else f"{self.flip_rate:.2%}"
        lines = [
            f"Segmentation audit: {self.n_images} images, {self.n_valid} valid voxels, "
            f"{self.n_boundary} boundary voxels, {self.n_classes} classes",
            f"  Argmax flip rate: {flip_str}",
            "",
        ]
        metric_rows = [
            ["metric", "before", "after", "delta"],
            [
                "ECE",
                _fmt_float(self.ece_before),
                _fmt_float(self.ece_after),
                _fmt_delta(self.ece_after - self.ece_before),
            ],
            [
                "BA-ECE",
                _fmt_float(self.ba_ece_before),
                _fmt_float(self.ba_ece_after),
                _fmt_delta(self.ba_ece_after - self.ba_ece_before),
            ],
            [
                "NLL",
                _fmt_float(self.nll_before),
                _fmt_float(self.nll_after),
                _fmt_delta(self.nll_after - self.nll_before),
            ],
            [
                "Brier",
                _fmt_float(self.brier_before),
                _fmt_float(self.brier_after),
                _fmt_delta(self.brier_after - self.brier_before),
            ],
            [
                "Dice (mean)",
                _fmt_float(self.dice_before),
                _fmt_float(self.dice_after),
                _fmt_delta(self.dice_delta),
            ],
        ]
        lines += _fmt_table(metric_rows)
        if self.per_class_dice_before:
            lines += ["", "  Per-class pooled Dice:"]
            class_rows = [["class", "before", "after", "delta"]] + [
                [
                    name,
                    _fmt_float(self.per_class_dice_before[name]),
                    _fmt_float(self.per_class_dice_after[name]),
                    _fmt_delta(self.per_class_dice_delta[name]),
                ]
                for name in self.per_class_dice_before
            ]
            lines += _fmt_table(class_rows)
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary (non-finite floats become ``None``)."""
        out: dict[str, Any] = _clean_json(dataclasses.asdict(self))
        return out


def segmentation_audit(
    uncalibrated_probs: Any,
    calibrated_probs: Any,
    targets: Any,
    *,
    mask: Any | None = None,
    ignore_index: int = -100,
    background_class: int | None = None,
    n_bins: int = 15,
    dilation: int = 1,
    connectivity: str = "full",
    boundary_source: str = "targets",
    class_names: list[str] | tuple[str, ...] | None = None,
) -> SegmentationAudit:
    """Compare uncalibrated and calibrated 2D/3D segmentation probabilities.

    Measures argmax stability (``flip_rate``), pooled per-class and macro Dice,
    global calibration (ECE, NLL, Brier), and boundary-aware calibration
    (BA-ECE). Requires 2D ``(B, C, H, W)`` or 3D ``(B, C, D, H, W)`` spatial
    inputs; ``n_images`` is the batch size ``B``.

    Parameters
    ----------
    uncalibrated_probs, calibrated_probs:
        Probability tensors of identical spatial shape ``(B, C, H, W)`` or
        ``(B, C, D, H, W)`` on the same device.
    targets:
        Integer hard labels ``(B, *spatial)`` or floating soft class
        distributions ``(B, C, *spatial)``. For soft targets, hard-label Dice
        fields are ``nan`` while ``flip_rate`` and calibration metrics are
        computed normally.
    mask, ignore_index:
        Voxel selection, as in :func:`fiducio.metrics.expected_calibration_error`.
    background_class:
        Optional class index excluded when averaging ``dice_before`` and
        ``dice_after`` (still reported in ``per_class_dice_*``).
    n_bins:
        Number of uniform confidence bins for ECE and BA-ECE (default ``15``).
    dilation, connectivity, boundary_source:
        Boundary extraction options forwarded to :func:`boundary_aware_ece`.
        When ``boundary_source="union"``, ``n_boundary`` counts voxels in the
        union of the before and after boundary masks.
    class_names:
        Optional sequence of ``C`` unique display names (default ``"0"``, ...).

    Returns
    -------
    SegmentationAudit
        Structured comparison with :meth:`SegmentationAudit.summary` and
        :meth:`SegmentationAudit.to_dict`.
    """
    n_bins_i = _validate_n_bins(n_bins)
    d = _validate_dilation(dilation)
    conn = _validate_connectivity(connectivity)
    src = _validate_boundary_source(boundary_source)
    ign = _validate_ignore_index(ignore_index)

    p_before_in = to_tensor(uncalibrated_probs).detach()
    p_after_in = to_tensor(calibrated_probs).detach()
    if tuple(p_before_in.shape) != tuple(p_after_in.shape):
        raise ValueError(
            "uncalibrated_probs and calibrated_probs must have identical shape; "
            f"got {tuple(p_before_in.shape)} and {tuple(p_after_in.shape)}"
        )
    if p_before_in.device != p_after_in.device:
        raise ValueError(
            "uncalibrated_probs and calibrated_probs must be on the same device; "
            f"got {p_before_in.device} and {p_after_in.device}"
        )
    if p_before_in.ndim not in (4, 5):
        raise ValueError(
            "segmentation_audit requires 2D (B, C, H, W) or 3D (B, C, D, H, W) "
            f"spatial inputs; got shape {tuple(p_before_in.shape)}"
        )

    p_before, y, valid = _voxels(p_before_in, targets, mask, ign)
    p_after, _, _ = _voxels(p_after_in, targets, mask, ign)

    n_images = int(p_before.shape[0])
    num_classes = int(p_before.shape[1])
    bg = _validate_background_class(background_class, num_classes)
    names = _validate_class_names(class_names, num_classes)

    valid_mask = torch.ones_like(p_before[:, 0], dtype=torch.bool) if valid is None else valid
    n_valid = int(valid_mask.sum().item())
    soft = y.shape == p_before.shape

    pred_before = p_before.argmax(dim=1)
    pred_after = p_after.argmax(dim=1)
    if n_valid == 0:
        flip_rate = float("nan")
    else:
        flips = _select(pred_before != pred_after, valid)
        flip_rate = float(flips.sum().item() / n_valid)

    gt_labels = y.argmax(dim=1) if soft else y
    gt_trans = _valid_transitions(gt_labels, valid_mask, conn)
    if src == "targets":
        bmask_before = _dilate_within_valid(gt_trans, valid_mask, d, conn)
        bmask_after = bmask_before
        n_boundary = int(bmask_before.sum().item())
    else:
        bmask_before = _dilate_within_valid(
            gt_trans | _valid_transitions(pred_before, valid_mask, conn),
            valid_mask,
            d,
            conn,
        )
        bmask_after = _dilate_within_valid(
            gt_trans | _valid_transitions(pred_after, valid_mask, conn),
            valid_mask,
            d,
            conn,
        )
        n_boundary = int((bmask_before | bmask_after).sum().item())

    ece_before = _binned_curve(p_before, y, valid, n_bins_i, None).ece
    ece_after = _binned_curve(p_after, y, valid, n_bins_i, None).ece
    ba_ece_before = _binned_curve(p_before, y, bmask_before, n_bins_i, None).ece
    ba_ece_after = _binned_curve(p_after, y, bmask_after, n_bins_i, None).ece
    nll_before = _nll_validated(p_before, y, valid)
    nll_after = _nll_validated(p_after, y, valid)
    brier_before = _brier_validated(p_before, y, valid)
    brier_after = _brier_validated(p_after, y, valid)

    if soft or n_valid == 0:
        per_class_dice_before = {name: float("nan") for name in names}
        per_class_dice_after = {name: float("nan") for name in names}
        per_class_dice_delta = {name: float("nan") for name in names}
        dice_before = float("nan")
        dice_after = float("nan")
        dice_delta = float("nan")
    else:
        y_v = _select(y, valid)
        pb_v = _select(pred_before, valid)
        pa_v = _select(pred_after, valid)

        lab_counts = torch.bincount(y_v, minlength=num_classes).double()
        pred_b_counts = torch.bincount(pb_v, minlength=num_classes).double()
        tp_b_counts = torch.bincount(y_v[y_v == pb_v], minlength=num_classes).double()
        pred_a_counts = torch.bincount(pa_v, minlength=num_classes).double()
        tp_a_counts = torch.bincount(y_v[y_v == pa_v], minlength=num_classes).double()

        denom_b = lab_counts + pred_b_counts
        denom_a = lab_counts + pred_a_counts

        per_class_dice_before = {}
        per_class_dice_after = {}
        per_class_dice_delta = {}
        vals_before: list[float] = []
        vals_after: list[float] = []

        for c, name in enumerate(names):
            db = (
                float("nan")
                if float(denom_b[c].item()) == 0.0
                else float((2.0 * tp_b_counts[c] / denom_b[c]).item())
            )
            da = (
                float("nan")
                if float(denom_a[c].item()) == 0.0
                else float((2.0 * tp_a_counts[c] / denom_a[c]).item())
            )
            per_class_dice_before[name] = db
            per_class_dice_after[name] = da
            per_class_dice_delta[name] = da - db
            if c != bg:
                if not math.isnan(db):
                    vals_before.append(db)
                if not math.isnan(da):
                    vals_after.append(da)

        dice_before = (
            float(math.fsum(vals_before) / len(vals_before)) if vals_before else float("nan")
        )
        dice_after = float(math.fsum(vals_after) / len(vals_after)) if vals_after else float("nan")
        dice_delta = dice_after - dice_before

    return SegmentationAudit(
        n_images=n_images,
        n_valid=n_valid,
        n_boundary=n_boundary,
        n_classes=num_classes,
        flip_rate=flip_rate,
        dice_before=dice_before,
        dice_after=dice_after,
        dice_delta=dice_delta,
        per_class_dice_before=per_class_dice_before,
        per_class_dice_after=per_class_dice_after,
        per_class_dice_delta=per_class_dice_delta,
        ece_before=ece_before,
        ece_after=ece_after,
        ba_ece_before=ba_ece_before,
        ba_ece_after=ba_ece_after,
        nll_before=nll_before,
        nll_after=nll_after,
        brier_before=brier_before,
        brier_after=brier_after,
    )
