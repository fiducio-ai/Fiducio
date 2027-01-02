"""Turnkey calibrator comparison and selection on a calibration/validation split.

:func:`compare_calibrators` fits a suite of candidate calibrators on a
calibration split, evaluates them alongside the uncalibrated baseline on a
validation split, ranks them by a chosen metric, and returns a
:class:`ComparisonResult` with tabular summary, JSON export, and optional
comparison plots.
"""

from __future__ import annotations

import dataclasses
import math
import operator
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .base import Calibrator, DeviceLike
from .calibrators import (
    ArgmaxPreservingMatrixScaling,
    BinaryIsotonicCalibration,
    MatrixScaling,
    OrderPreservingMatrixScaling,
    TemperatureScaling,
    TranslationInvariantMatrixScaling,
    VectorScaling,
)
from .metrics import boundary_aware_ece
from .metrics.calibration import brier_score, negative_log_likelihood, reliability_curve
from .utils import resolve_device, to_tensor, validate_predictions, validate_targets
from .utils.tensors import prepare_targets, validate_ignore_index, validation_positions

__all__ = ["ComparisonRow", "ComparisonResult", "compare_calibrators"]

_VALID_METRICS: tuple[str, ...] = ("nll", "ece", "ace", "brier", "ba_ece")
_METRIC_LABELS: dict[str, str] = {
    "nll": "NLL",
    "ece": "ECE",
    "ace": "ACE",
    "brier": "Brier",
    "ba_ece": "BA-ECE",
}

_ARGMAX_PRESERVING_IDS: frozenset[str] = frozenset(
    {
        "temperature_scaling",
        "ensemble_temperature_scaling",
        "argmax_preserving_matrix_scaling",
        "order_preserving_matrix_scaling",
    }
)
_ORDER_PRESERVING_IDS: frozenset[str] = frozenset(
    {
        "temperature_scaling",
        "ensemble_temperature_scaling",
        "order_preserving_matrix_scaling",
    }
)

_COLOR_UNCALIBRATED = "#8c8c8c"
_COLOR_BEST = "#0072B2"
_COLOR_CANDIDATE = "#7fb3d5"


@dataclass
class ComparisonRow:
    """Validation metrics and preservation metadata for a single entry.

    Attributes
    ----------
    name:
        Display name of the calibrator (or ``"uncalibrated"`` for the baseline).
    calibrator_id:
        Registry identifier of the calibrator (or ``"uncalibrated"``).
    nll:
        Validation negative log-likelihood over valid voxels.
    ece:
        Validation top-1 expected calibration error.
    ace:
        Validation top-1 unweighted calibration error (ACE).
    brier:
        Validation multi-class Brier score.
    ba_ece:
        Validation boundary-aware ECE when available for spatial inputs, else NaN.
    dice:
        Pooled mean hard-label Dice across classes present in labels or
        predictions (excluding ``background_class`` when set); NaN for soft
        targets or when no eligible class is present.
    dice_delta:
        ``dice - uncalibrated.dice`` (NaN when ``dice`` is undefined).
    flip_rate:
        Fraction of valid voxels whose predicted argmax differs from the
        uncalibrated baseline.
    fit_seconds:
        Wall-clock fit time in seconds (``0.0`` for ``uncalibrated``).
    preserves_argmax:
        Whether the calibrator's parameterization preserves the uncalibrated
        argmax in exact arithmetic.
    preserves_order:
        Whether the calibrator's parameterization preserves the full class
        ranking in exact arithmetic.
    """

    name: str
    calibrator_id: str
    nll: float
    ece: float
    ace: float
    brier: float
    ba_ece: float
    dice: float
    dice_delta: float
    flip_rate: float
    fit_seconds: float
    preserves_argmax: bool
    preserves_order: bool


@dataclass
class ComparisonResult:
    """Result of :func:`compare_calibrators`.

    Attributes
    ----------
    rows:
        Candidate :class:`ComparisonRow` entries sorted best-first according to
        ``rank_by`` (NaN values last, tie-broken by ``fit_seconds`` then ``name``).
    fitted:
        Mapping from candidate name to its fitted :class:`Calibrator` instance.
    best_name:
        Name of the top-ranked calibrator (``rows[0].name``).
    rank_by:
        Validation metric used to rank candidates.
    uncalibrated:
        Baseline :class:`ComparisonRow` evaluated on the uncalibrated validation
        predictions.
    """

    rows: list[ComparisonRow]
    fitted: dict[str, Calibrator]
    best_name: str
    rank_by: str
    uncalibrated: ComparisonRow

    @property
    def best(self) -> Calibrator:
        """Return the top-ranked fitted calibrator."""
        return self.fitted[self.best_name]

    def summary(self) -> str:
        """Return a formatted comparison table of baseline and ranked calibrators."""
        header = [
            "  Calibrator",
            "NLL",
            "ECE",
            "BA-ECE",
            "Brier",
            "Dice",
            "Delta Dice",
            "Flip %",
            "Fit (s)",
        ]
        table_rows = [header, _format_row(self.uncalibrated, selected=False)]
        for row in self.rows:
            table_rows.append(_format_row(row, selected=(row.name == self.best_name)))
        lines = [
            f"Calibrator comparison (ranked by {self.rank_by}; * = selected: {self.best_name})",
            *_format_table(table_rows),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serializable dictionary (non-finite floats become ``None``)."""
        out: dict[str, Any] = _clean_json(
            {
                "best_name": self.best_name,
                "rank_by": self.rank_by,
                "uncalibrated": dataclasses.asdict(self.uncalibrated),
                "rows": [dataclasses.asdict(row) for row in self.rows],
            }
        )
        return out

    def plot(
        self,
        ax: Any | None = None,
        *,
        metrics: Sequence[str] = ("nll", "ece"),
    ) -> Any:
        """Draw horizontal bar charts comparing ``uncalibrated`` and each calibrator.

        Parameters
        ----------
        ax:
            Optional matplotlib ``Axes`` (or sequence of ``Axes``, one per
            metric). When ``None``, a new figure with one subplot per metric is
            created. When a single ``Axes`` is given with multiple metrics, bars
            are grouped side-by-side on that axes.
        metrics:
            Sequence of metric names to plot, each in
            ``{"nll", "ece", "ace", "brier", "ba_ece"}``.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the comparison plot (matching
            :meth:`fiducio.ReliabilityReport.plot`).
        """
        metric_list = _validate_plot_metrics(metrics)
        from .plots import _require_matplotlib

        plt = _require_matplotlib()
        entries = [self.uncalibrated, *self.rows]

        if ax is None:
            n_metrics = len(metric_list)
            fig, axes_grid = plt.subplots(
                1,
                n_metrics,
                figsize=(max(4.5 * n_metrics, 5.0), max(2.8, 0.55 * len(entries) + 1.2)),
                sharey=True,
                squeeze=False,
            )
            axes_list = list(axes_grid[0])
            for idx, (axis, metric_name) in enumerate(zip(axes_list, metric_list, strict=True)):
                _draw_metric_barh(
                    axis,
                    entries,
                    metric_name,
                    best_name=self.best_name,
                    set_yticks=(idx == 0),
                )
            if not axes_list[0].yaxis_inverted():
                axes_list[0].invert_yaxis()
            fig.tight_layout()
            return fig

        if hasattr(ax, "barh"):
            if len(metric_list) == 1:
                _draw_metric_barh(
                    ax,
                    entries,
                    metric_list[0],
                    best_name=self.best_name,
                    set_yticks=True,
                )
            else:
                _draw_grouped_barh(ax, entries, metric_list, best_name=self.best_name)
            if not ax.yaxis_inverted():
                ax.invert_yaxis()
            return ax.figure

        axes_list = list(np.asarray(ax, dtype=object).ravel())
        if len(axes_list) != len(metric_list) or not all(
            hasattr(axis, "barh") for axis in axes_list
        ):
            raise ValueError(
                f"expected {len(metric_list)} matplotlib Axes to match metrics={metric_list!r}, "
                f"got {len(axes_list)}"
            )
        for idx, (axis, metric_name) in enumerate(zip(axes_list, metric_list, strict=True)):
            _draw_metric_barh(
                axis,
                entries,
                metric_name,
                best_name=self.best_name,
                set_yticks=(idx == 0),
            )
            if not axis.yaxis_inverted():
                axis.invert_yaxis()
        return axes_list[0].figure


def compare_calibrators(
    cal_predictions: Any,
    cal_targets: Any,
    *,
    val_predictions: Any,
    val_targets: Any,
    cal_mask: Any | None = None,
    val_mask: Any | None = None,
    calibrators: Mapping[str, Calibrator] | None = None,
    input_type: str = "logits",
    ignore_index: int = -100,
    background_class: int | None = None,
    n_bins: int = 15,
    device: DeviceLike | None = None,
    rank_by: str = "nll",
    require_argmax_preserving: bool = False,
    require_order_preserving: bool = False,
) -> ComparisonResult:
    """Fit and compare candidate calibrators on a calibration/validation split.

    Parameters
    ----------
    cal_predictions, cal_targets, cal_mask:
        Calibration split used to fit each candidate calibrator. Accepts
        ``(B, C, *spatial)`` or ``(N, C)`` predictions and integer labels or
        floating soft class distributions, following :class:`fiducio.Calibrator`.
    val_predictions, val_targets, val_mask:
        Validation split used to score candidates, select ``best``, and perform
        early stopping for calibrators configured with ``patience`` or
        ``lr_patience``.
    calibrators:
        Optional mapping ``{name: Calibrator}`` of custom candidate calibrators.
        Each calibrator is deep-copied before fitting so caller-owned instances
        are never mutated, and must match ``input_type``. When ``None``, a
        built-in suite is constructed: ``TS``, ``VS``, ``MS``, ``MSc`` (when
        ``num_classes > 2``), ``CMSap``, ``CMSop``, and ``Isotonic`` (when
        ``num_classes == 2``).
    input_type:
        ``"logits"`` (default) or ``"probs"``.
    ignore_index:
        Integer label value excluded from fitting and evaluation (default
        ``-100``). Applies to hard labels; soft targets use masks.
    background_class:
        Optional class index in ``[0, C - 1]`` excluded from the pooled mean
        Dice computation. ``None`` includes every present class.
    n_bins:
        Number of equal-width confidence bins for ECE, ACE, and BA-ECE
        (default ``15``).
    device:
        Computation device for default calibrators and validation metric
        evaluation. ``None`` defaults to CPU.
    rank_by:
        Validation metric minimized to select ``best``: one of
        ``{"nll", "ece", "ace", "brier", "ba_ece"}`` (default ``"nll"``).
    require_argmax_preserving:
        If ``True``, keep only calibrators whose parameterization preserves
        argmax decisions in exact arithmetic before fitting.
    require_order_preserving:
        If ``True``, keep only calibrators whose parameterization preserves the
        full class ranking in exact arithmetic before fitting (implies
        ``require_argmax_preserving``).

    Returns
    -------
    ComparisonResult
        Ranked comparison rows, fitted calibrators, selected winner, and
        uncalibrated baseline.

    Notes
    -----
    ``val_predictions`` / ``val_targets`` / ``val_mask`` are used for model
    selection and (for expressive calibrators with early stopping) stopping
    decisions. Because selection on the validation split introduces optimistic
    selection bias, final calibration and segmentation metrics **must** be
    evaluated on a separate held-out test set.
    """
    if not isinstance(input_type, str) or input_type not in ("logits", "probs"):
        raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}")
    ignore_index = validate_ignore_index(ignore_index)
    n_bins_int = _validate_n_bins(n_bins)
    if not isinstance(rank_by, str) or rank_by not in _VALID_METRICS:
        raise ValueError(f"rank_by must be one of {_VALID_METRICS}, got {rank_by!r}")
    if not isinstance(require_argmax_preserving, (bool, np.bool_)):
        raise ValueError(
            "require_argmax_preserving must be a bool, "
            f"got {type(require_argmax_preserving).__name__}"
        )
    if not isinstance(require_order_preserving, (bool, np.bool_)):
        raise ValueError(
            "require_order_preserving must be a bool, "
            f"got {type(require_order_preserving).__name__}"
        )

    resolved_device = resolve_device(device)
    cal_preds, cal_tgts, cal_msk, cal_classes, cal_soft, _ = _prepare_split(
        cal_predictions,
        cal_targets,
        cal_mask,
        input_type=input_type,
        ignore_index=ignore_index,
        device=resolved_device,
        split_name="calibration",
    )
    val_preds, val_tgts, val_msk, val_classes, val_soft, val_valid = _prepare_split(
        val_predictions,
        val_targets,
        val_mask,
        input_type=input_type,
        ignore_index=ignore_index,
        device=resolved_device,
        split_name="validation",
    )
    if cal_classes != val_classes:
        raise ValueError(
            f"cal_predictions has {cal_classes} classes, but val_predictions has "
            f"{val_classes} classes"
        )
    if cal_soft != val_soft:
        raise ValueError(
            "cal_targets and val_targets must both be hard labels or both be soft distributions"
        )
    num_classes = cal_classes
    bg_class = _validate_background_class(background_class, num_classes)

    candidates = _resolve_candidates(
        calibrators,
        num_classes=num_classes,
        input_type=input_type,
        ignore_index=ignore_index,
        device=device,
        require_argmax_preserving=bool(require_argmax_preserving),
        require_order_preserving=bool(require_order_preserving),
    )

    eval_mask = None if bool(val_valid.all()) else val_valid
    uncal_probs = _canonical_probs(val_preds, input_type=input_type, valid_mask=eval_mask)
    uncal_pred_valid = uncal_probs.argmax(dim=1)[val_valid]
    val_tgt_valid = None if val_soft else val_tgts[val_valid]

    uncalibrated = _evaluate_probs(
        uncal_probs,
        val_tgts,
        val_msk=val_msk,
        val_valid=val_valid,
        val_tgt_valid=val_tgt_valid,
        uncal_pred_valid=uncal_pred_valid,
        uncal_dice=None,
        num_classes=num_classes,
        background_class=bg_class,
        ignore_index=ignore_index,
        n_bins=n_bins_int,
        name="uncalibrated",
        calibrator_id="uncalibrated",
        fit_seconds=0.0,
        preserves_argmax=True,
        preserves_order=True,
    )
    if rank_by == "ba_ece" and math.isnan(uncalibrated.ba_ece):
        raise ValueError("cannot rank calibrators by 'ba_ece': all candidate values are NaN")

    fitted_map: dict[str, Calibrator] = {}
    rows: list[ComparisonRow] = []
    for name, cal in candidates.items():
        use_val = cal._supports_early_stopping and (
            cal.patience is not None or cal.lr_patience is not None
        )
        t0 = time.perf_counter()
        if use_val:
            cal.fit(
                cal_preds,
                cal_tgts,
                mask=cal_msk,
                val_predictions=val_preds,
                val_targets=val_tgts,
                val_mask=val_msk,
            )
        else:
            cal.fit(cal_preds, cal_tgts, mask=cal_msk)
        fit_seconds = time.perf_counter() - t0

        cal_probs = cal.transform(val_preds, mask=eval_mask).to(
            device=resolved_device, dtype=torch.float32
        )
        cid = cal.calibrator_id
        row = _evaluate_probs(
            cal_probs,
            val_tgts,
            val_msk=val_msk,
            val_valid=val_valid,
            val_tgt_valid=val_tgt_valid,
            uncal_pred_valid=uncal_pred_valid,
            uncal_dice=uncalibrated.dice,
            num_classes=num_classes,
            background_class=bg_class,
            ignore_index=ignore_index,
            n_bins=n_bins_int,
            name=name,
            calibrator_id=cid,
            fit_seconds=fit_seconds,
            preserves_argmax=(cid in _ARGMAX_PRESERVING_IDS),
            preserves_order=(cid in _ORDER_PRESERVING_IDS),
        )
        fitted_map[name] = cal
        rows.append(row)

    def _rank_key(row: ComparisonRow) -> tuple[int, float, float, str]:
        value = float(getattr(row, rank_by))
        is_nan = 1 if math.isnan(value) else 0
        return (is_nan, 0.0 if is_nan else value, row.fit_seconds, row.name)

    rows.sort(key=_rank_key)
    if math.isnan(float(getattr(rows[0], rank_by))):
        raise ValueError(f"cannot rank calibrators by {rank_by!r}: all candidate values are NaN")
    best_name = rows[0].name
    ordered_fitted = {row.name: fitted_map[row.name] for row in rows}
    return ComparisonResult(
        rows=rows,
        fitted=ordered_fitted,
        best_name=best_name,
        rank_by=rank_by,
        uncalibrated=uncalibrated,
    )


# ------------------------------------------------------------------ internals


def _validate_n_bins(n_bins: int) -> int:
    try:
        bins = -1 if isinstance(n_bins, bool) else operator.index(n_bins)
    except TypeError:
        bins = -1
    if bins < 1:
        raise ValueError("n_bins must be an integer >= 1")
    return int(bins)


def _validate_background_class(background_class: int | None, num_classes: int) -> int | None:
    if background_class is None:
        return None
    try:
        bg = -1 if isinstance(background_class, bool) else operator.index(background_class)
    except TypeError:
        bg = -1
    if not 0 <= bg < num_classes:
        raise ValueError(
            f"background_class must be an integer in [0, {num_classes - 1}], "
            f"got {background_class!r}"
        )
    return int(bg)


def _validate_plot_metrics(metrics: Sequence[str]) -> list[str]:
    if isinstance(metrics, str):
        raise ValueError("metrics must be a sequence of metric names, not a single string")
    try:
        metric_list = list(metrics)
    except TypeError as exc:
        raise ValueError("metrics must be a sequence of metric names") from exc
    if not metric_list:
        raise ValueError("metrics must be a non-empty sequence of metric names")
    for metric in metric_list:
        if not isinstance(metric, str) or metric not in _VALID_METRICS:
            raise ValueError(f"unknown metric {metric!r}; expected one of {_VALID_METRICS}")
    return metric_list


def _prepare_split(
    predictions: Any,
    targets: Any,
    mask: Any | None,
    *,
    input_type: str,
    ignore_index: int,
    device: torch.device,
    split_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, bool, torch.Tensor]:
    preds = to_tensor(predictions, device=device).detach()
    if not preds.is_floating_point():
        preds = preds.float()
    tgts = prepare_targets(preds, targets)
    msk = None if mask is None else to_tensor(mask, device=device).to(torch.bool)
    valid_pos = validation_positions(preds, tgts, msk, ignore_index)
    num_classes = validate_predictions(preds, input_type=input_type, mask=valid_pos)
    validate_targets(preds, tgts, msk, num_classes=num_classes, ignore_index=ignore_index)
    soft = tgts.shape == preds.shape
    if valid_pos is None:
        valid = torch.ones((preds.shape[0], *preds.shape[2:]), dtype=torch.bool, device=device)
    else:
        valid = valid_pos
    if not bool(valid.any()):
        raise ValueError(
            f"no valid voxels in {split_name} split "
            "(all positions are masked out or equal ignore_index)"
        )
    return preds, tgts, msk, num_classes, soft, valid


def _default_calibrators(
    *,
    num_classes: int,
    input_type: str,
    ignore_index: int,
    device: DeviceLike | None,
) -> dict[str, Calibrator]:
    candidates: dict[str, Calibrator] = {
        "TS": TemperatureScaling(input_type=input_type, ignore_index=ignore_index, device=device),
        "VS": VectorScaling(input_type=input_type, ignore_index=ignore_index, device=device),
        "MS": MatrixScaling(
            lambda_reg=1e-2, input_type=input_type, ignore_index=ignore_index, device=device
        ),
    }
    if num_classes > 2:
        candidates["MSc"] = TranslationInvariantMatrixScaling(
            lambda_reg=1e-2, input_type=input_type, ignore_index=ignore_index, device=device
        )
    candidates["CMSap"] = ArgmaxPreservingMatrixScaling(
        max_iter=1000,
        patience=20,
        lr_patience=10,
        input_type=input_type,
        ignore_index=ignore_index,
        device=device,
    )
    candidates["CMSop"] = OrderPreservingMatrixScaling(
        max_iter=1000,
        patience=20,
        lr_patience=10,
        input_type=input_type,
        ignore_index=ignore_index,
        device=device,
    )
    if num_classes == 2:
        candidates["Isotonic"] = BinaryIsotonicCalibration(
            input_type=input_type, ignore_index=ignore_index, device=device
        )
    return candidates


def _resolve_candidates(
    calibrators: Mapping[str, Calibrator] | None,
    *,
    num_classes: int,
    input_type: str,
    ignore_index: int,
    device: DeviceLike | None,
    require_argmax_preserving: bool,
    require_order_preserving: bool,
) -> dict[str, Calibrator]:
    if calibrators is None:
        raw: dict[str, Calibrator] = _default_calibrators(
            num_classes=num_classes,
            input_type=input_type,
            ignore_index=ignore_index,
            device=device,
        )
    else:
        if not isinstance(calibrators, Mapping):
            raise TypeError(
                f"calibrators must be a mapping of name to Calibrator, got {type(calibrators)!r}"
            )
        if not calibrators:
            raise ValueError("calibrators must not be empty")
        raw = {}
        for name, cal in calibrators.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"calibrator names must be non-empty strings, got {name!r}")
            if not isinstance(cal, Calibrator):
                raise TypeError(
                    f"calibrator {name!r} must be a Calibrator instance, got {type(cal)!r}"
                )
            if cal.input_type != input_type:
                raise ValueError(
                    f"calibrator {name!r} has input_type={cal.input_type!r}, which does not match "
                    f"compare_calibrators(..., input_type={input_type!r})"
                )
            if isinstance(cal.ignore_index, (bool, np.bool_)) or cal.ignore_index != ignore_index:
                raise ValueError(
                    f"calibrator {name!r} has ignore_index={cal.ignore_index!r}, which does not "
                    f"match compare_calibrators(..., ignore_index={ignore_index!r})"
                )
            raw[name] = deepcopy(cal)

    need_argmax = require_argmax_preserving or require_order_preserving
    need_order = require_order_preserving
    filtered: dict[str, Calibrator] = {}
    for name, cal in raw.items():
        cid = cal.calibrator_id
        if need_argmax and cid not in _ARGMAX_PRESERVING_IDS:
            continue
        if need_order and cid not in _ORDER_PRESERVING_IDS:
            continue
        filtered[name] = cal
    if not filtered:
        raise ValueError(
            "no candidate calibrators remain after filtering "
            f"(require_argmax_preserving={require_argmax_preserving}, "
            f"require_order_preserving={require_order_preserving})"
        )
    return filtered


def _canonical_probs(
    predictions: torch.Tensor,
    *,
    input_type: str,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    preds_f32 = predictions.float()
    if input_type == "logits":
        if valid_mask is not None:
            safe = preds_f32.masked_fill(~valid_mask.unsqueeze(1), 0.0)
            probs = F.softmax(safe, dim=1)
            probs.masked_fill_(~valid_mask.unsqueeze(1), 0.0)
            return probs
        return F.softmax(preds_f32, dim=1)
    if predictions.dtype in (torch.float16, torch.bfloat16):
        if valid_mask is not None:
            safe = preds_f32.masked_fill(~valid_mask.unsqueeze(1), 0.0)
            denom = safe.sum(dim=1, keepdim=True).clamp_min(1e-12)
            probs = safe / denom
            probs.masked_fill_(~valid_mask.unsqueeze(1), 0.0)
            return probs
        return preds_f32 / preds_f32.sum(dim=1, keepdim=True)
    if valid_mask is not None:
        return preds_f32.masked_fill(~valid_mask.unsqueeze(1), 0.0)
    return preds_f32


def _compute_ba_ece(
    probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    ignore_index: int,
    n_bins: int,
) -> float:
    """Compute boundary-aware ECE for 2D/3D spatial inputs, else NaN."""
    if probs.ndim not in (4, 5):
        return float("nan")
    return float(
        boundary_aware_ece(probs, targets, mask=mask, ignore_index=ignore_index, n_bins=n_bins)
    )


def _pooled_dice(
    pred_valid: torch.Tensor,
    tgt_valid: torch.Tensor | None,
    *,
    num_classes: int,
    background_class: int | None,
) -> float:
    """Pooled mean Dice across classes present in labels or predictions."""
    if tgt_valid is None:
        return float("nan")
    joint = tgt_valid * num_classes + pred_valid
    conf = (
        torch.bincount(joint, minlength=num_classes * num_classes)
        .view(num_classes, num_classes)
        .double()
    )
    tp = conf.diagonal()
    denom = conf.sum(dim=1) + conf.sum(dim=0)
    present = denom > 0
    if background_class is not None:
        present[background_class] = False
    if not bool(present.any()):
        return float("nan")
    return float((2.0 * tp[present] / denom[present]).mean().item())


def _evaluate_probs(
    probs: torch.Tensor,
    val_tgts: torch.Tensor,
    *,
    val_msk: torch.Tensor | None,
    val_valid: torch.Tensor,
    val_tgt_valid: torch.Tensor | None,
    uncal_pred_valid: torch.Tensor,
    uncal_dice: float | None,
    num_classes: int,
    background_class: int | None,
    ignore_index: int,
    n_bins: int,
    name: str,
    calibrator_id: str,
    fit_seconds: float,
    preserves_argmax: bool,
    preserves_order: bool,
) -> ComparisonRow:
    nll = negative_log_likelihood(probs, val_tgts, mask=val_msk, ignore_index=ignore_index)
    curve = reliability_curve(
        probs, val_tgts, mask=val_msk, ignore_index=ignore_index, n_bins=n_bins
    )
    brier = brier_score(probs, val_tgts, mask=val_msk, ignore_index=ignore_index)
    ba_ece = _compute_ba_ece(
        probs, val_tgts, mask=val_msk, ignore_index=ignore_index, n_bins=n_bins
    )
    pred_valid = probs.argmax(dim=1)[val_valid]
    dice = _pooled_dice(
        pred_valid,
        val_tgt_valid,
        num_classes=num_classes,
        background_class=background_class,
    )
    if uncal_dice is None:
        dice_delta = 0.0 if math.isfinite(dice) else float("nan")
        flip_rate = 0.0
    else:
        dice_delta = dice - uncal_dice
        flip_rate = float((pred_valid != uncal_pred_valid).double().mean().item())
    return ComparisonRow(
        name=name,
        calibrator_id=calibrator_id,
        nll=nll,
        ece=curve.ece,
        ace=curve.ace,
        brier=brier,
        ba_ece=ba_ece,
        dice=dice,
        dice_delta=dice_delta,
        flip_rate=flip_rate,
        fit_seconds=fit_seconds,
        preserves_argmax=preserves_argmax,
        preserves_order=preserves_order,
    )


def _fmt_float(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.4f}"


def _fmt_delta(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:+.4f}"


def _fmt_percent(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{100.0 * value:.2f}%"


def _fmt_seconds(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.2f}"


def _format_row(row: ComparisonRow, *, selected: bool) -> list[str]:
    prefix = "* " if selected else "  "
    return [
        f"{prefix}{row.name}",
        _fmt_float(row.nll),
        _fmt_float(row.ece),
        _fmt_float(row.ba_ece),
        _fmt_float(row.brier),
        _fmt_float(row.dice),
        _fmt_delta(row.dice_delta),
        _fmt_percent(row.flip_rate),
        _fmt_seconds(row.fit_seconds),
    ]


def _format_table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [
        "  "
        + "  ".join(
            cell.ljust(w) if i == 0 else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(r, widths, strict=True))
        )
        for r in rows
    ]


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _entry_labels(entries: list[ComparisonRow], best_name: str) -> list[str]:
    return [
        f"* {row.name}" if idx > 0 and row.name == best_name else row.name
        for idx, row in enumerate(entries)
    ]


def _draw_metric_barh(
    ax: Any,
    entries: list[ComparisonRow],
    metric: str,
    *,
    best_name: str,
    set_yticks: bool,
) -> None:
    y = np.arange(len(entries), dtype=np.float64)
    raw_values = [float(getattr(row, metric)) for row in entries]
    bar_values = [v if math.isfinite(v) else 0.0 for v in raw_values]
    colors = [
        _COLOR_UNCALIBRATED
        if idx == 0
        else (_COLOR_BEST if row.name == best_name else _COLOR_CANDIDATE)
        for idx, row in enumerate(entries)
    ]
    ax.barh(y, bar_values, color=colors, edgecolor="black", linewidth=0.6)
    for pos, raw in zip(y, raw_values, strict=True):
        if not math.isfinite(raw):
            ax.text(0.0, float(pos), " n/a", va="center", ha="left", fontsize="small")
    label = _METRIC_LABELS[metric]
    ax.set_xlabel(label)
    ax.set_title(label)
    if set_yticks:
        ax.set_yticks(y, _entry_labels(entries, best_name))


def _draw_grouped_barh(
    ax: Any,
    entries: list[ComparisonRow],
    metrics: list[str],
    *,
    best_name: str,
) -> None:
    n_metrics = len(metrics)
    y = np.arange(len(entries), dtype=np.float64)
    total_height = 0.8
    bar_height = total_height / n_metrics
    offsets = np.linspace(
        -total_height / 2 + bar_height / 2,
        total_height / 2 - bar_height / 2,
        n_metrics,
    )
    for offset, metric in zip(offsets, metrics, strict=True):
        raw_values = [float(getattr(row, metric)) for row in entries]
        bar_values = [v if math.isfinite(v) else 0.0 for v in raw_values]
        ax.barh(
            y + offset,
            bar_values,
            height=bar_height * 0.9,
            label=_METRIC_LABELS[metric],
            edgecolor="black",
            linewidth=0.5,
        )
        for pos, raw in zip(y + offset, raw_values, strict=True):
            if not math.isfinite(raw):
                ax.text(0.0, float(pos), " n/a", va="center", ha="left", fontsize="small")
    ax.set_yticks(y, _entry_labels(entries, best_name))
    ax.set_xlabel("Metric value (lower is better)")
    ax.set_title("Calibrator comparison")
    ax.legend(loc="best", fontsize="small")
