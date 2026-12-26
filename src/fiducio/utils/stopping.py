"""Early-stopping configuration shared by every gradient-fitted calibrator."""

from __future__ import annotations

import math
import numbers
import operator
from dataclasses import dataclass

VALID_OPTIMIZERS = ("adam", "lbfgs")


def normalize_optimizer(optimizer: str) -> str:
    """Return the lowercased optimizer name, rejecting unknown ones."""
    name = str(optimizer).lower()
    if name not in VALID_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {VALID_OPTIMIZERS}, got {optimizer!r}")
    return name


@dataclass(frozen=True)
class StoppingRule:
    """Validation-based stopping rule for the Adam optimizer.

    Attributes
    ----------
    patience:
        Stop after this many consecutive iterations without a validation-NLL
        improvement of more than ``min_delta``. ``None`` disables stopping (the
        learning-rate schedule below may still be active).
    min_delta:
        Minimum decrease of the validation NLL that counts as an improvement.
    lr_patience:
        If set, multiply the learning rate by ``lr_factor`` after this many
        iterations without improvement (``torch``'s ``ReduceLROnPlateau``).
    lr_factor:
        Learning-rate decay factor, strictly between 0 and 1.
    """

    patience: int | None = None
    min_delta: float = 0.0
    lr_patience: int | None = None
    lr_factor: float = 0.1


def validate_stopping_values(
    optimizer: str,
    patience: int | None,
    min_delta: float,
    lr_patience: int | None,
    lr_factor: float,
) -> tuple[int | None, float, int | None, float]:
    """Validate early-stopping values and return normalized settings.

    The values are validated even when both patience values are ``None``, so
    constructor arguments are never silently dropped.
    """
    normalize_optimizer(optimizer)
    if isinstance(min_delta, bool) or not isinstance(min_delta, numbers.Real):
        raise ValueError("min_delta must be >= 0 and finite")
    try:
        min_delta_value = float(min_delta)
    except OverflowError:
        raise ValueError("min_delta must be >= 0 and finite") from None
    if not math.isfinite(min_delta_value) or min_delta_value < 0:
        raise ValueError("min_delta must be >= 0 and finite")
    if isinstance(lr_factor, bool) or not isinstance(lr_factor, numbers.Real):
        raise ValueError("lr_factor must be in (0, 1)")
    try:
        lr_factor_value = float(lr_factor)
    except OverflowError:
        raise ValueError("lr_factor must be in (0, 1)") from None
    if not 0.0 < lr_factor_value < 1.0:
        raise ValueError("lr_factor must be in (0, 1)")
    normalized: list[int | None] = []
    for name, value in (("patience", patience), ("lr_patience", lr_patience)):
        if value is None:
            normalized.append(None)
            continue
        try:  # operator.index accepts numpy integers, like max_iter
            if isinstance(value, bool):
                raise TypeError
            value = operator.index(value)
        except TypeError:
            raise ValueError(f"{name} must be > 0 and an integer") from None
        if value <= 0:
            raise ValueError(f"{name} must be > 0 and an integer")
        normalized.append(int(value))
    return normalized[0], min_delta_value, normalized[1], lr_factor_value


def resolve_stopping(
    optimizer: str,
    patience: int | None,
    min_delta: float,
    lr_patience: int | None,
    lr_factor: float,
) -> StoppingRule | None:
    """Validate early-stopping arguments and return the rule, or ``None`` if unused.

    Raises
    ------
    ValueError
        If an argument is out of range, or early stopping is requested with an
        optimizer other than ``"adam"`` (L-BFGS runs as a single optimizer call
        and cannot be interrupted between iterations).
    """
    patience_value, min_delta_value, lr_patience_value, lr_factor_value = validate_stopping_values(
        optimizer, patience, min_delta, lr_patience, lr_factor
    )
    if patience_value is None and lr_patience_value is None:
        return None
    if normalize_optimizer(optimizer) != "adam":
        raise ValueError("early stopping (patience / lr_patience) requires optimizer='adam'")
    return StoppingRule(
        patience=patience_value,
        min_delta=min_delta_value,
        lr_patience=lr_patience_value,
        lr_factor=lr_factor_value,
    )
