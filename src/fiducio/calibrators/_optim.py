"""Shared optimizer handling for calibrators.

Calibrators expose an ``optimizer`` argument that selects between ``"adam"``
(the default, matching the reference implementation) and ``"lbfgs"`` (a fast,
deterministic choice for the convex scaling objectives). ``lr`` and ``max_iter``
default to sensible per-optimizer values when left as ``None``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import torch
import torch.nn.functional as F

from ..utils.stopping import StoppingRule, normalize_optimizer
from ..utils.tensors import positive_finite

#: Floor applied to every fitted temperature (and the initial value).
_T_EPS = 1e-6
#: Upper cap applied to the initial stored temperature so float32 serialization stays finite.
_T_MAX = float(torch.finfo(torch.float32).max)
#: Safe float32 log-temperature bounds so ``exp(raw_t)`` never overflows during
#: L-BFGS strong-Wolfe line search (``exp(85) ~= 8.2e36 < float32.max``).
_RAW_T_MIN = -30.0
_RAW_T_MAX = 85.0


def resolve_optimizer(
    optimizer: str,
    lr: float | None,
    max_iter: int | None,
    *,
    adam_lr: float = 0.1,
    lbfgs_lr: float = 1.0,
    adam_max_iter: int = 200,
    lbfgs_max_iter: int = 100,
) -> tuple[str, float, int]:
    """Validate ``optimizer`` and fill ``lr`` / ``max_iter`` defaults.

    Returns the lowercased optimizer name and the resolved ``lr`` and
    ``max_iter`` so that they can be stored and reproduced on reload.

    Raises
    ------
    ValueError
        If ``optimizer`` is unknown, ``max_iter`` is not an integer, or the
        resolved ``max_iter`` is not strictly positive.
    """
    name = normalize_optimizer(optimizer)
    if max_iter is not None:
        try:  # operator.index accepts numpy integers
            if isinstance(max_iter, bool):
                raise TypeError
            max_iter = operator.index(max_iter)
        except TypeError:
            raise ValueError("max_iter must be an integer") from None
    if lr is None:
        resolved_lr = adam_lr if name == "adam" else lbfgs_lr
    else:
        resolved_lr = positive_finite(lr, "lr")
    resolved_iter = (
        (adam_max_iter if name == "adam" else lbfgs_max_iter) if max_iter is None else int(max_iter)
    )
    positive_finite(resolved_lr, "lr")
    if resolved_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {resolved_iter}")
    return name, resolved_lr, resolved_iter


@torch.enable_grad()
def minimize(
    optimizer: str,
    params: list[torch.Tensor],
    loss_fn: Callable[[], torch.Tensor],
    *,
    lr: float,
    max_iter: int,
    val_fn: Callable[[], torch.Tensor | float] | None = None,
    stopping: StoppingRule | None = None,
    adam_betas: tuple[float, float] = (0.9, 0.999),
) -> None:
    """Minimize ``loss_fn`` over ``params`` in place.

    ``loss_fn`` must return a scalar loss and must **not** call ``backward``
    (this helper handles gradients). For Adam the best iterate is restored at
    the end so a noisy final step never degrades the result: the iterate with
    the lowest training loss by default, or, when early stopping is active, the
    one with the lowest validation loss.

    Early stopping is active when both ``stopping`` and ``val_fn`` are given
    (Adam only). ``val_fn`` returns the validation loss for the current
    parameters and is evaluated without gradients after every step. Optimization
    ends once it has not improved by more than ``stopping.min_delta`` for
    ``stopping.patience`` consecutive iterations, and the learning rate is
    decayed on plateaus when ``stopping.lr_patience`` is set. Gradients are
    enabled inside this helper, so it also works under an outer
    ``torch.no_grad()``.
    """

    optimizer = normalize_optimizer(optimizer)

    def check_params(*, gradients: bool = False) -> None:
        for p in params:
            value = p.grad if gradients else p
            if value is not None and not torch.isfinite(value).all():
                raise ValueError("optimization produced non-finite parameters or gradients")

    def checked_loss() -> torch.Tensor:
        loss = loss_fn()
        if not torch.isfinite(loss):
            raise ValueError("optimization produced a non-finite loss")
        return loss

    check_params()
    if optimizer == "lbfgs":
        if params and params[0].dtype == torch.float64:
            lbfgs = torch.optim.LBFGS(
                params,
                lr=lr,
                max_iter=max_iter,
                tolerance_grad=1e-12,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )
        else:
            lbfgs = torch.optim.LBFGS(
                params, lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
            )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss = checked_loss()
            loss.backward()
            check_params(gradients=True)
            return loss

        try:
            lbfgs.step(closure)
        except RuntimeError as exc:
            if "overflow" in str(exc).lower():
                raise ValueError(
                    "optimization produced non-finite parameters or gradients"
                ) from exc
            raise
        check_params()
        with torch.no_grad():
            checked_loss()
        return

    rule = stopping if val_fn is not None else None
    adam = torch.optim.Adam(params, lr=lr, betas=adam_betas)
    scheduler = None
    if rule is not None and rule.lr_patience is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            adam, mode="min", factor=rule.lr_factor, patience=rule.lr_patience
        )

    def monitor() -> float:
        with torch.no_grad():
            value = float(val_fn() if rule is not None and val_fn is not None else checked_loss())
        if not math.isfinite(value):
            raise ValueError("optimization produced a non-finite monitored loss")
        return value

    if rule is None:
        # Without a monitored validation loss, evaluate the loss once per step:
        # the gradient pass at the current iterate also supplies its best-state
        # comparison, and one final pass evaluates the last step.
        best_loss = math.inf
        best_state = [p.detach().clone() for p in params]
        for _ in range(max_iter):
            adam.zero_grad()
            loss = checked_loss()
            value = float(loss.detach())
            if value < best_loss:
                best_loss = value
                best_state = [p.detach().clone() for p in params]
            loss.backward()
            check_params(gradients=True)
            adam.step()
            check_params()
        final_loss = monitor()
        if final_loss < best_loss:
            best_state = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, best in zip(params, best_state, strict=True):
                p.copy_(best)
        return

    best_loss = monitor()
    patience_best = best_loss
    best_state = [p.detach().clone() for p in params]
    stale = 0
    for _ in range(max_iter):
        adam.zero_grad()
        loss = checked_loss()
        loss.backward()
        check_params(gradients=True)
        adam.step()
        check_params()
        value = monitor()
        if value < best_loss:
            best_loss = value
            best_state = [p.detach().clone() for p in params]
        if rule is not None:
            if value < patience_best - rule.min_delta:
                patience_best = value
                stale = 0
            else:
                stale += 1
            if scheduler is not None:
                scheduler.step(value)
            if rule.patience is not None and stale >= rule.patience:
                break
    with torch.no_grad():
        for p, best in zip(params, best_state, strict=True):
            p.copy_(best)


def fit_temperature(
    z_flat: torch.Tensor,
    y_flat: torch.Tensor,
    *,
    init_temperature: float,
    optimizer: str,
    lr: float,
    max_iter: int,
    val: tuple[torch.Tensor, torch.Tensor] | None,
    stopping: StoppingRule | None,
) -> float:
    """Fit one scalar temperature by NLL and return it.

    ``val`` and ``stopping`` follow :func:`minimize`: validation NLL is
    monitored only when both are given.
    """
    init = max(init_temperature, _T_EPS)
    # Keep the starting point strictly inside the clamp interval because
    # torch.clamp has zero derivative at and beyond its exact endpoints.
    init_raw = max(_RAW_T_MIN + 1e-3, min(_RAW_T_MAX - 1e-3, math.log(init)))
    # Parameterise T = floor + exp(raw): for large T this behaves like log(T)
    # so extreme temperatures (e.g. near-uniform predictions) are reachable
    # within the default iteration budget, while the positive exp term keeps
    # the gradient non-zero near the documented floor (unlike a clamped log-T).
    # Evaluate L-BFGS in float64 (matching EnsembleTemperatureScaling) so
    # small-scale / underconfident logits do not stall on float32 ULP rounding.
    use_double = normalize_optimizer(optimizer) == "lbfgs"
    dtype = torch.float64 if use_double else torch.float32
    z_work = z_flat.double() if use_double else z_flat
    y_work = y_flat.double() if (use_double and y_flat.is_floating_point()) else y_flat
    raw_t = torch.tensor(init_raw, dtype=dtype, device=z_flat.device).requires_grad_(True)

    def temperature() -> torch.Tensor:
        return _T_EPS + torch.exp(raw_t.clamp(_RAW_T_MIN, _RAW_T_MAX))

    def loss_fn() -> torch.Tensor:
        return F.cross_entropy(z_work / temperature(), y_work)

    val_fn = None
    if val is not None:
        z_val, y_val = val
        z_val_work = z_val.double() if use_double else z_val
        y_val_work = y_val.double() if (use_double and y_val.is_floating_point()) else y_val

        def val_fn() -> torch.Tensor:
            return F.cross_entropy(z_val_work / temperature(), y_val_work)

    minimize(
        optimizer,
        [raw_t],
        loss_fn,
        lr=lr,
        max_iter=max_iter,
        val_fn=val_fn,
        stopping=stopping,
        adam_betas=(0.9, 0.9),
    )
    # ``_T_EPS`` is not exactly representable in float32; clamp the returned
    # Python float so the documented floor holds against the decimal literal.
    return max(float(temperature().detach().cpu().item()), _T_EPS)
