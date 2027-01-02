"""Temperature scaling calibrator."""

from __future__ import annotations

from typing import Any

import torch

from ..base import Calibrator, DeviceLike
from ..registry import register_calibrator
from ..utils.tensors import positive_finite
from ._optim import _T_EPS, _T_MAX, fit_temperature, resolve_optimizer


@register_calibrator("temperature_scaling")
class TemperatureScaling(Calibrator):
    """Temperature scaling: ``softmax(z / T)`` with a single scalar ``T > 0``.

    The simplest post-hoc calibrator. It preserves class ordering in exact
    arithmetic; floating-point ties and rounding can change an argmax.

    The temperature is constrained to ``[1e-6, inf)``: a smaller
    ``init_temperature`` is raised to ``1e-6`` and fitting cannot return below
    that floor. Fitting parameterises ``T = 1e-6 + exp(raw)``, which behaves
    like ``log(T)`` for large temperatures, so extreme optima (very large
    temperatures on noisy labels) remain reachable within the default iteration
    budget while the gradient stays non-zero near the floor.

    Parameters
    ----------
    init_temperature:
        Initial temperature (must be positive).
    optimizer:
        ``"lbfgs"`` or ``"adam"``. Defaults to ``None``, which resolves to
        ``"lbfgs"`` (fast and exact for this 1-D unimodal objective, convex in
        ``1/T``), or to
        ``"adam"`` when ``patience`` or ``lr_patience`` is given. Passing
        ``optimizer="lbfgs"`` explicitly together with early stopping still
        raises ``ValueError``.
    lr:
        Learning rate. Defaults to ``1.0`` (L-BFGS) or ``0.1`` (Adam).
    max_iter:
        Maximum optimizer iterations. Defaults to ``100`` (L-BFGS) or ``200``
        (Adam).
    patience, min_delta, lr_patience, lr_factor:
        Optional validation-based early stopping (Adam only), see
        :class:`fiducio.Calibrator`. ``fit`` then requires ``val_predictions``
        and ``val_targets`` (or ``val_loader`` in :meth:`fit_loader`).
    input_type, ignore_index, device:
        See :class:`fiducio.Calibrator`.

    References
    ----------
    Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML.
    """

    _input_space = "logits"
    _stopping_config = True

    def __init__(
        self,
        *,
        init_temperature: float = 1.0,
        optimizer: str | None = None,
        lr: float | None = None,
        max_iter: int | None = None,
        patience: int | None = None,
        min_delta: float = 0.0,
        lr_patience: int | None = None,
        lr_factor: float = 0.1,
        input_type: str = "logits",
        ignore_index: int = -100,
        device: DeviceLike | None = None,
    ) -> None:
        super().__init__(input_type=input_type, ignore_index=ignore_index, device=device)
        self.init_temperature = positive_finite(init_temperature, "init_temperature")
        self._explicit_optimizer = optimizer is not None
        self._explicit_lr = lr is not None
        self._explicit_max_iter = max_iter is not None
        if optimizer is None:
            resolved_optimizer = (
                "adam" if (patience is not None or lr_patience is not None) else "lbfgs"
            )
        else:
            resolved_optimizer = optimizer
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(resolved_optimizer, lr, max_iter)
        self._default_lr = self.lr
        self._default_max_iter = self.max_iter
        self._init_stopping(self.optimizer, patience, min_delta, lr_patience, lr_factor)
        self.temperature: float = min(max(float(init_temperature), _T_EPS), _T_MAX)

    def _refresh_stopping(self) -> None:
        if (
            not self._explicit_optimizer
            and self.optimizer == "lbfgs"
            and (self.patience is not None or self.lr_patience is not None)
        ):
            lr = None if (not self._explicit_lr and self.lr == self._default_lr) else self.lr
            max_iter = (
                None
                if (not self._explicit_max_iter and self.max_iter == self._default_max_iter)
                else self.max_iter
            )
            opt, resolved_lr, resolved_iter = resolve_optimizer("adam", lr, max_iter)
            self._init_stopping(
                opt, self.patience, self.min_delta, self.lr_patience, self.lr_factor
            )
            self.optimizer, self.lr, self.max_iter = opt, resolved_lr, resolved_iter
            return
        super()._refresh_stopping()

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        self.init_temperature = positive_finite(self.init_temperature, "init_temperature")
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(
            self.optimizer, self.lr, self.max_iter
        )

    def _fit_core(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
        self.temperature = fit_temperature(
            z_flat,
            y_flat,
            init_temperature=self.init_temperature,
            optimizer=self.optimizer,
            lr=self.lr,
            max_iter=self.max_iter,
            val=self._val,
            stopping=self._stopping,
        )

    def _map_logits(self, canonical: torch.Tensor) -> torch.Tensor:
        temperature = max(self.temperature, _T_EPS)
        return canonical / temperature

    def _constructor_config(self) -> dict[str, Any]:
        return {"init_temperature": self.init_temperature, **self._optimizer_config()}

    def _get_state(self) -> dict[str, Any]:
        return {"temperature": torch.tensor(float(self.temperature), dtype=torch.float32)}

    def _set_state(self, state: dict[str, Any]) -> None:
        value = state.get("temperature")
        if value is not None:
            self.temperature = max(float(torch.as_tensor(value).item()), _T_EPS)
