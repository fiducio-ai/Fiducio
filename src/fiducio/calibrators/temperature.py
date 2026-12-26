"""Temperature scaling calibrator."""

from __future__ import annotations

from typing import Any

import torch

from ..base import Calibrator, DeviceLike
from ..registry import register_calibrator
from ..utils.tensors import positive_finite
from ._optim import _T_EPS, fit_temperature, resolve_optimizer


@register_calibrator("temperature_scaling")
class TemperatureScaling(Calibrator):
    """Temperature scaling: ``softmax(z / T)`` with a single scalar ``T > 0``.

    The simplest post-hoc calibrator. It preserves class ordering in exact
    arithmetic; floating-point ties and rounding can change an argmax.

    The temperature is constrained to ``[1e-6, inf)``: a smaller
    ``init_temperature`` is raised to ``1e-6`` and fitting cannot return below
    that floor. Fitting parameterises ``T = 1e-6 + exp(raw)``, which behaves
    like ``log(T)`` for large temperatures, so extreme optima (very large
    temperatures on noisy labels) remain reachable within the default Adam
    budget while the gradient stays non-zero near the floor.

    Parameters
    ----------
    init_temperature:
        Initial temperature (must be positive).
    optimizer:
        ``"adam"`` (default) or ``"lbfgs"``.
    lr:
        Learning rate. Defaults to ``0.1`` (Adam) or ``1.0`` (L-BFGS).
    max_iter:
        Maximum optimizer iterations. Defaults to ``200`` (Adam) or ``100``
        (L-BFGS).
    patience, min_delta, lr_patience, lr_factor:
        Optional validation-based early stopping (Adam only), see
        :class:`fiducio.Calibrator`. ``fit`` then requires ``val_predictions``
        and ``val_targets``.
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
        optimizer: str = "adam",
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
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(optimizer, lr, max_iter)
        self._init_stopping(self.optimizer, patience, min_delta, lr_patience, lr_factor)
        self.temperature: float = max(float(init_temperature), _T_EPS)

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
