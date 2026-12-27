"""Shared affine-map calibrator base (vector / matrix / Dirichlet scaling)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..base import Calibrator, DeviceLike
from ..utils import class_last_flatten, restore_class_first
from ..utils.tensors import positive_finite
from ._optim import minimize, resolve_optimizer


class _AffineCalibrator(Calibrator):
    r"""Affine calibration ``softmax(W z + b)`` on a canonical representation.

    Subclasses pick the parameterisation through ``_mode``:

    * ``"diagonal"`` – ``W = diag(w)`` (vector scaling);
    * ``"matrix"`` – full ``W`` (matrix scaling / Dirichlet calibration);
    * ``"matrix_ti"`` – full ``W`` constrained so each row has the same sum, which
      makes the map invariant to adding a constant to all input logits. The
      common row sum itself only shifts every output logit of a voxel by the
      same amount, so it does not change the probabilities.

    ``z`` is the canonical representation produced by the base class (logits for
    scaling methods, log-probabilities for Dirichlet calibration).

    The regularizer penalizes the off-diagonal entries of the weight matrix and the
    bias:

    .. math:: \lambda_\mathrm{reg}\,\mathrm{mean}(W_\mathrm{off}^2)
              + \mu_\mathrm{reg}\,\mathrm{mean}(b^2)

    (for diagonal scaling the squared deviation from one is penalized instead).
    Both terms are means, matching Kull et al.'s (2019) normalized ODIR
    (their code with ``reg_norm=True``); values from un-normalized settings are
    not transferable.
    """

    _mode: str = "matrix"
    _stopping_config = True

    def __init__(
        self,
        *,
        optimizer: str = "adam",
        lr: float | None = None,
        max_iter: int | None = None,
        patience: int | None = None,
        min_delta: float = 0.0,
        lr_patience: int | None = None,
        lr_factor: float = 0.1,
        lambda_reg: float = 0.0,
        mu_reg: float = 0.0,
        input_type: str = "logits",
        ignore_index: int = -100,
        device: DeviceLike | None = None,
    ) -> None:
        super().__init__(input_type=input_type, ignore_index=ignore_index, device=device)
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(optimizer, lr, max_iter)
        self._init_stopping(self.optimizer, patience, min_delta, lr_patience, lr_factor)
        self.lambda_reg = positive_finite(lambda_reg, "lambda_reg", allow_zero=True)
        self.mu_reg = positive_finite(mu_reg, "mu_reg", allow_zero=True)
        self._weight: torch.Tensor | None = None  # (C, C) or (C,) for diagonal
        self._bias: torch.Tensor | None = None  # (C,)
        self._row_sum: torch.Tensor | None = None

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        self.lambda_reg = positive_finite(self.lambda_reg, "lambda_reg", allow_zero=True)
        self.mu_reg = positive_finite(self.mu_reg, "mu_reg", allow_zero=True)
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(
            self.optimizer, self.lr, self.max_iter
        )

    # --------------------------------------------------------------- internals

    def _init_params(self, num_classes: int) -> None:
        c = int(num_classes)
        # Parameters are float32 regardless of torch's global default dtype.
        dtype = torch.float32
        self._row_sum = None
        if self._mode == "diagonal":
            self._weight = torch.ones(c, dtype=dtype, device=self.device)
        elif self._mode == "matrix_ti":
            self._weight = torch.eye(c, dtype=dtype, device=self.device)[:, :-1]
            self._row_sum = torch.tensor(1.0, dtype=dtype, device=self.device)
        else:
            self._weight = torch.eye(c, dtype=dtype, device=self.device)
        self._bias = torch.zeros(c, dtype=dtype, device=self.device)

    def _effective_weight(self) -> torch.Tensor:
        assert self._weight is not None
        if self._mode == "matrix_ti":
            if self._row_sum is not None:
                last = self._row_sum - self._weight.sum(dim=1, keepdim=True)
                return torch.cat((self._weight, last), dim=1)
            # Pre-release checkpoints stored a full, row-centered matrix.
            return self._weight - self._weight.mean(dim=1, keepdim=True)
        return self._weight

    def _apply_flat(self, z_flat: torch.Tensor) -> torch.Tensor:
        assert self._bias is not None
        if self._mode == "diagonal":
            assert self._weight is not None
            return z_flat * self._weight + self._bias
        weight = self._effective_weight()
        return z_flat.matmul(weight.t()) + self._bias

    def _regularization(self) -> torch.Tensor:
        assert self._weight is not None and self._bias is not None
        reg = self._weight.new_zeros(())
        if self._mode == "diagonal":
            if self.lambda_reg > 0:
                reg = reg + self.lambda_reg * (self._weight - 1.0).square().mean()
        else:
            weight = self._effective_weight()
            c = weight.shape[-1]
            if self.lambda_reg > 0 and c > 1:
                off = ~torch.eye(c, dtype=torch.bool, device=weight.device)
                reg = reg + self.lambda_reg * weight[off].square().mean()
        if self.mu_reg > 0:
            reg = reg + self.mu_reg * self._bias.square().mean()
        return reg

    def _fit_core(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
        self._init_params(num_classes)
        assert self._weight is not None and self._bias is not None
        params = [self._weight.requires_grad_(True), self._bias.requires_grad_(True)]
        if self._row_sum is not None:
            params.append(self._row_sum.requires_grad_(True))

        def loss_fn() -> torch.Tensor:
            logits = self._apply_flat(z_flat)
            return F.cross_entropy(logits, y_flat) + self._regularization()

        val_fn = None
        if self._val is not None:
            z_val, y_val = self._val

            def val_fn() -> torch.Tensor:
                return F.cross_entropy(self._apply_flat(z_val), y_val)

        minimize(
            self.optimizer,
            params,
            loss_fn,
            lr=self.lr,
            max_iter=self.max_iter,
            val_fn=val_fn,
            stopping=self._stopping,
        )
        self._weight = self._weight.detach()
        self._bias = self._bias.detach()
        if self._row_sum is not None:
            self._row_sum = self._row_sum.detach()

    def _map_logits(self, canonical: torch.Tensor) -> torch.Tensor:
        flat, shape = class_last_flatten(canonical)
        out = self._apply_flat(flat)
        return restore_class_first(out, shape)

    # ------------------------------------------------------------- persistence

    def _constructor_config(self) -> dict[str, Any]:
        return {
            **self._optimizer_config(),
            "lambda_reg": self.lambda_reg,
            "mu_reg": self.mu_reg,
        }

    def _get_state(self) -> dict[str, Any]:
        return {"weight": self._weight, "bias": self._bias, "row_sum": self._row_sum}

    def _set_state(self, state: dict[str, Any]) -> None:
        weight = state.get("weight")
        bias = state.get("bias")
        self._weight = (
            None if weight is None else torch.as_tensor(weight, device=self.device).float()
        )
        self._bias = None if bias is None else torch.as_tensor(bias, device=self.device).float()
        row_sum = state.get("row_sum")
        self._row_sum = (
            None if row_sum is None else torch.as_tensor(row_sum, device=self.device).float()
        )
