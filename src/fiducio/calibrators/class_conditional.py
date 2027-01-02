"""Class-conditional matrix scaling: CMS, argmax- and order-preserving variants.

These calibrators route each voxel to an expert affine map selected by the
uncalibrated top class, and operate in log-probability space. By default
(``independent_experts=False``, matching the paper) all experts are optimized
**jointly**: a single optimizer minimizes one cross-entropy loss over every
voxel at once (each voxel's contribution passing through its own expert's
affine map), plus a regularization term that is the *mean*, over all experts,
of the penalty on the affine map each expert induces in the common logit space
(matrix-scaling style off-diagonal / bias penalties). Setting
``independent_experts=True`` instead fits each expert in its own optimization
loop on only the voxels routed to it, which avoids experts with few routed
voxels being dominated by the joint loss, at the cost of ``C`` times the
optimizer work. Optional validation-based early stopping (``patience`` /
``lr_patience``, see :class:`fiducio.Calibrator`) monitors the validation NLL
over all voxels (joint) or over the validation voxels routed to each expert
(independent; an expert with none of them runs to ``max_iter``).

* :class:`ClassConditionalMatrixScaling` (CMS) – an unconstrained affine map per
  expert.
* :class:`ArgmaxPreservingMatrixScaling` (CMSAP) – guarantees the calibrated
  argmax equals the uncalibrated argmax.
* :class:`OrderPreservingMatrixScaling` (CMSOP) – guarantees the full class
  ranking is preserved.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from ..base import Calibrator, DeviceLike
from ..registry import register_calibrator
from ..utils import class_last_flatten, restore_class_first
from ..utils.tensors import inverse_softplus, positive_finite
from ._optim import minimize, resolve_optimizer


class _ClassConditionalBase(Calibrator):
    """Shared implementation for class-conditional matrix scaling calibrators.

    Regularization is the mean, over experts, of the matrix-scaling penalty on
    each expert's induced affine map:
    ``lambda_reg * mean(off-diagonal W^2) + mu_reg * mean(bias^2)``. Both terms
    are means, matching Kull et al.'s (2019) normalized ODIR (their code with
    ``reg_norm=True``); values from un-normalized settings are not transferable.
    """

    _input_space = "logprobs"
    #: whether expert parameters are mapped through softplus to be positive.
    _positive_params: bool = False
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
        independent_experts: bool = False,
        init_alpha: float = 1.0,
        init_floor: float = 1e-6,
        input_type: str = "logits",
        ignore_index: int = -100,
        device: DeviceLike | None = None,
    ) -> None:
        super().__init__(input_type=input_type, ignore_index=ignore_index, device=device)
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(
            optimizer, lr, max_iter, adam_lr=1e-2
        )
        self._init_stopping(self.optimizer, patience, min_delta, lr_patience, lr_factor)
        self.lambda_reg = positive_finite(lambda_reg, "lambda_reg", allow_zero=True)
        self.mu_reg = positive_finite(mu_reg, "mu_reg", allow_zero=True)
        if not isinstance(independent_experts, bool):
            raise ValueError("independent_experts must be a bool")
        self.independent_experts = independent_experts
        self.init_alpha = positive_finite(init_alpha, "init_alpha")
        self.init_floor = positive_finite(init_floor, "init_floor")
        self._raw_b: torch.Tensor | None = None  # (C, K, K) or (C, C, C)
        self._raw_mu: torch.Tensor | None = None  # (C, K) or (C, C)

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        self.lambda_reg = positive_finite(self.lambda_reg, "lambda_reg", allow_zero=True)
        self.mu_reg = positive_finite(self.mu_reg, "mu_reg", allow_zero=True)
        self.init_alpha = positive_finite(self.init_alpha, "init_alpha")
        self.init_floor = positive_finite(self.init_floor, "init_floor")
        if not isinstance(self.independent_experts, bool):
            raise ValueError("independent_experts must be a bool")
        self.optimizer, self.lr, self.max_iter = resolve_optimizer(
            self.optimizer, self.lr, self.max_iter, adam_lr=1e-2
        )

    # ------------------------------------------------------- parameter helpers

    def _matrix_dim(self, num_classes: int) -> int:
        """Per-expert square matrix size (``C-1`` for AP/OP, ``C`` for CMS)."""
        raise NotImplementedError

    def _init_params(self, num_classes: int) -> None:
        c = int(num_classes)
        k = self._matrix_dim(c)
        if self._positive_params:
            raw_floor = inverse_softplus(self.init_floor, self.device).item()
            raw_alpha = inverse_softplus(max(self.init_alpha, self.init_floor), self.device).item()
            raw_mu = torch.full((c, k), raw_floor, dtype=torch.float32, device=self.device)
            raw_b = torch.full((c, k, k), raw_floor, dtype=torch.float32, device=self.device)
            eye = torch.eye(k, dtype=torch.bool, device=self.device)
            raw_b[:, eye] = raw_alpha
        else:
            raw_mu = torch.zeros((c, k), dtype=torch.float32, device=self.device)
            raw_b = (
                torch.eye(k, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(c, 1, 1)
            )
        self._raw_b = raw_b
        self._raw_mu = raw_mu

    def _positive(self, raw: torch.Tensor) -> torch.Tensor:
        return F.softplus(raw) if self._positive_params else raw

    @staticmethod
    @lru_cache(maxsize=64)
    @torch.inference_mode(False)
    def _competitor_indices(num_classes: int, device: torch.device) -> torch.Tensor:
        base = torch.arange(num_classes, device=device)
        return torch.stack([base[base != c] for c in range(num_classes)], dim=0)

    @staticmethod
    def _class_groups(top: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, list[int]]:
        """Stable row order grouped by top class and the per-class counts."""
        order = torch.argsort(top, stable=True)
        counts = torch.bincount(top, minlength=num_classes).tolist()
        return order, counts

    # ------------------------------------------------------ per-expert forward

    def _expert_logits(
        self, logp_rows: torch.Tensor, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> torch.Tensor:
        """Map log-probabilities routed to ``expert`` to calibrated logits."""
        raise NotImplementedError

    def _logit_affine(
        self, num_classes: int, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Affine map ``(A, b)`` induced in the common logit space."""
        raise NotImplementedError

    @staticmethod
    def _ms_regularization(
        matrix: torch.Tensor, bias: torch.Tensor, lambda_reg: float, mu_reg: float
    ) -> torch.Tensor:
        reg = matrix.new_zeros(())
        c = int(matrix.shape[-1])
        if lambda_reg > 0 and c > 1:
            off = ~torch.eye(c, dtype=torch.bool, device=matrix.device)
            reg = reg + lambda_reg * matrix[off].square().mean()
        if mu_reg > 0:
            reg = reg + mu_reg * bias.square().mean()
        return reg

    def _regularization_terms(
        self, raw_b: torch.Tensor, raw_mu: torch.Tensor, num_classes: int
    ) -> torch.Tensor:
        """Mean regularisation over all experts (fallback per-expert loop)."""
        reg_terms = []
        for c in range(num_classes):
            bp = self._positive(raw_b[c])
            mup = self._positive(raw_mu[c])
            affine_a, affine_b = self._logit_affine(num_classes, c, bp, mup)
            reg_terms.append(
                self._ms_regularization(affine_a, affine_b, self.lambda_reg, self.mu_reg)
            )
        return torch.stack(reg_terms).mean()

    # --------------------------------------------------------------- fit / map

    def _fit_core(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
        self._init_params(num_classes)
        assert self._raw_b is not None and self._raw_mu is not None
        if self.independent_experts:
            self._fit_independent(z_flat, y_flat, num_classes)
        else:
            self._fit_joint(z_flat, y_flat, num_classes)

    def _fit_joint(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
        """Optimize all experts together in a single loss (the paper's method)."""
        assert self._raw_b is not None and self._raw_mu is not None
        raw_b = self._raw_b.clone().requires_grad_(True)
        raw_mu = self._raw_mu.clone().requires_grad_(True)
        use_reg = self.lambda_reg > 0 or self.mu_reg > 0

        def loss_fn(raw_b: torch.Tensor = raw_b, raw_mu: torch.Tensor = raw_mu) -> torch.Tensor:
            logits = self._route(z_flat, num_classes, raw_b=raw_b, raw_mu=raw_mu)
            data_loss = F.cross_entropy(logits, y_flat)
            if not use_reg:
                return data_loss
            return data_loss + self._regularization_terms(raw_b, raw_mu, num_classes)

        val_fn = None
        if self._val is not None:
            z_val, y_val = self._val

            def val_fn() -> torch.Tensor:
                val_logits = self._route(z_val, num_classes, raw_b=raw_b, raw_mu=raw_mu)
                return F.cross_entropy(val_logits, y_val)

        minimize(
            self.optimizer,
            [raw_b, raw_mu],
            loss_fn,
            lr=self.lr,
            max_iter=self.max_iter,
            val_fn=val_fn,
            stopping=self._stopping,
        )
        self._raw_b = raw_b.detach()
        self._raw_mu = raw_mu.detach()

    def _fit_independent(
        self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int
    ) -> None:
        """Optimize each expert in its own loop, on only the voxels routed to it."""
        assert self._raw_b is not None and self._raw_mu is not None
        use_reg = self.lambda_reg > 0 or self.mu_reg > 0
        top = torch.argmax(z_flat, dim=1)
        order, counts = self._class_groups(top, num_classes)
        val_order: torch.Tensor | None = None
        val_counts: list[int] = [0] * num_classes
        if self._val is not None:
            z_val, y_val = self._val
            val_top = torch.argmax(z_val, dim=1)
            val_order, val_counts = self._class_groups(val_top, num_classes)
        start = 0
        val_start = 0
        for c, count in enumerate(counts):
            idx = order[start : start + count]
            start += count
            val_count = val_counts[c]
            val_idx = (
                val_order[val_start : val_start + val_count]
                if val_order is not None and val_count > 0
                else None
            )
            val_start += val_count
            if count == 0:
                continue
            rows = z_flat.index_select(0, idx)
            targets = y_flat.index_select(0, idx)
            b_c = self._raw_b[c].clone().requires_grad_(True)
            mu_c = self._raw_mu[c].clone().requires_grad_(True)

            def loss_fn(
                b_c: torch.Tensor = b_c,
                mu_c: torch.Tensor = mu_c,
                c: int = c,
                rows: torch.Tensor = rows,
                targets: torch.Tensor = targets,
            ) -> torch.Tensor:
                bp = self._positive(b_c)
                mup = self._positive(mu_c)
                logits = self._expert_logits(rows, c, bp, mup)
                data_loss = F.cross_entropy(logits, targets)
                if not use_reg:
                    return data_loss
                affine_a, affine_b = self._logit_affine(num_classes, c, bp, mup)
                return data_loss + self._ms_regularization(
                    affine_a, affine_b, self.lambda_reg, self.mu_reg
                )

            val_fn = None
            if self._val is not None and val_idx is not None:
                z_val, y_val = self._val
                val_rows = z_val.index_select(0, val_idx)
                val_targets = y_val.index_select(0, val_idx)

                def val_fn(
                    b_c: torch.Tensor = b_c,
                    mu_c: torch.Tensor = mu_c,
                    c: int = c,
                    val_rows: torch.Tensor = val_rows,
                    val_targets: torch.Tensor = val_targets,
                ) -> torch.Tensor:
                    val_logits = self._expert_logits(
                        val_rows, c, self._positive(b_c), self._positive(mu_c)
                    )
                    return F.cross_entropy(val_logits, val_targets)

            minimize(
                self.optimizer,
                [b_c, mu_c],
                loss_fn,
                lr=self.lr,
                max_iter=self.max_iter,
                val_fn=val_fn,
                stopping=self._stopping,
            )
            self._raw_b[c] = b_c.detach()
            self._raw_mu[c] = mu_c.detach()

    def _route(
        self,
        logp_flat: torch.Tensor,
        num_classes: int,
        *,
        raw_b: torch.Tensor | None = None,
        raw_mu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route each row to its top-class expert; ``raw_b``/``raw_mu`` default to fitted state."""
        raw_b = self._raw_b if raw_b is None else raw_b
        raw_mu = self._raw_mu if raw_mu is None else raw_mu
        assert raw_b is not None and raw_mu is not None
        top = torch.argmax(logp_flat, dim=1)
        order, counts = self._class_groups(top, num_classes)
        out = torch.empty_like(logp_flat)
        start = 0
        for c, count in enumerate(counts):
            if count == 0:
                continue
            idx = order[start : start + count]
            start += count
            rows = logp_flat.index_select(0, idx)
            bp = self._positive(raw_b[c])
            mup = self._positive(raw_mu[c])
            out.index_copy_(0, idx, self._expert_logits(rows, c, bp, mup))
        return out

    def _map_logits(self, canonical: torch.Tensor) -> torch.Tensor:
        flat, shape = class_last_flatten(canonical)
        out = self._route(flat, shape[1])
        return restore_class_first(out, shape)

    # ------------------------------------------------------------- persistence

    def _constructor_config(self) -> dict[str, Any]:
        return {
            **self._optimizer_config(),
            "lambda_reg": self.lambda_reg,
            "mu_reg": self.mu_reg,
            "independent_experts": self.independent_experts,
            "init_alpha": self.init_alpha,
            "init_floor": self.init_floor,
        }

    def _get_state(self) -> dict[str, Any]:
        return {"raw_b": self._raw_b, "raw_mu": self._raw_mu}

    def _set_state(self, state: dict[str, Any]) -> None:
        raw_b = state.get("raw_b")
        raw_mu = state.get("raw_mu")
        self._raw_b = None if raw_b is None else torch.as_tensor(raw_b, device=self.device).float()
        self._raw_mu = (
            None if raw_mu is None else torch.as_tensor(raw_mu, device=self.device).float()
        )


@register_calibrator("class_conditional_matrix_scaling")
class ClassConditionalMatrixScaling(_ClassConditionalBase):
    """Class-conditional matrix scaling (CMS).

    One unconstrained affine map ``A_c log p + b_c`` per uncalibrated top class
    ``c``. Unlike the preserving variants it may change the argmax. Off-diagonal
    and bias L2 regularization (``lambda_reg`` / ``mu_reg``) penalize class mixing
    and bias, leaving the diagonal unpenalized. Experts are optimized jointly by default; set
    ``independent_experts=True`` to fit each one in its own optimization loop.
    """

    _positive_params = False

    def _matrix_dim(self, num_classes: int) -> int:
        return int(num_classes)

    def _expert_logits(
        self, logp_rows: torch.Tensor, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> torch.Tensor:
        return logp_rows.matmul(b_c) + mu_c

    def _logit_affine(
        self, num_classes: int, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return b_c, mu_c

    def _regularization_terms(
        self, raw_b: torch.Tensor, raw_mu: torch.Tensor, num_classes: int
    ) -> torch.Tensor:
        if self.lambda_reg == 0 and self.mu_reg == 0:
            return raw_b.new_zeros(())
        bp = self._positive(raw_b)
        mup = self._positive(raw_mu)
        reg = bp.new_zeros(())
        c = int(num_classes)
        if self.lambda_reg > 0 and c > 1:
            off = ~torch.eye(c, dtype=torch.bool, device=bp.device)
            reg = reg + self.lambda_reg * bp[..., off].square().mean()
        if self.mu_reg > 0:
            reg = reg + self.mu_reg * mup.square().mean()
        return reg


@register_calibrator("argmax_preserving_matrix_scaling")
class ArgmaxPreservingMatrixScaling(_ClassConditionalBase):
    """Argmax-preserving class-conditional matrix scaling (CMSAP).

    Parameterised through non-negative margins between the top class and its
    competitors, which guarantees the calibrated argmax equals the uncalibrated
    argmax in exact arithmetic; floating-point ties and rounding can change it.
    Experts are optimized jointly by default; set
    ``independent_experts=True`` to fit each one in its own optimization loop.
    """

    _positive_params = True

    def _matrix_dim(self, num_classes: int) -> int:
        return int(num_classes) - 1

    def _expert_logits(
        self, logp_rows: torch.Tensor, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> torch.Tensor:
        c = int(logp_rows.shape[1])
        comp = self._competitor_indices(c, logp_rows.device)[expert]
        margins = (logp_rows[:, expert : expert + 1] - logp_rows.index_select(1, comp)).clamp_min(
            0.0
        )
        tilde = margins.matmul(b_c.t()) + mu_c
        out = torch.zeros_like(logp_rows)
        out[:, comp] = -tilde
        return out

    def _logit_affine(
        self, num_classes: int, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = int(num_classes)
        dtype, device = b_c.dtype, b_c.device
        comp = self._competitor_indices(c, device)[expert]
        a_mat = torch.zeros((c, c), dtype=dtype, device=device)
        a_mat[expert, expert] = 1.0
        a_mat[expert, comp] = 1.0 - b_c.sum(dim=1)
        a_mat[comp[:, None], comp[None, :]] = b_c.t()
        bias = torch.zeros(c, dtype=dtype, device=device)
        bias[comp] = -mu_c
        return a_mat, bias

    def _regularization_terms(
        self, raw_b: torch.Tensor, raw_mu: torch.Tensor, num_classes: int
    ) -> torch.Tensor:
        if self.lambda_reg == 0 and self.mu_reg == 0:
            return raw_b.new_zeros(())
        c = int(num_classes)
        device = raw_b.device
        bp = self._positive(raw_b)
        mup = self._positive(raw_mu)
        comp = self._competitor_indices(c, device)
        experts = torch.arange(c, device=device)
        a_mat = bp.new_zeros((c, c, c))
        a_mat[experts[:, None, None], comp[:, :, None], comp[:, None, :]] = bp.transpose(1, 2)
        a_mat[experts[:, None], experts[:, None], comp] = 1.0 - bp.sum(dim=2)
        a_mat[experts, experts, experts] = 1.0
        reg = bp.new_zeros(())
        if self.lambda_reg > 0 and c > 1:
            off = ~torch.eye(c, dtype=torch.bool, device=device)
            reg = reg + self.lambda_reg * a_mat[:, off].square().mean()
        if self.mu_reg > 0:
            bias = bp.new_zeros((c, c))
            bias[experts[:, None], comp] = -mup
            reg = reg + self.mu_reg * bias.square().mean()
        return reg


@register_calibrator("order_preserving_matrix_scaling")
class OrderPreservingMatrixScaling(_ClassConditionalBase):
    """Order-preserving class-conditional matrix scaling (CMSOP).

    Parameterised through non-negative gaps between consecutively ranked
    classes, which guarantees the full class ranking is preserved for every
    voxel in exact arithmetic, subject to floating-point ties and rounding.
    With ``input_type='probs'``, probabilities are floored at ``1e-12`` before
    mapping (see ``safe_log``), so smaller scores are tied and
    their relative order is not preserved. Experts are optimized jointly by
    default; set
    ``independent_experts=True`` to fit each one in its own optimization loop.
    """

    _positive_params = True

    def _matrix_dim(self, num_classes: int) -> int:
        return int(num_classes) - 1

    def _expert_logits(
        self, logp_rows: torch.Tensor, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> torch.Tensor:
        sorted_logp, perm = torch.sort(logp_rows, dim=1, descending=True, stable=True)
        margins = (sorted_logp[:, :-1] - sorted_logp[:, 1:]).clamp_min(0.0)
        tilde = margins.matmul(b_c.t()) + mu_c
        h_sorted = torch.zeros_like(logp_rows)
        h_sorted[:, 1:] = -torch.cumsum(tilde, dim=1)
        out = torch.zeros_like(h_sorted)
        out.scatter_(1, perm, h_sorted)
        return out

    def _logit_affine(
        self, num_classes: int, expert: int, b_c: torch.Tensor, mu_c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = int(num_classes)
        k = c - 1
        l_mat = torch.cat([b_c.new_zeros((1, k)), b_c.cumsum(dim=0)], dim=0)
        p_mat = b_c.new_zeros((c, c))
        p_mat[:, :k] += l_mat
        p_mat[:, 1:] -= l_mat
        a_mat = -p_mat.t()
        a_mat[0, :] += 1.0
        bias = -torch.cat([mu_c.new_zeros(1), mu_c.cumsum(dim=0)], dim=0)
        return a_mat, bias

    def _regularization_terms(
        self, raw_b: torch.Tensor, raw_mu: torch.Tensor, num_classes: int
    ) -> torch.Tensor:
        if self.lambda_reg == 0 and self.mu_reg == 0:
            return raw_b.new_zeros(())
        c = int(num_classes)
        k = c - 1
        device = raw_b.device
        bp = self._positive(raw_b)
        mup = self._positive(raw_mu)
        cum = bp.cumsum(dim=1)
        l_mat = torch.cat([bp.new_zeros((c, 1, k)), cum], dim=1)
        p_mat = bp.new_zeros((c, c, c))
        p_mat[:, :, :k] += l_mat
        p_mat[:, :, 1:] -= l_mat
        a_mat = -p_mat.transpose(1, 2)
        a_mat[:, 0, :] += 1.0
        reg = bp.new_zeros(())
        if self.lambda_reg > 0 and c > 1:
            off = ~torch.eye(c, dtype=torch.bool, device=device)
            reg = reg + self.lambda_reg * a_mat[:, off].square().mean()
        if self.mu_reg > 0:
            bias = -torch.cat([mup.new_zeros((c, 1)), mup.cumsum(dim=1)], dim=1)
            reg = reg + self.mu_reg * bias.square().mean()
        return reg
