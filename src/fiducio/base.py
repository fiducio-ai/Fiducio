"""Base class and shared machinery for all Fiducio calibrators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F

from .sampling import (
    _validate_model_and_loader,
    _validate_positive_int,
    _validate_sampling_args,
    collect_voxel_sample,
)
from .utils import (
    flatten_valid,
    resolve_device,
    safe_log,
    to_tensor,
    validate_ignore_index,
    validate_predictions,
    validate_targets,
)
from .utils.stopping import StoppingRule, resolve_stopping, validate_stopping_values
from .utils.tensors import prepare_targets, validation_positions

DeviceLike = str | torch.device

#: Transform maps at most this many score elements at a time (16 MiB in
#: float32) so peak memory follows the chunk, not the volume. Maps are voxelwise.
_CHUNK_ELEMS = 1 << 22


class NotFittedError(RuntimeError):
    """Raised when ``transform`` is called before ``fit``."""


class Calibrator(ABC):
    """Abstract base class for post-hoc segmentation calibrators.

    All calibrators share the same interface and tensor convention:

    * **predictions** are channel-first, class axis at dimension 1
      (``(B, C, *spatial)``; ``(N, C)`` is also accepted);
    * **targets** are integer labels ``(B, *spatial)`` or floating class
      distributions ``(B, C, *spatial)``, including mean human responses;
    * **mask**, when given, is ``(B, *spatial)`` with ``True`` for valid voxels.

    Inputs may be raw ``logits`` or normalised ``probs`` (see ``input_type``).
    ``transform`` and ``predict_proba`` always return calibrated *probabilities*
    of the same shape as the input.

    Parameters
    ----------
    input_type:
        ``"logits"`` (default) if predictions are unnormalised scores, or
        ``"probs"`` if they are probabilities that sum to 1 along the class axis.
    ignore_index:
        Label value excluded from fitting (default ``-100``).
    device:
        Computation device. Defaults to CPU; pass ``"cuda"`` for a GPU.

    Notes
    -----
    Calibrators fitted by gradient descent also accept, as
    keyword-only constructor arguments, an optional validation-based early
    stopping rule (Adam only):

    * ``patience`` -- stop after this many iterations without the validation
      NLL improving by more than ``min_delta`` (default ``0.0``);
    * ``lr_patience`` / ``lr_factor`` -- multiply the learning rate by
      ``lr_factor`` (default ``0.1``) after ``lr_patience`` iterations without
      improvement (``ReduceLROnPlateau``).

    Setting either requires ``val_predictions`` / ``val_targets`` in :meth:`fit`;
    the iterate with the best validation NLL is kept. With ``max_iter`` acting as
    an upper bound, this reproduces only the Adam + validation-NLL early-stopping
    recipe; the paper's case batching, class weighting, schedules, clipping and
    hyperparameter search are not part of the library.
    """

    #: Stable id assigned by :func:`fiducio.registry.register_calibrator`.
    calibrator_id: str = ""
    #: Representation the calibration math consumes: ``"logits"`` or ``"logprobs"``.
    _input_space: str = "logits"
    #: Whether ``fit`` accepts validation data for early stopping.
    _supports_early_stopping: bool = True
    #: Whether ``get_config`` includes the shared early-stopping parameters.
    _stopping_config: bool = False

    def __init__(
        self,
        *,
        input_type: str = "logits",
        ignore_index: int = -100,
        device: DeviceLike | None = None,
    ) -> None:
        if not isinstance(input_type, str) or input_type not in {"logits", "probs"}:
            raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}")
        self.input_type = input_type
        self.ignore_index = validate_ignore_index(ignore_index)
        self.device = resolve_device(device)
        self._num_classes: int | None = None
        self._fitted: bool = False
        self._val: tuple[torch.Tensor, torch.Tensor] | None = None

    # ------------------------------------------------------------------ public

    #: early-stopping settings (see :meth:`_init_stopping`); disabled by default.
    patience: int | None = None
    min_delta: float = 0.0
    lr_patience: int | None = None
    lr_factor: float = 0.1
    _stopping: StoppingRule | None = None
    #: set by gradient-fitted subclasses; read by :meth:`_refresh_stopping`.
    #: Assigning it after construction keeps the current ``lr``/``max_iter``.
    optimizer: str = "adam"
    lr: float
    max_iter: int

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has been called."""
        return self._fitted

    @property
    def num_classes(self) -> int | None:
        """Number of classes seen at fit time, or ``None`` before fitting."""
        return self._num_classes

    @torch.inference_mode(False)
    @torch.enable_grad()
    def fit(
        self,
        predictions: Any,
        targets: Any,
        mask: Any | None = None,
        *,
        val_predictions: Any | None = None,
        val_targets: Any | None = None,
        val_mask: Any | None = None,
    ) -> Calibrator:
        """Fit the calibrator on a labelled calibration set.

        ``fit`` works inside ``torch.inference_mode()`` / ``torch.no_grad()``:
        preprocessing tensors must not become inference tensors, which cannot be
        marked as requiring gradients by the optimizer.

        Parameters
        ----------
        predictions:
            ``(B, C, *spatial)`` logits or probabilities (see ``input_type``).
        targets:
            ``(B, *spatial)`` integer labels or ``(B, C, *spatial)`` floating
            distributions. Soft targets must sum to 1; exclude positions with
            ``mask`` rather than ``ignore_index``. Each valid voxel has equal weight.
        mask:
            Optional ``(B, *spatial)`` boolean mask; ``True`` marks valid voxels.
        val_predictions, val_targets, val_mask:
            Optional held-out validation set, in the same format as
            ``predictions`` / ``targets`` / ``mask``. Required when early
            stopping is configured (``patience`` or ``lr_patience``), and
            rejected otherwise. The validation NLL (without regularization) is
            monitored after every Adam step and the best iterate is kept.

        Notes
        -----
        Calling ``fit`` again on an already-fitted instance re-fits from
        scratch: all learned parameters are reinitialised and overwritten, and
        a new ``num_classes`` (which may differ from the previous fit) is
        recorded. No state from the previous fit is reused. If fitting fails,
        the previous state is preserved. Model outputs are detached from autograd.
        """
        candidate = deepcopy(self)
        candidate._validate_hyperparameters()
        preds, tgts, msk = candidate._prepare(predictions, targets, mask, with_targets=True)
        assert tgts is not None  # guaranteed by with_targets=True
        num_classes = validate_predictions(
            preds,
            input_type=candidate.input_type,
            mask=validation_positions(preds, tgts, msk, candidate.ignore_index),
        )
        validate_targets(
            preds, tgts, msk, num_classes=num_classes, ignore_index=candidate.ignore_index
        )
        canonical = candidate._to_canonical(preds)
        z_flat, y_flat = flatten_valid(canonical, tgts, msk, candidate.ignore_index)
        if z_flat.is_inference():
            z_flat = z_flat.clone()
        if y_flat.is_inference():
            y_flat = y_flat.clone()
        if z_flat.shape[0] == 0:
            raise ValueError(
                "no valid voxels to fit on (all positions are masked out or equal ignore_index)"
            )
        val_data = candidate._prepare_validation(
            val_predictions, val_targets, val_mask, num_classes=num_classes
        )
        candidate._num_classes = num_classes
        candidate._val = val_data
        try:
            candidate._fit_core(z_flat, y_flat, num_classes)
        finally:
            candidate._val = None
        candidate._fitted = True
        self._commit_candidate(candidate)
        return self

    @torch.inference_mode(False)
    def fit_loader(
        self,
        model: Any,
        loader: Any,
        *,
        max_voxels: int = 200_000,
        strategy: str = "stratified",
        seed: int | None = 0,
        inference_device: DeviceLike | None = None,
        val_loader: Any | None = None,
        val_max_voxels: int | None = None,
    ) -> Calibrator:
        """Fit the calibrator by streaming a model and DataLoader with bounded memory.

        Collects at most ``max_voxels`` valid voxels on CPU via
        :func:`fiducio.sampling.collect_voxel_sample` (without changing
        ``model.training``) and delegates to :meth:`fit`.

        Parameters
        ----------
        model:
            Callable or :class:`torch.nn.Module` returning ``(B, C, *spatial)``
            logits or probabilities (matching ``self.input_type``).
        loader:
            Iterable yielding ``(inputs, targets)`` or ``(inputs, targets, mask)``
            batches for calibration fitting.
        max_voxels:
            Maximum number of valid calibration voxels retained on CPU
            (default ``200_000``).
        strategy:
            ``"stratified"`` (default) or ``"uniform"`` voxel sampling.
        seed:
            Random seed for voxel sampling (default ``0``), or ``None``.
        inference_device:
            Device used to run ``model`` forward passes. ``None`` defaults to
            the model's first parameter/buffer device (or CPU). Calibration
            fitting itself still runs on ``self.device``.
        val_loader:
            Optional validation loader for early stopping (required when
            ``patience`` or ``lr_patience`` is configured, rejected otherwise).
        val_max_voxels:
            Maximum number of valid validation voxels retained when
            ``val_loader`` is given. Defaults to ``max_voxels``.
        """
        candidate = deepcopy(self)
        candidate._validate_hyperparameters()
        if candidate._stopping is not None and val_loader is None:
            raise ValueError(
                "early stopping (patience / lr_patience) requires val_loader in fit_loader()"
            )
        if val_loader is not None and not candidate._supports_early_stopping:
            raise ValueError(
                f"{type(candidate).__name__} does not support early stopping; omit val_loader"
            )
        if val_loader is not None and candidate._stopping is None:
            raise ValueError(
                "val_loader was given but early stopping is not configured; set "
                "patience and/or lr_patience on the calibrator"
            )
        _validate_model_and_loader(model, loader, loader_name="loader")
        if val_loader is not None:
            _validate_model_and_loader(model, val_loader, loader_name="val_loader")
        resolved_max, resolved_strategy, resolved_seed, _ = _validate_sampling_args(
            max_voxels=max_voxels,
            strategy=strategy,
            seed=seed,
            input_type=candidate.input_type,
            ignore_index=candidate.ignore_index,
        )
        resolved_val_max = (
            resolved_max
            if val_max_voxels is None
            else _validate_positive_int(val_max_voxels, "val_max_voxels")
        )

        sample = collect_voxel_sample(
            model,
            loader,
            max_voxels=resolved_max,
            strategy=resolved_strategy,
            seed=resolved_seed,
            device=inference_device,
            input_type=candidate.input_type,
            ignore_index=candidate.ignore_index,
        )
        if val_loader is not None:
            val_seed = None if resolved_seed is None else (resolved_seed + 1) & ((1 << 63) - 1)
            val_sample = collect_voxel_sample(
                model,
                val_loader,
                max_voxels=resolved_val_max,
                strategy=resolved_strategy,
                seed=val_seed,
                device=inference_device,
                input_type=candidate.input_type,
                ignore_index=candidate.ignore_index,
            )
            candidate.fit(
                sample.predictions,
                sample.targets,
                val_predictions=val_sample.predictions,
                val_targets=val_sample.targets,
            )
        else:
            candidate.fit(sample.predictions, sample.targets)
        self._commit_candidate(candidate)
        return self

    def _commit_candidate(self, candidate: Calibrator) -> None:
        """Copy fitted state (including subclass ``__slots__``) onto ``self``."""
        if hasattr(self, "__dict__") and hasattr(candidate, "__dict__"):
            self.__dict__.clear()
            self.__dict__.update(candidate.__dict__)
        for cls in type(self).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in {"__dict__", "__weakref__"}:
                    continue
                if hasattr(candidate, name):
                    setattr(self, name, getattr(candidate, name))
                elif hasattr(self, name):
                    delattr(self, name)

    def transform(self, predictions: Any, mask: Any | None = None) -> torch.Tensor:
        """Apply calibration and return probabilities of the input shape.

        Parameters
        ----------
        predictions:
            ``(B, C, *spatial)`` logits or probabilities.
        mask:
            Optional ``(B, *spatial)`` boolean mask. Masked-out voxels are set to
            0 across all classes in the output.

        Returns
        -------
        torch.Tensor
            Calibrated probabilities, always in ``float32`` (calibrators compute
            in float32, so ``float64`` inputs do not yield ``float64`` outputs).

        Notes
        -----
        Large inputs are mapped in batch chunks to bound peak memory; the result
        is independent of the chunking up to floating-point rounding.
        """
        if not self._fitted:
            raise NotFittedError("call fit() before transform()")
        with torch.no_grad():
            preds, msk = self._validate_inputs(predictions, mask)
            bounds = _chunk_bounds(preds)
            out: torch.Tensor | None = None
            for start, end in bounds:
                chunk_mask = None if msk is None else msk[start:end]
                chunk = F.softmax(self._map_checked(preds[start:end], chunk_mask), dim=1)
                if chunk_mask is not None:
                    # Fresh softmax output: masking in place avoids a full copy.
                    chunk.masked_fill_(~chunk_mask.unsqueeze(1), 0.0)
                if out is None:
                    if len(bounds) == 1:  # common case: the chunk is the result
                        return chunk
                    out = chunk.new_empty(preds.shape)
                out[start:end] = chunk
            assert out is not None
            return out

    def predict_proba(self, predictions: Any, mask: Any | None = None) -> torch.Tensor:
        """Alias for :meth:`transform`; returns calibrated probabilities."""
        return self.transform(predictions, mask=mask)

    def decision_function(self, predictions: Any) -> torch.Tensor:
        """Return calibrated **logits** (pre-softmax) of the input shape.

        The ``mask`` argument of :meth:`transform` is deliberately not accepted
        here: a masked logit of 0 is a meaningful value, and ``argmax`` over its
        output at masked voxels is meaningless. Use :meth:`transform` when masks
        matter. ``softmax`` of the result along dimension 1 equals
        :meth:`transform` without a mask.
        """
        if not self._fitted:
            raise NotFittedError("call fit() before decision_function()")
        with torch.no_grad():
            preds, _ = self._validate_inputs(predictions, None)
            bounds = _chunk_bounds(preds)
            out: torch.Tensor | None = None
            for start, end in bounds:
                chunk = self._map_checked(preds[start:end], None)
                if out is None:
                    if len(bounds) == 1:  # common case: the chunk is the result
                        return chunk
                    out = chunk.new_empty(preds.shape)
                out[start:end] = chunk
            assert out is not None
            return out

    def fit_transform(
        self,
        predictions: Any,
        targets: Any,
        mask: Any | None = None,
        *,
        val_predictions: Any | None = None,
        val_targets: Any | None = None,
        val_mask: Any | None = None,
    ) -> torch.Tensor:
        """Fit on the calibration set, then transform the same predictions."""
        self.fit(
            predictions,
            targets,
            mask=mask,
            val_predictions=val_predictions,
            val_targets=val_targets,
            val_mask=val_mask,
        )
        return self.transform(predictions, mask=mask)

    def save(self, path: Any) -> None:
        """Save this calibrator to ``path`` (see :func:`fiducio.save_calibrator`)."""
        from .persistence import save_calibrator

        save_calibrator(self, path)

    def get_config(self) -> dict[str, Any]:
        """Return constructor keyword arguments (excluding ``device``)."""
        self._validate_hyperparameters()
        config: dict[str, Any] = {
            "input_type": self.input_type,
            "ignore_index": self.ignore_index,
        }
        config.update(self._constructor_config())
        if self._stopping_config:
            config["min_delta"] = self.min_delta
            config["lr_factor"] = self.lr_factor
            if self._stopping is not None:
                config.update(patience=self.patience, lr_patience=self.lr_patience)
        return config

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"{type(self).__name__}(input_type={self.input_type!r}, {status}, device={self.device})"
        )

    # ------------------------------------------------------------- subclass API

    @abstractmethod
    def _fit_core(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
        """Fit learned parameters from flattened ``(N, C)`` data."""

    @abstractmethod
    def _map_logits(self, canonical: torch.Tensor) -> torch.Tensor:
        """Map canonical ``(B, C, *spatial)`` scores to calibrated logits."""

    @abstractmethod
    def _get_state(self) -> dict[str, Any]:
        """Return learned parameters as tensors/plain types for persistence."""

    @abstractmethod
    def _set_state(self, state: dict[str, Any]) -> None:
        """Load learned parameters produced by :meth:`_get_state`."""

    def _constructor_config(self) -> dict[str, Any]:
        """Return subclass-specific constructor kwargs. Override as needed."""
        return {}

    def _optimizer_config(self) -> dict[str, Any]:
        """Return the optimizer constructor kwargs shared by gradient-fitted subclasses."""
        return {"optimizer": self.optimizer, "lr": self.lr, "max_iter": self.max_iter}

    # --------------------------------------------------------------- internals

    def _init_stopping(
        self,
        optimizer: str,
        patience: int | None,
        min_delta: float,
        lr_patience: int | None,
        lr_factor: float,
    ) -> None:
        """Validate and store early-stopping settings (call after ``optimizer`` is set)."""
        settings = validate_stopping_values(optimizer, patience, min_delta, lr_patience, lr_factor)
        self._stopping = resolve_stopping(optimizer, *settings)
        self.patience, self.min_delta, self.lr_patience, self.lr_factor = settings

    def _refresh_stopping(self) -> None:
        """Re-resolve early stopping from the current attributes.

        ``_init_stopping`` runs in ``__init__``, so settings assigned after
        construction (``cal.patience = 5``) would otherwise be ignored.
        """
        self._init_stopping(
            self.optimizer, self.patience, self.min_delta, self.lr_patience, self.lr_factor
        )

    def _validate_hyperparameters(self) -> None:
        """Validate mutable constructor attributes before fit/config/save."""
        if not isinstance(self.input_type, str) or self.input_type not in {"logits", "probs"}:
            raise ValueError(f"input_type must be 'logits' or 'probs', got {self.input_type!r}")
        self.ignore_index = validate_ignore_index(self.ignore_index)
        self._refresh_stopping()

    def _prepare_validation(
        self,
        val_predictions: Any | None,
        val_targets: Any | None,
        val_mask: Any | None,
        *,
        num_classes: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Flatten validation predictions and hard labels or soft distributions."""
        if val_predictions is None and val_targets is None:
            if val_mask is not None:
                raise ValueError("val_mask given without val_predictions and val_targets")
            if self._stopping is not None:
                raise ValueError(
                    "early stopping (patience / lr_patience) requires val_predictions "
                    "and val_targets in fit()"
                )
            return None
        if val_predictions is None or val_targets is None:
            raise ValueError("val_predictions and val_targets must be given together")
        if not self._supports_early_stopping:
            raise ValueError(
                f"{type(self).__name__} does not support early stopping; "
                "omit val_predictions and val_targets"
            )
        if self._stopping is None:
            raise ValueError(
                "validation data was given but early stopping is not configured; set "
                "patience and/or lr_patience on the calibrator"
            )
        preds, tgts, msk = self._prepare(val_predictions, val_targets, val_mask, with_targets=True)
        assert tgts is not None
        val_classes = validate_predictions(
            preds,
            input_type=self.input_type,
            mask=validation_positions(preds, tgts, msk, self.ignore_index),
        )
        if val_classes != num_classes:
            raise ValueError(
                f"validation predictions have {val_classes} classes, expected {num_classes}"
            )
        validate_targets(preds, tgts, msk, num_classes=num_classes, ignore_index=self.ignore_index)
        z_val, y_val = flatten_valid(self._to_canonical(preds), tgts, msk, self.ignore_index)
        if z_val.is_inference():
            z_val = z_val.clone()
        if y_val.is_inference():
            y_val = y_val.clone()
        if z_val.shape[0] == 0:
            raise ValueError("no valid validation voxels (all masked out or equal ignore_index)")
        return z_val, y_val

    def _prepare(
        self,
        predictions: Any,
        targets: Any | None,
        mask: Any | None,
        *,
        with_targets: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # Validation runs on the input dtype; _to_canonical casts to float32.
        preds = to_tensor(predictions, device=self.device).detach()
        if not preds.is_floating_point():
            preds = preds.float()
        tgts: torch.Tensor | None = None
        if with_targets:
            if targets is None:
                raise ValueError("targets are required for fit()")
            tgts = prepare_targets(preds, targets)
        msk: torch.Tensor | None = None
        if mask is not None:
            msk = to_tensor(mask, device=self.device).to(torch.bool)
        return preds, tgts, msk

    def _to_canonical(self, predictions: torch.Tensor) -> torch.Tensor:
        """Convert validated predictions to the calibrator's canonical space."""
        predictions = predictions.float()
        if self._input_space == "logits":
            if self.input_type == "logits":
                return predictions
            return safe_log(predictions)
        # log-probability space
        if self.input_type == "probs":
            return safe_log(predictions)
        return F.log_softmax(predictions, dim=1)

    def _validate_inputs(
        self, predictions: Any, mask: Any | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare and validate inputs once, before any chunk is mapped."""
        preds, _, msk = self._prepare(predictions, None, mask, with_targets=False)
        validate_predictions(
            preds, input_type=self.input_type, expected_num_classes=self._num_classes, mask=msk
        )
        return preds, msk

    def _map_checked(self, chunk: torch.Tensor, chunk_mask: torch.Tensor | None) -> torch.Tensor:
        """Map one chunk to calibrated logits and reject non-finite valid voxels."""
        logits = self._map_logits(self._to_canonical(chunk))
        # A finite sum over the class axis proves the voxel finite; on overflow
        # (or nan/inf) fall back to the exact elementwise check.
        sums = logits.sum(dim=1)
        if chunk_mask is not None:
            sums = sums[chunk_mask]
        if not torch.isfinite(sums).all():
            finite = torch.isfinite(logits).all(dim=1)
            if chunk_mask is not None:
                finite = finite[chunk_mask]
            if not bool(finite.all()):
                raise ValueError("calibration produced non-finite logits (numerical overflow)")
        return logits


def _chunk_bounds(predictions: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """Batch slices small enough to map without holding a whole volume."""
    # shortcut: batch-axis chunks only; a single huge batch item is still mapped
    # whole, split spatial axes if that becomes a real peak.
    batch = int(predictions.shape[0])
    per_item = max(1, predictions.numel() // batch) if batch else 1
    step = max(1, _CHUNK_ELEMS // per_item)
    return tuple((start, min(start + step, batch)) for start in range(0, batch, step)) or ((0, 0),)
