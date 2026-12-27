"""Streaming and bounded-memory voxel sampling from segmentation DataLoaders.

3D segmentation datasets can contain hundreds of millions of voxels across a
calibration split, far more than fit in memory at once or are needed to fit a
low-dimensional post-hoc calibrator. :func:`collect_voxel_sample` streams a
model and loader batch by batch under ``torch.no_grad()`` and retains at most
``max_voxels`` valid voxels on CPU in ``float32`` using exact online
priority-reservoir sampling (uniform or class-stratified).
"""

from __future__ import annotations

import numbers
import operator
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .utils import flatten_valid, to_tensor, validate_predictions, validate_targets
from .utils.tensors import prepare_targets, validation_positions

__all__ = ["VoxelSample", "collect_voxel_sample"]

DeviceLike = str | torch.device
VALID_STRATEGIES = ("stratified", "uniform")

_Reservoir = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class VoxelSample:
    """Bounded CPU sample of valid voxels collected from a model and loader.

    Attributes
    ----------
    predictions:
        ``(N, C)`` float32 tensor on CPU containing sampled logits or
        probabilities.
    targets:
        ``(N,)`` int64 hard labels or ``(N, C)`` float32 soft class
        distributions on CPU.
    n_seen:
        Total number of valid voxels observed across the loader before
        subsampling.
    n_images:
        Total number of batch items (leading dimension ``B``) observed across
        the loader.
    strategy:
        Sampling strategy used (``"stratified"`` or ``"uniform"``).
    seed:
        Random seed used for priority keys, or ``None``.
    """

    predictions: torch.Tensor
    targets: torch.Tensor
    n_seen: int
    n_images: int
    strategy: str
    seed: int | None


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= 1")
    try:
        resolved = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer >= 1") from None
    if resolved < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(resolved)


def _validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer or None")
    try:
        resolved = int(operator.index(seed))
    except TypeError:
        raise ValueError("seed must be an integer or None") from None
    if not -(1 << 63) <= resolved <= (1 << 64) - 1:
        raise ValueError("seed must lie in [-2**63, 2**64 - 1]")
    return resolved


def _validate_sampling_args(
    *,
    max_voxels: int,
    strategy: str,
    seed: int | None,
    input_type: str,
    ignore_index: int,
) -> tuple[int, str, int | None, int]:
    resolved_max = _validate_positive_int(max_voxels, "max_voxels")
    if not isinstance(strategy, str) or strategy not in VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {VALID_STRATEGIES}, got {strategy!r}")
    resolved_seed = _validate_seed(seed)
    if not isinstance(input_type, str) or input_type not in {"logits", "probs"}:
        raise ValueError(f"input_type must be 'logits' or 'probs', got {input_type!r}")
    if isinstance(ignore_index, (bool, np.bool_)) or not isinstance(ignore_index, numbers.Integral):
        raise TypeError(f"ignore_index must be an int, got {ignore_index!r}")
    return resolved_max, strategy, resolved_seed, int(ignore_index)


def _validate_model_and_loader(model: Any, loader: Any, loader_name: str = "loader") -> None:
    if not callable(model):
        raise TypeError(f"model must be callable, got {type(model)!r}")
    if (
        loader is None
        or isinstance(loader, (torch.Tensor, np.ndarray, str, bytes))
        or not (isinstance(loader, Iterable) or hasattr(loader, "__getitem__"))
    ):
        raise ValueError(f"{loader_name} must be an iterable of batches")


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Move tensors in a model input (tensor, list, tuple or dict) to ``device``."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move_to_device(v, device) for v in value)
    return value


def _resolve_inference_device(model: Any, device: DeviceLike | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if isinstance(model, torch.nn.Module):
        first_param = next(iter(model.parameters()), None)
        if first_param is not None:
            return first_param.device
        first_buffer = next(iter(model.buffers()), None)
        if first_buffer is not None:
            return first_buffer.device
    return torch.device("cpu")


def _water_fill_quotas(counts: list[int], budget: int) -> list[int]:
    """Allocate up to ``budget`` slots across classes, preserving smaller classes first.

    Classes with fewer rows than the current equal share keep all of their rows;
    the remaining budget is split evenly across larger classes, with any
    remainder distributed deterministically to the lowest class indices.
    """
    if sum(counts) <= budget:
        return list(counts)
    quotas = [0] * len(counts)
    remaining = budget
    active = [c for c, n in enumerate(counts) if n > 0]
    while active and remaining > 0:
        share, rem = divmod(remaining, len(active))
        small = [c for c in active if counts[c] <= share]
        if small:
            for c in small:
                quotas[c] = counts[c]
                remaining -= counts[c]
            active = [c for c in active if counts[c] > share]
        else:
            for idx, c in enumerate(active):
                quotas[c] = share + (1 if idx < rem else 0)
            remaining = 0
    return quotas


def _select_rows_cpu(
    batch_z: torch.Tensor,
    batch_y: torch.Tensor,
    indices: torch.Tensor | None,
    tgt_dtype: torch.dtype,
    *,
    renormalize_preds: bool = False,
    renormalize_tgts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather selected rows from the current batch onto CPU with canonical dtypes."""
    if indices is None:
        preds = batch_z.to(device="cpu", dtype=torch.float32).contiguous()
        tgts = batch_y.to(device="cpu", dtype=tgt_dtype).contiguous()
    else:
        sel_dev = indices.to(device=batch_z.device)
        preds = batch_z[sel_dev].to(device="cpu", dtype=torch.float32).contiguous()
        tgts = batch_y[sel_dev].to(device="cpu", dtype=tgt_dtype).contiguous()
    if preds.is_inference():
        preds = preds.clone()
    if tgts.is_inference():
        tgts = tgts.clone()
    if renormalize_preds:
        preds = preds / preds.sum(dim=1, keepdim=True)
    if renormalize_tgts:
        tgts = tgts / tgts.sum(dim=1, keepdim=True)
    return preds, tgts


def _merge_into_reservoir(
    prev: _Reservoir | None,
    batch_keys: torch.Tensor | None,
    batch_z: torch.Tensor,
    batch_y: torch.Tensor,
    cap: int,
    tgt_dtype: torch.dtype,
    *,
    batch_indices: torch.Tensor | None = None,
    renormalize_preds: bool = False,
    renormalize_tgts: bool = False,
) -> _Reservoir | None:
    """Keep the top-``cap`` entries by priority key without copying rejected rows."""
    if cap == 0:
        return None

    if batch_keys is None or batch_keys.numel() == 0:
        if prev is None:
            return None
        prev_keys, prev_preds, prev_tgts = prev
        if prev_keys.numel() <= cap:
            return prev
        top_keys, top_idx = torch.topk(prev_keys, cap, largest=True, sorted=True)
        return top_keys, prev_preds[top_idx].contiguous(), prev_tgts[top_idx].contiguous()

    n_batch = batch_keys.numel()
    if prev is None:
        if n_batch <= cap:
            preds_cpu, tgts_cpu = _select_rows_cpu(
                batch_z,
                batch_y,
                batch_indices,
                tgt_dtype,
                renormalize_preds=renormalize_preds,
                renormalize_tgts=renormalize_tgts,
            )
            return batch_keys, preds_cpu, tgts_cpu
        top_keys, top_idx = torch.topk(batch_keys, cap, largest=True, sorted=True)
        sel = top_idx if batch_indices is None else batch_indices[top_idx]
        preds_cpu, tgts_cpu = _select_rows_cpu(
            batch_z,
            batch_y,
            sel,
            tgt_dtype,
            renormalize_preds=renormalize_preds,
            renormalize_tgts=renormalize_tgts,
        )
        return top_keys, preds_cpu, tgts_cpu

    prev_keys, prev_preds, prev_tgts = prev
    n_prev = prev_keys.numel()
    if n_prev > cap:
        prev_keys, trim_idx = torch.topk(prev_keys, cap, largest=True, sorted=True)
        prev_preds = prev_preds[trim_idx]
        prev_tgts = prev_tgts[trim_idx]
        n_prev = cap

    if n_prev + n_batch <= cap:
        preds_cpu, tgts_cpu = _select_rows_cpu(
            batch_z,
            batch_y,
            batch_indices,
            tgt_dtype,
            renormalize_preds=renormalize_preds,
            renormalize_tgts=renormalize_tgts,
        )
        return (
            torch.cat([prev_keys, batch_keys]),
            torch.cat([prev_preds, preds_cpu]),
            torch.cat([prev_tgts, tgts_cpu]),
        )

    if n_prev == cap:
        threshold = prev_keys.min()
        cand_local = torch.nonzero(batch_keys > threshold, as_tuple=False).squeeze(1)
        if cand_local.numel() == 0:
            return prev_keys, prev_preds.contiguous(), prev_tgts.contiguous()
        cand_keys = batch_keys[cand_local]
        if cand_keys.numel() > cap:
            cand_keys, sub = torch.topk(cand_keys, cap, largest=True, sorted=True)
            cand_local = cand_local[sub]
    elif n_batch > cap:
        cand_keys, cand_local = torch.topk(batch_keys, cap, largest=True, sorted=True)
    else:
        cand_keys = batch_keys
        cand_local = None

    combined_keys = torch.cat([prev_keys, cand_keys])
    top_keys, top_idx = torch.topk(combined_keys, cap, largest=True, sorted=True)
    from_prev = top_idx < n_prev
    prev_sel = top_idx[from_prev]
    new_local = top_idx[~from_prev] - n_prev

    out_preds = torch.empty((cap, prev_preds.shape[1]), dtype=torch.float32, device="cpu")
    out_tgts_shape = (cap,) if prev_tgts.ndim == 1 else (cap, prev_tgts.shape[1])
    out_tgts = torch.empty(out_tgts_shape, dtype=tgt_dtype, device="cpu")

    if prev_sel.numel() > 0:
        out_preds[from_prev] = prev_preds[prev_sel]
        out_tgts[from_prev] = prev_tgts[prev_sel]
    if new_local.numel() > 0:
        batch_local = new_local if cand_local is None else cand_local[new_local]
        sel = batch_local if batch_indices is None else batch_indices[batch_local]
        new_preds, new_tgts = _select_rows_cpu(
            batch_z,
            batch_y,
            sel,
            tgt_dtype,
            renormalize_preds=renormalize_preds,
            renormalize_tgts=renormalize_tgts,
        )
        out_preds[~from_prev] = new_preds
        out_tgts[~from_prev] = new_tgts

    return top_keys, out_preds, out_tgts


@torch.inference_mode(False)
def collect_voxel_sample(
    model: Any,
    loader: Any,
    *,
    max_voxels: int = 200_000,
    strategy: str = "stratified",
    seed: int | None = 0,
    device: DeviceLike | None = None,
    input_type: str = "logits",
    ignore_index: int = -100,
) -> VoxelSample:
    """Stream batches through ``model`` and collect a bounded CPU voxel sample.

    Each batch yielded by ``loader`` must be ``(inputs, targets)`` or
    ``(inputs, targets, mask)``. ``inputs`` may be a tensor, list/tuple, or dict
    of tensors and are moved to ``device`` before invoking ``model`` under
    ``torch.no_grad()`` without modifying ``model.training``.

    Parameters
    ----------
    model:
        Callable or :class:`torch.nn.Module` mapping batch inputs to
        ``(B, C, *spatial)`` (or ``(N, C)``) logits or probabilities.
    loader:
        Iterable (such as a :class:`torch.utils.data.DataLoader`) yielding
        ``(inputs, targets)`` or ``(inputs, targets, mask)`` batches.
    max_voxels:
        Maximum number of valid voxels retained on CPU (default ``200_000``).
    strategy:
        ``"stratified"`` (default) preserves rare classes via online per-class
        priority-reservoir sampling with water-filling quotas; ``"uniform"``
        performs exact online uniform sampling without replacement across all
        valid voxels.
    seed:
        Seed for the CPU priority generator (default ``0``), or ``None`` to use
        PyTorch's default generator.
    device:
        Inference device for model inputs. ``None`` (default) uses the device of
        ``model``'s first parameter or buffer, falling back to CPU. Sampled
        voxels are always stored on CPU in ``float32``.
    input_type:
        ``"logits"`` (default) or ``"probs"``.
    ignore_index:
        Hard label value excluded from sampling (default ``-100``).

    Returns
    -------
    VoxelSample
        Sampled predictions, targets, and streaming counts on CPU.
    """
    _validate_model_and_loader(model, loader)
    resolved_max, resolved_strategy, resolved_seed, resolved_ignore = _validate_sampling_args(
        max_voxels=max_voxels,
        strategy=strategy,
        seed=seed,
        input_type=input_type,
        ignore_index=ignore_index,
    )
    batch_device = _resolve_inference_device(model, device)
    gen = None if resolved_seed is None else torch.Generator().manual_seed(resolved_seed)

    num_classes: int | None = None
    is_soft: bool | None = None
    n_seen = 0
    n_images = 0

    uniform_res: _Reservoir | None = None
    stratified_res: list[_Reservoir | None] | None = None

    for batch in loader:
        try:
            items = list(batch)
        except TypeError as exc:
            raise ValueError(
                "each loader batch must be (inputs, targets) or (inputs, targets, mask)"
            ) from exc
        if not 2 <= len(items) <= 3:
            raise ValueError(
                "each loader batch must be (inputs, targets) or (inputs, targets, mask)"
            )

        inputs = _move_to_device(items[0], batch_device)
        raw_targets = items[1]
        raw_mask = items[2] if len(items) == 3 else None

        with torch.no_grad():
            output = model(inputs)
        if not torch.is_tensor(output):
            raise TypeError("the model must return a tensor of shape (B, C, *spatial)")
        xb = output.detach()
        if xb.is_complex():
            raise TypeError(f"complex tensors are not supported; got dtype {xb.dtype}")
        if not xb.is_floating_point():
            xb = xb.float()

        mb = None if raw_mask is None else to_tensor(raw_mask, device=xb.device).to(torch.bool)
        yb = prepare_targets(xb, raw_targets)
        batch_classes = validate_predictions(
            xb,
            input_type=input_type,
            expected_num_classes=num_classes,
            mask=validation_positions(xb, yb, mb, resolved_ignore),
        )
        validate_targets(xb, yb, mb, num_classes=batch_classes, ignore_index=resolved_ignore)

        if num_classes is None:
            num_classes = batch_classes
            if resolved_strategy == "stratified":
                stratified_res = [None] * num_classes

        # Skip empty batches before deciding hard vs soft targets.
        if xb.shape[0] == 0:
            continue

        batch_is_soft = yb.shape == xb.shape
        if is_soft is None:
            is_soft = batch_is_soft
        elif is_soft != batch_is_soft:
            raise ValueError("hard and soft targets must not be mixed across batches")

        n_images += int(xb.shape[0])
        z_b, y_b = flatten_valid(xb, yb, mb, resolved_ignore)
        n_batch = int(z_b.shape[0])
        if n_batch == 0:
            continue

        if batch_is_soft and y_b.ndim == 1:
            y_b = F.one_hot(y_b, num_classes).to(dtype=torch.float32)

        renorm_preds = input_type == "probs" and xb.dtype in (torch.float16, torch.bfloat16)
        renorm_tgts = (
            batch_is_soft
            and y_b.ndim == 2
            and (
                yb.dtype in (torch.float16, torch.bfloat16)
                or y_b.dtype in (torch.float16, torch.bfloat16)
            )
        )
        n_seen += n_batch
        tgt_dtype = torch.float32 if batch_is_soft else torch.long
        keys_b = torch.rand((n_batch,), generator=gen, dtype=torch.float64, device="cpu")

        if resolved_strategy == "uniform":
            uniform_res = _merge_into_reservoir(
                uniform_res,
                keys_b,
                z_b,
                y_b,
                resolved_max,
                tgt_dtype,
                renormalize_preds=renorm_preds,
                renormalize_tgts=renorm_tgts,
            )
        else:
            assert stratified_res is not None
            cls_cpu = (y_b.argmax(dim=1) if batch_is_soft else y_b).cpu()
            batch_idx_per_class: list[torch.Tensor] = []
            batch_keys_per_class: list[torch.Tensor | None] = []
            counts: list[int] = []
            for c in range(num_classes):
                idx_c = torch.nonzero(cls_cpu == c, as_tuple=False).squeeze(1)
                batch_idx_per_class.append(idx_c)
                n_c = int(idx_c.numel())
                batch_keys_per_class.append(keys_b[idx_c] if n_c > 0 else None)
                prev_c = stratified_res[c]
                prev_n = 0 if prev_c is None else int(prev_c[0].numel())
                counts.append(prev_n + n_c)

            quotas = _water_fill_quotas(counts, resolved_max)
            for c in range(num_classes):
                stratified_res[c] = _merge_into_reservoir(
                    stratified_res[c],
                    batch_keys_per_class[c],
                    z_b,
                    y_b,
                    quotas[c],
                    tgt_dtype,
                    batch_indices=batch_idx_per_class[c],
                    renormalize_preds=renorm_preds,
                    renormalize_tgts=renorm_tgts,
                )

    if n_seen == 0:
        raise ValueError(
            "no valid voxels found in loader (loader is empty or all positions are "
            "masked out or equal ignore_index)"
        )

    if resolved_strategy == "uniform":
        assert uniform_res is not None
        _, preds_out, tgts_out = uniform_res
    else:
        assert stratified_res is not None
        non_empty = [res for res in stratified_res if res is not None]
        preds_out = torch.cat([res[1] for res in non_empty], dim=0)
        tgts_out = torch.cat([res[2] for res in non_empty], dim=0)

    return VoxelSample(
        predictions=preds_out.contiguous(),
        targets=tgts_out.contiguous(),
        n_seen=n_seen,
        n_images=n_images,
        strategy=resolved_strategy,
        seed=resolved_seed,
    )
