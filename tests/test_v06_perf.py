"""Performance-path tests: chunked transform must equal the unchunked one."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import fiducio.base as base_mod
from conftest import make_calibrator, synthetic_logits, to_probs
from fiducio import NotFittedError
from fiducio.base import _chunk_bounds
from fiducio.utils import apply_mask_to_probabilities, validate_predictions

# --------------------------------------------------------------- reference path


def reference_transform(cal, predictions, mask=None):
    """The pre-chunking implementation, kept as the equivalence oracle."""
    preds, _, msk = cal._prepare(predictions, None, mask, with_targets=False)
    validate_predictions(
        preds, input_type=cal.input_type, expected_num_classes=cal._num_classes, mask=msk
    )
    with torch.no_grad():
        logits = cal._map_logits(cal._to_canonical(preds))
        finite = torch.isfinite(logits).all(dim=1)
        if msk is not None:
            finite = finite[msk]
        if not bool(finite.all()):
            raise ValueError("calibration produced non-finite logits (numerical overflow)")
    return apply_mask_to_probabilities(F.softmax(logits, dim=1), msk)


def reference_decision(cal, predictions):
    preds, _, msk = cal._prepare(predictions, None, None, with_targets=False)
    validate_predictions(
        preds, input_type=cal.input_type, expected_num_classes=cal._num_classes, mask=msk
    )
    with torch.no_grad():
        logits = cal._map_logits(cal._to_canonical(preds))
        finite = torch.isfinite(logits).all(dim=1)
        if not bool(finite.all()):
            raise ValueError("calibration produced non-finite logits (numerical overflow)")
    return logits


def masked_inputs(shape, seed=0):
    logits, labels = synthetic_logits(shape, seed=seed)
    mask = torch.ones(shape[0], *shape[2:], dtype=torch.bool)
    mask[..., : max(1, shape[-1] // 3)] = False
    labels = labels.clone()
    labels[~mask] = -100
    return logits, labels, mask


def with_budget(monkeypatch, elements):
    monkeypatch.setattr(base_mod, "_CHUNK_ELEMS", elements)


# ------------------------------------------------------------------- chunk plan


def test_chunk_bounds_cover_the_batch_without_overlap():
    tensor = torch.zeros(10, 3, 4, 4)
    bounds = _chunk_bounds(tensor)
    assert bounds[0][0] == 0 and bounds[-1][1] == 10
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    assert all(end > start for start, end in bounds)


def test_chunk_bounds_respect_the_budget(monkeypatch):
    tensor = torch.zeros(8, 2, 8, 8)  # 128 elements per batch item
    monkeypatch.setattr(base_mod, "_CHUNK_ELEMS", 300)
    assert _chunk_bounds(tensor) == ((0, 2), (2, 4), (4, 6), (6, 8))


# -------------------------------------------------------------- value equivalence


@pytest.mark.parametrize(
    "calibrator_id", ["temperature_scaling", "vector_scaling", "class_conditional_matrix_scaling"]
)
@pytest.mark.parametrize("shape", [(4, 3, 20, 20), (2, 3, 6, 6, 6)])
def test_chunked_transform_equals_reference(calibrator_id, shape, monkeypatch):
    logits, labels, mask = masked_inputs(shape, seed=11)
    cal = make_calibrator(calibrator_id).fit(logits, labels, mask=mask)
    with_budget(monkeypatch, 1)  # one element per chunk: every path is exercised
    for m in (None, mask):
        chunked = cal.transform(logits, mask=m)
        reference = reference_transform(cal, logits, mask=m)
        torch.testing.assert_close(chunked, reference, atol=1e-6, rtol=1e-6)
        assert chunked.dtype == reference.dtype == torch.float32
        assert chunked.shape == logits.shape


@pytest.mark.parametrize("calibrator_id", ["temperature_scaling", "dirichlet_calibration"])
def test_chunked_transform_equals_reference_for_prob_inputs(calibrator_id, monkeypatch):
    logits, labels, mask = masked_inputs((3, 4, 10, 10), seed=12)
    probs = to_probs(logits)
    cal = make_calibrator(calibrator_id, input_type="probs").fit(probs, labels, mask=mask)
    with_budget(monkeypatch, 1)
    torch.testing.assert_close(
        cal.transform(probs, mask=mask), reference_transform(cal, probs, mask), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize(
    "calibrator_id", ["temperature_scaling", "matrix_scaling", "class_conditional_matrix_scaling"]
)
def test_chunked_decision_function_equals_reference(calibrator_id, monkeypatch):
    logits, labels, mask = masked_inputs((4, 3, 12, 12), seed=13)
    cal = make_calibrator(calibrator_id).fit(logits, labels, mask=mask)
    with_budget(monkeypatch, 1)
    torch.testing.assert_close(
        cal.decision_function(logits), reference_decision(cal, logits), atol=1e-5, rtol=1e-5
    )


def test_chunk_budget_does_not_change_results(monkeypatch):
    logits, labels, mask = masked_inputs((3, 4, 16, 16), seed=14)
    cal = make_calibrator("dirichlet_calibration").fit(logits, labels, mask=mask)
    with_budget(monkeypatch, 1 << 30)
    whole = (cal.transform(logits, mask=mask), cal.decision_function(logits))
    with_budget(monkeypatch, 1)
    chunked = (cal.transform(logits, mask=mask), cal.decision_function(logits))
    for a, b in zip(whole, chunked, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------- masks, dtypes, devices


def test_masked_padding_may_be_non_finite_even_when_chunked(monkeypatch):
    logits, labels, mask = masked_inputs((2, 3, 8, 8), seed=15)
    cal = make_calibrator("temperature_scaling").fit(logits, labels, mask=mask)
    padded = logits.clone()
    padded[:, :, :, :2] = float("nan")  # columns 0-1 are masked out
    with_budget(monkeypatch, 1)
    out = cal.transform(padded, mask=mask)
    assert torch.equal(out[:, :, :, :2], torch.zeros_like(out[:, :, :, :2]))
    assert torch.isfinite(out[:, :, :, 2:]).all()


def test_non_finite_valid_logits_raise_when_chunked(monkeypatch):
    logits, labels, mask = masked_inputs((2, 3, 8, 8), seed=16)
    cal = make_calibrator("temperature_scaling").fit(logits, labels, mask=mask)
    cal.temperature = 1e-12  # overflows float32 in the calibrated logits
    huge = torch.full_like(logits, 3e38)
    for budget in (1, 1 << 30):
        with_budget(monkeypatch, budget)
        with pytest.raises(ValueError, match="non-finite logits"):
            cal.transform(huge, mask=mask)
        with pytest.raises(ValueError, match="non-finite logits"):
            cal.decision_function(huge)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_half_and_double_inputs_return_float32_of_input_shape(dtype, monkeypatch):
    logits, labels, mask = masked_inputs((2, 3, 10, 10), seed=17)
    cal = make_calibrator("vector_scaling").fit(logits, labels, mask=mask)
    with_budget(monkeypatch, 1)
    out = cal.transform(logits.to(dtype), mask=mask)
    assert out.dtype == torch.float32
    assert out.shape == logits.shape
    assert out.device == logits.device
    # Values match the float32 path to input-precision tolerance, not exactly.
    assert torch.allclose(out, cal.transform(logits, mask=mask), atol=1e-2, rtol=1e-2)


def test_non_contiguous_inputs_are_chunked_correctly(monkeypatch):
    logits, labels, mask = masked_inputs((2, 3, 8, 8), seed=18)
    cal = make_calibrator("temperature_scaling").fit(logits, labels, mask=mask)
    transposed = logits.transpose(2, 3)
    transposed_mask = mask.transpose(1, 2)
    with_budget(monkeypatch, 1)
    out = cal.transform(transposed, mask=transposed_mask)
    torch.testing.assert_close(
        out, reference_transform(cal, transposed, mask=transposed_mask), atol=1e-6, rtol=1e-6
    )
    assert out.shape == transposed.shape


def test_transform_before_fit_still_raises():
    with pytest.raises(NotFittedError):
        make_calibrator("temperature_scaling").transform(torch.randn(2, 3, 4, 4))


@pytest.mark.parametrize("calibrator_id", ["temperature_scaling", "matrix_scaling"])
def test_fit_inside_inference_mode_is_bit_identical(calibrator_id):
    logits, labels = synthetic_logits((2, 3, 8, 8), seed=19)
    reference = make_calibrator(calibrator_id).fit(logits, labels)
    with torch.inference_mode():
        inside = make_calibrator(calibrator_id).fit(logits, labels)
        chunked = inside.transform(logits)  # transform also runs under the block
    assert inside.num_classes == reference.num_classes
    assert torch.equal(chunked, reference.transform(logits))
    assert torch.equal(inside.decision_function(logits), reference.decision_function(logits))
