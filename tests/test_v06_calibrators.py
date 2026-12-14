"""v0.6.0 calibrator regressions: dtype independence, grad context, documented limits."""

from __future__ import annotations

import pytest
import torch

from conftest import ALL_CALIBRATOR_IDS, make_calibrator
from fiducio import (
    EnsembleTemperatureScaling,
    OrderPreservingMatrixScaling,
    TemperatureScaling,
    TranslationInvariantMatrixScaling,
    reliability_curve,
)

TEMPERATURE = 1e-6


def _data(shape=(3, 3, 6, 6), seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, generator=g) * 3
    return logits, logits.argmax(dim=1)


@pytest.mark.parametrize("calibrator_id", ALL_CALIBRATOR_IDS)
def test_fit_and_transform_ignore_torch_default_dtype(calibrator_id):
    # torch.set_default_dtype(float64) used to create the parameter tensors in
    # float64: most calibrators crashed in matmul and vector scaling returned
    # float64 probabilities for float32 inputs.
    logits, labels = _data()
    expected = make_calibrator(calibrator_id, max_iter=4).fit_transform(logits, labels)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        cal = make_calibrator(calibrator_id, max_iter=4)
        out = cal.fit_transform(logits, labels)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        for value in cal._get_state().values():
            if torch.is_tensor(value):
                assert value.dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("calibrator_id", ALL_CALIBRATOR_IDS)
def test_fit_inside_no_grad_matches_normal_fit(calibrator_id):
    # Fitting from an evaluation block (``with torch.no_grad():``) used to fail
    # with "element 0 of tensors does not require grad".
    logits, labels = _data(seed=1)
    expected = make_calibrator(calibrator_id, max_iter=3).fit_transform(logits, labels)
    with torch.no_grad():
        out = make_calibrator(calibrator_id, max_iter=3).fit_transform(logits, labels)
    assert out.dtype == torch.float32 and not out.requires_grad
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cls", [TemperatureScaling, EnsembleTemperatureScaling])
def test_temperature_is_constrained_to_the_documented_floor(cls):
    # init_temperature below the floor is raised to it; the fit cannot return
    # a temperature below 1e-6.
    logits, labels = _data(seed=2)
    cal = cls(device="cpu", init_temperature=1e-12, max_iter=3).fit(logits, labels)
    assert cal.temperature >= TEMPERATURE
    assert torch.isfinite(cal.transform(logits)).all()


def test_msc_probabilities_are_invariant_to_a_common_logit_shift():
    logits, labels = _data(seed=3)
    cal = TranslationInvariantMatrixScaling(device="cpu", max_iter=20).fit(logits, labels)
    torch.testing.assert_close(
        cal.transform(logits + 25.0), cal.transform(logits), rtol=1e-5, atol=1e-6
    )


def test_cmsop_order_guarantee_does_not_survive_the_probability_floor():
    # With input_type='probs', scores below 1e-12 are floored before mapping,
    # so their relative order is lost (documented in the class docstring).
    cal = OrderPreservingMatrixScaling(device="cpu", input_type="probs")
    cal._num_classes = 3
    cal._init_params(3)
    cal._fitted = True
    probs = torch.tensor([[[[1.0]], [[9.0e-14]], [[1.1e-13]]]])  # (1, 3, 1, 1)
    assert probs.flatten()[2] > probs.flatten()[1]  # raw order: class 2 > class 1
    out = cal.transform(probs)
    assert out.flatten()[1] >= out.flatten()[2]  # floored tie keeps class 1 first


def test_reliability_bin_edges_ignore_the_default_dtype():
    g = torch.Generator().manual_seed(7)
    probs = torch.softmax(torch.randn(2, 3, 4, 4, generator=g).double(), dim=1)
    labels = probs.argmax(1)
    try:
        torch.set_default_dtype(torch.float32)
        reference = reliability_curve(probs, labels, n_bins=6)
        torch.set_default_dtype(torch.float64)
        current = reliability_curve(probs, labels, n_bins=6)
    finally:
        torch.set_default_dtype(torch.float32)
    assert torch.equal(reference.bin_edges, current.bin_edges)
    assert reference.ece == current.ece
