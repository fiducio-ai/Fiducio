"""Regressions for the top-priority audit findings (0.6.1)."""

from __future__ import annotations

import math

import pytest
import torch

from conftest import make_calibrator, synthetic_logits
from fiducio import (
    BinaryIsotonicCalibration,
    TemperatureScaling,
    expected_calibration_error,
    load_calibrator,
    negative_log_likelihood,
)
from fiducio.calibrators.class_conditional import _ClassConditionalBase
from fiducio.utils.tensors import resolve_device

CLASS_CONDITIONAL_IDS = [
    "class_conditional_matrix_scaling",
    "argmax_preserving_matrix_scaling",
    "order_preserving_matrix_scaling",
]


def test_temperature_scaling_default_adam_reaches_extreme_temperature():
    # Random labels: the NLL optimum is near-uniform probabilities, so the
    # optimal temperature is in the hundreds. Direct-T Adam used to stop near
    # T ~ 5 with a materially worse NLL and ECE.
    num_classes, n = 19, 20_000
    generator = torch.Generator().manual_seed(1)
    labels = torch.randint(0, num_classes, (n,), generator=generator)
    logits = torch.randn(n, num_classes, generator=generator) * 2.5
    cal = TemperatureScaling(device="cpu").fit(logits, labels)

    assert cal.temperature > 100.0
    probs = cal.transform(logits)
    assert float(negative_log_likelihood(probs, labels)) < math.log(num_classes) + 2e-3
    assert float(expected_calibration_error(probs, labels)) < 1e-2


@pytest.mark.parametrize(
    "calibrator_id",
    ["temperature_scaling", "matrix_scaling", "class_conditional_matrix_scaling"],
)
def test_constructor_stopping_values_are_preserved_without_patience(tmp_path, calibrator_id):
    cal = make_calibrator(calibrator_id, max_iter=2, min_delta=0.05, lr_factor=0.3)
    assert (cal.min_delta, cal.lr_factor) == (0.05, 0.3)
    config = cal.get_config()
    assert config["min_delta"] == 0.05
    assert config["lr_factor"] == 0.3
    assert "patience" not in config and "lr_patience" not in config

    # Enabling patience later must use the values supplied at construction.
    cal.patience = 2
    assert (cal.min_delta, cal.lr_factor) == (0.05, 0.3)
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=93)
    val_logits, val_labels = synthetic_logits((2, 3, 4, 4), seed=94)
    cal.fit(logits, labels, val_predictions=val_logits, val_targets=val_labels)

    path = tmp_path / "stopping.pt"
    cal.save(path)
    loaded = load_calibrator(path)
    assert (loaded.patience, loaded.min_delta, loaded.lr_factor) == (2, 0.05, 0.3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_delta": -0.1}, "min_delta must be >= 0"),
        ({"lr_factor": 1.0}, "lr_factor must be in"),
    ],
)
def test_invalid_stopping_values_rejected_without_patience(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TemperatureScaling(device="cpu", **kwargs)


@pytest.mark.parametrize(
    ("calibrator_id", "attribute", "bad", "good", "message"),
    [
        ("temperature_scaling", "max_iter", 0, 2, "max_iter must be > 0"),
        ("temperature_scaling", "lr", -1.0, 0.05, "lr must be finite and positive"),
        (
            "temperature_scaling",
            "init_temperature",
            0.0,
            1.0,
            "init_temperature must be finite and positive",
        ),
        ("matrix_scaling", "lambda_reg", -1.0, 0.1, "lambda_reg must be finite and non-negative"),
        (
            "class_conditional_matrix_scaling",
            "lambda_reg",
            -1.0,
            0.1,
            "lambda_reg must be finite and non-negative",
        ),
        (
            "argmax_preserving_matrix_scaling",
            "init_alpha",
            -1.0,
            1.0,
            "init_alpha must be finite and positive",
        ),
    ],
)
def test_mutated_hyperparameters_are_validated_before_fit_config_and_save(
    tmp_path, calibrator_id, attribute, bad, good, message
):
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=90)
    cal = make_calibrator(calibrator_id, max_iter=2)
    cal.fit(logits, labels)
    before = cal.transform(logits)

    setattr(cal, attribute, bad)
    with pytest.raises(ValueError, match=message):
        cal.get_config()
    with pytest.raises(ValueError, match=message):
        cal.fit(logits, labels)
    torch.testing.assert_close(cal.transform(logits), before)
    path = tmp_path / "nested" / "mutated.pt"
    with pytest.raises(ValueError, match=message):
        cal.save(path)
    assert not path.exists() and not path.parent.exists()

    setattr(cal, attribute, good)
    cal.save(path)
    loaded = load_calibrator(path)
    assert loaded.get_config() == cal.get_config()
    torch.testing.assert_close(loaded.transform(logits), before)


def test_mutated_isotonic_n_bins_is_validated(tmp_path):
    generator = torch.Generator().manual_seed(91)
    scores = torch.rand(1, 4, 5, generator=generator)
    probs = torch.stack([1 - scores, scores], dim=1)
    labels = (scores > 0.5).long()
    cal = BinaryIsotonicCalibration(input_type="probs", n_bins=4, device="cpu").fit(probs, labels)
    before = cal.transform(probs)

    cal.n_bins = 0
    with pytest.raises(ValueError, match="n_bins must be an integer >= 1"):
        cal.get_config()
    with pytest.raises(ValueError, match="n_bins must be an integer >= 1"):
        cal.fit(probs, labels)
    torch.testing.assert_close(cal.transform(probs), before)
    path = tmp_path / "nested" / "isotonic.pt"
    with pytest.raises(ValueError, match="n_bins must be an integer >= 1"):
        cal.save(path)
    assert not path.exists() and not path.parent.exists()

    cal.n_bins = 4
    cal.save(path)
    loaded = load_calibrator(path)
    assert loaded.n_bins == 4
    torch.testing.assert_close(loaded.transform(probs), before)


def test_default_device_is_cpu_even_when_cuda_is_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device(None) == torch.device("cpu")
    cal = TemperatureScaling()
    assert cal.device.type == "cpu"
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=92)
    out = cal.fit_transform(logits, labels)
    assert out.device.type == "cpu"


@pytest.mark.parametrize("calibrator_id", CLASS_CONDITIONAL_IDS)
def test_vectorized_regularizer_matches_per_expert_loop(calibrator_id):
    torch.manual_seed(95)
    cal = make_calibrator(calibrator_id, lambda_reg=0.4, mu_reg=0.2)
    num_classes = 4
    cal._init_params(num_classes)
    raw_b = cal._raw_b.detach() + torch.randn_like(cal._raw_b) * 0.2
    raw_mu = cal._raw_mu.detach() + torch.randn_like(cal._raw_mu) * 0.2

    def reference(b, mu):
        return torch.stack(
            [
                cal._ms_regularization(
                    *cal._logit_affine(num_classes, c, cal._positive(b[c]), cal._positive(mu[c])),
                    cal.lambda_reg,
                    cal.mu_reg,
                )
                for c in range(num_classes)
            ]
        ).mean()

    actual = cal._regularization_terms(raw_b, raw_mu, num_classes)
    expected = reference(raw_b, raw_mu)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    raw_b_grad = raw_b.clone().requires_grad_(True)
    raw_mu_grad = raw_mu.clone().requires_grad_(True)
    actual_grad = torch.autograd.grad(
        cal._regularization_terms(raw_b_grad, raw_mu_grad, num_classes),
        [raw_b_grad, raw_mu_grad],
    )
    raw_b_ref = raw_b.clone().requires_grad_(True)
    raw_mu_ref = raw_mu.clone().requires_grad_(True)
    expected_grad = torch.autograd.grad(reference(raw_b_ref, raw_mu_ref), [raw_b_ref, raw_mu_ref])
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


def test_competitor_indices_are_cached():
    first = _ClassConditionalBase._competitor_indices(5, torch.device("cpu"))
    second = _ClassConditionalBase._competitor_indices(5, torch.device("cpu"))
    assert first is second
    assert first.shape == (5, 4)


@pytest.mark.parametrize("calibrator_id", CLASS_CONDITIONAL_IDS)
def test_grouped_routing_matches_per_expert_reference_with_empty_group(calibrator_id):
    logits, labels = synthetic_logits((2, 4, 6, 6), seed=97)
    logits[:, 3] -= 100.0  # class 3 never wins the argmax
    cal = make_calibrator(calibrator_id, max_iter=2).fit(logits, labels)
    logp = torch.log_softmax(logits, dim=1)
    flat = logp.movedim(1, -1).reshape(-1, 4)
    actual = cal._route(flat, 4)

    expected = torch.empty_like(flat)
    top = flat.argmax(dim=1)
    for c in range(4):
        idx = torch.nonzero(top == c, as_tuple=False).squeeze(1)
        if idx.numel():
            expected[idx] = cal._expert_logits(
                flat[idx], c, cal._positive(cal._raw_b[c]), cal._positive(cal._raw_mu[c])
            )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-5)
