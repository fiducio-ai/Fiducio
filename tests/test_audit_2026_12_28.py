"""Regressions and stress checks from the 2026-12-28 audit."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from conftest import synthetic_logits
from fiducio import (
    TemperatureScaling,
    boundary_mask,
    diagnose,
    load_calibrator,
    mean_human_response,
    negative_log_likelihood,
    reliability_curve,
    two_channel_from_binary,
)

CLASS_CONDITIONAL_IDS = [
    "class_conditional_matrix_scaling",
    "argmax_preserving_matrix_scaling",
    "order_preserving_matrix_scaling",
]


def test_calibrator_ignore_index_rejects_bool_float_and_string():
    for bad in (True, False, 1.5, "3", None, 2**100, -(2**63) - 1):
        with pytest.raises((TypeError, ValueError), match="ignore_index"):
            TemperatureScaling(device="cpu", ignore_index=bad)  # type: ignore[arg-type]
    assert TemperatureScaling(device="cpu", ignore_index=np.int64(-7)).ignore_index == -7


def test_mutated_calibrator_ignore_index_is_validated_before_fit_and_config():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=501)
    cal = TemperatureScaling(device="cpu", max_iter=2).fit(logits, labels)
    before = cal.transform(logits)
    for bad in (True, 1.5, "3", 2**100):
        cal.ignore_index = bad
        with pytest.raises((TypeError, ValueError), match="ignore_index"):
            cal.get_config()
        with pytest.raises((TypeError, ValueError), match="ignore_index"):
            cal.fit(logits, labels)
        torch.testing.assert_close(cal.transform(logits), before)
    cal.ignore_index = -100
    cal.get_config()


def test_calibrator_rejects_unhashable_input_type_cleanly():
    with pytest.raises(ValueError, match="input_type"):
        TemperatureScaling(device="cpu", input_type=[1])  # type: ignore[arg-type]
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=502)
    cal = TemperatureScaling(device="cpu", max_iter=2)
    cal.input_type = {"a": 1}  # type: ignore[assignment]
    with pytest.raises(ValueError, match="input_type"):
        cal.fit(logits, labels)


@pytest.mark.parametrize("calibrator_id", CLASS_CONDITIONAL_IDS)
def test_independent_experts_requires_a_real_bool(calibrator_id):
    from fiducio.registry import get_calibrator_class

    cls = get_calibrator_class(calibrator_id)
    for bad in (1, 0, "true", [True], torch.tensor([1.0, 1.0])):
        with pytest.raises(ValueError, match="independent_experts must be a bool"):
            cls(device="cpu", independent_experts=bad)
    cal = cls(device="cpu", max_iter=2)
    cal.independent_experts = 1
    with pytest.raises(ValueError, match="independent_experts must be a bool"):
        cal.get_config()


@pytest.mark.parametrize("calibrator_id", CLASS_CONDITIONAL_IDS)
def test_load_calibrator_wraps_bad_config_values(tmp_path, calibrator_id):
    from fiducio.registry import get_calibrator_class

    logits, labels = synthetic_logits((2, 3, 4, 4), seed=503)
    cls = get_calibrator_class(calibrator_id)
    cal = cls(device="cpu", max_iter=2).fit(logits, labels)
    path = tmp_path / "cal.pt"
    corrupted = tmp_path / "corrupted.pt"
    cal.save(path)
    base_payload = torch.load(path, weights_only=True)

    for key, bad in (
        ("independent_experts", torch.tensor([1.0, 1.0])),
        ("ignore_index", 1.5),
        ("input_type", [1]),
    ):
        payload = dict(base_payload)
        payload["config"] = dict(base_payload["config"])
        payload["config"][key] = bad
        torch.save(payload, corrupted)
        with pytest.raises(ValueError, match="invalid saved calibrator configuration"):
            load_calibrator(corrupted)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_two_channel_from_binary_validates_probability_range_and_finiteness(bad):
    scores = torch.tensor([[[bad]]])
    with pytest.raises(ValueError, match="scores"):
        two_channel_from_binary(scores, input_type="probs")


def test_two_channel_from_binary_probs_accepts_boundaries():
    scores = torch.tensor([[[0.0, 0.25, 1.0]]])
    out = two_channel_from_binary(scores, input_type="probs")
    torch.testing.assert_close(out, torch.tensor([[[1.0, 0.75, 0.0], [0.0, 0.25, 1.0]]]))
    torch.testing.assert_close(out.sum(dim=1), torch.ones(1, 3))


@pytest.mark.parametrize("bad", [2**64, -(2**63) - 1, 2**100, -(2**100)])
def test_diagnose_seed_range_is_validated_even_without_bootstrap(bad):
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=504)
    for n_boot in (0, 2):
        with pytest.raises(ValueError, match="seed"):
            diagnose(logits, labels, n_boot=n_boot, seed=bad)


def test_diagnose_seed_range_accepts_torch_limits():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=505)
    for seed in (-(1 << 63), (1 << 64) - 1):
        report = diagnose(logits, labels, n_boot=2, seed=seed)
        assert report.n_images == 2


def test_diagnose_model_complex_output_and_non_iterable_loader():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=506)

    class ComplexModel(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.complex64)

    class IdentityModel(torch.nn.Module):
        def forward(self, x):
            return x

    with pytest.raises(TypeError, match="complex tensors are not supported"):
        diagnose(ComplexModel(), [(logits, labels)], n_boot=0)
    with pytest.raises(ValueError, match="labels must be a DataLoader"):
        diagnose(IdentityModel(), 42)


@pytest.mark.parametrize("bad", [True, 1.5, "3", 2**100])
def test_metrics_and_helpers_validate_ignore_index(bad):
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=507)
    probs = logits.softmax(dim=1)
    with pytest.raises((TypeError, ValueError), match="ignore_index"):
        negative_log_likelihood(probs, labels, ignore_index=bad)
    with pytest.raises((TypeError, ValueError), match="ignore_index"):
        reliability_curve(probs, labels, ignore_index=bad)
    with pytest.raises((TypeError, ValueError), match="ignore_index"):
        boundary_mask(labels, ignore_index=bad)
    annotations = torch.full((1, 2, 2, 2), -100, dtype=torch.long)
    with pytest.raises((TypeError, ValueError), match="ignore_index"):
        mean_human_response(annotations, num_classes=3, ignore_index=bad)


def test_metrics_accept_numpy_ignore_index():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=508)
    probs = logits.softmax(dim=1)
    expected = negative_log_likelihood(probs, labels)
    assert negative_log_likelihood(probs, labels, ignore_index=np.int64(-100)) == expected


def test_commit_candidate_removes_attributes_and_slots_deleted_during_fit():
    class DroppingDictCalibrator(TemperatureScaling):
        def _fit_core(self, z_flat, y_flat, num_classes):
            if hasattr(self, "stale"):
                del self.stale
            super()._fit_core(z_flat, y_flat, num_classes)

    class DroppingSlotCalibrator(TemperatureScaling):
        __slots__ = ("stale_slot",)

        def _fit_core(self, z_flat, y_flat, num_classes):
            if hasattr(self, "stale_slot"):
                del self.stale_slot
            super()._fit_core(z_flat, y_flat, num_classes)

    logits, labels = synthetic_logits((2, 3, 4, 4), seed=509)
    cal = DroppingDictCalibrator(device="cpu", max_iter=2)
    cal.stale = "old"
    cal.fit(logits, labels)
    assert cal.is_fitted and not hasattr(cal, "stale")

    slotted = DroppingSlotCalibrator(device="cpu", max_iter=2)
    slotted.stale_slot = "old"
    slotted.fit(logits, labels)
    assert slotted.is_fitted and not hasattr(slotted, "stale_slot")


def test_diagnose_high_class_count_bootstrap_stress():
    # 64 classes x 48 images x 64 bootstrap resamples exercises the dense
    # per-class bootstrap tensors without making the regression test slow.
    torch.manual_seed(510)
    n_images, num_classes = 48, 64
    logits = torch.randn(n_images, num_classes, 2, 2)
    labels = torch.randint(0, num_classes, (n_images, 2, 2))
    report = diagnose(logits, labels, n_boot=64, seed=7, min_images=10)
    assert report.n_images == n_images
    assert len(report.classes) == num_classes
    assert all(math.isfinite(report.metrics[k][0]) for k in ("ece", "nll", "brier", "gap"))
    assert report == diagnose(logits, labels, n_boot=64, seed=7, min_images=10)
