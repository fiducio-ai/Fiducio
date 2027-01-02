"""Regressions from the 2027-01-02 library audit."""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
import torch

from conftest import synthetic_logits
from fiducio import (
    ArgmaxPreservingMatrixScaling,
    BinaryIsotonicCalibration,
    EnsembleTemperatureScaling,
    TemperatureScaling,
    compare_calibrators,
    diagnose,
    load_calibrator,
    two_channel_from_binary,
)
from fiducio.calibrators.class_conditional import _ClassConditionalBase


def test_binary_isotonic_bin_means_stay_within_unit_interval_and_roundtrip(tmp_path):
    # Prefix-sum subtraction in float64 previously pushed x[-1] above 1.0 by 1 ULP,
    # causing load_calibrator() to reject a freshly saved checkpoint.
    logits = torch.tensor([[0.0, -35.0], [0.0, 0.0], [0.0, 0.0], [0.0, 50.0]], dtype=torch.float32)
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    cal = BinaryIsotonicCalibration(input_type="logits", device="cpu").fit(logits, y)
    assert cal.x is not None
    assert bool((cal.x >= 0.0).all()) and bool((cal.x <= 1.0).all())
    assert bool((cal.x[1:] > cal.x[:-1]).all())

    path = tmp_path / "iso.pt"
    cal.save(path)
    loaded = load_calibrator(path)
    torch.testing.assert_close(loaded.transform(logits), cal.transform(logits))

    # Also exercise realistic confident binary logits across many seeds.
    for seed in range(25):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(4, 2, 16, 16, generator=g) * 15.0
        labels = (z[:, 1] > z[:, 0]).long()
        flip = torch.rand(labels.shape, generator=g) < 0.05
        labels[flip] = 1 - labels[flip]
        iso = BinaryIsotonicCalibration(device="cpu").fit(z, labels)
        assert iso.x is not None
        assert bool((iso.x >= 0.0).all()) and bool((iso.x <= 1.0).all())
        assert iso.x.numel() == 1 or bool((iso.x[1:] > iso.x[:-1]).all())
        p = tmp_path / f"iso_{seed}.pt"
        iso.save(p)
        reloaded = load_calibrator(p)
        torch.testing.assert_close(reloaded.transform(z), iso.transform(z))


@pytest.mark.parametrize("method", ["transform", "predict_proba", "decision_function"])
def test_cmsap_cold_cache_inference_mode_does_not_poison_subsequent_fits(method):
    logits, labels = synthetic_logits((4, 3, 4, 4), seed=601)
    cal = ArgmaxPreservingMatrixScaling(device="cpu", max_iter=2).fit(logits, labels)

    # Clear the class-level cache and warm it inside torch.inference_mode().
    _ClassConditionalBase._competitor_indices.cache_clear()
    with torch.inference_mode():
        getattr(cal, method)(logits)

    # Subsequent fits (joint, independent, regularized, L-BFGS) must not see an
    # inference tensor in autograd.
    for kwargs in (
        {"max_iter": 2, "lambda_reg": 0.1},
        {"max_iter": 2, "lambda_reg": 0.1, "independent_experts": True},
        {"optimizer": "lbfgs", "max_iter": 2, "lambda_reg": 0.1},
    ):
        fitted = ArgmaxPreservingMatrixScaling(device="cpu", **kwargs).fit(logits, labels)
        assert fitted.is_fitted
        assert torch.isfinite(fitted.transform(logits)).all()


@pytest.mark.parametrize("cls", [TemperatureScaling, EnsembleTemperatureScaling])
def test_unfitted_extreme_init_temperature_roundtrips(tmp_path, cls):
    cal = cls(device="cpu", init_temperature=1e308)
    path = tmp_path / f"{cls.__name__}.pt"
    cal.save(path)
    loaded = load_calibrator(path)
    assert not loaded.is_fitted
    assert loaded.temperature == pytest.approx(float(torch.finfo(torch.float32).max))


def test_save_calibrator_rejects_corrupted_builtin_state_before_writing(tmp_path):
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=602)
    cal = TemperatureScaling(device="cpu", max_iter=2).fit(logits, labels)
    cal.temperature = float("nan")
    target = tmp_path / "never_created" / "bad.pt"
    with pytest.raises(ValueError, match="saved parameter temperature must be a finite"):
        cal.save(target)
    assert not target.exists()
    assert not target.parent.exists()


@pytest.mark.parametrize("flag", ["require_argmax_preserving", "require_order_preserving"])
@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None, torch.tensor([1, 2])])
def test_compare_calibrators_rejects_non_bool_preservation_flags(flag, bad):
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=603)
    with pytest.raises(ValueError, match=f"{flag} must be a bool"):
        compare_calibrators(
            logits,
            labels,
            val_predictions=logits,
            val_targets=labels,
            calibrators={"TS": TemperatureScaling(device="cpu")},
            **{flag: bad},
        )


def test_compare_calibrators_accepts_numpy_bool_preservation_flags():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=604)
    result = compare_calibrators(
        logits,
        labels,
        val_predictions=logits,
        val_targets=labels,
        calibrators={"TS": TemperatureScaling(device="cpu")},
        require_argmax_preserving=np.bool_(True),  # type: ignore[arg-type]
        require_order_preserving=np.bool_(True),  # type: ignore[arg-type]
    )
    assert result.best_name == "TS"


@pytest.mark.parametrize(
    "threshold",
    [np.float32(0.1), np.float16(0.25), Fraction(1, 10), 0],
)
def test_diagnose_normalizes_real_thresholds_for_json_export(threshold):
    logits, labels = synthetic_logits((3, 3, 4, 4), seed=605)
    soft_targets = torch.softmax(torch.randn_like(logits), dim=1)
    for targets in (labels, soft_targets):
        report = diagnose(
            logits,
            targets,
            n_boot=0,
            min_images=1,
            dice_failure_threshold=threshold,  # type: ignore[arg-type]
            min_class_fraction=threshold,  # type: ignore[arg-type]
        )
        assert type(report.failures.threshold) is float
        encoded = json.dumps(report.to_dict(), allow_nan=False)
        assert isinstance(encoded, str)


@pytest.mark.parametrize("bad", [1.0 + 1e-10, -1e-50, -1e-10, 1.0 + 1e-7])
def test_two_channel_from_binary_validates_float64_before_cast(bad):
    scores = torch.tensor([[[bad]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="fall outside \\[0, 1\\]"):
        two_channel_from_binary(scores, input_type="probs")


def test_diagnose_resolves_device_from_buffer_only_model():
    class _CapturedDevice(RuntimeError):
        pass

    class BufferOnlyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.empty(1, device="meta"))
            self.seen_device: torch.device | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_device = x.device
            raise _CapturedDevice()

    logits, labels = synthetic_logits((2, 3, 4, 4), seed=606)
    model = BufferOnlyModel()
    with pytest.raises(_CapturedDevice):
        diagnose(model, [(logits, labels)], n_boot=0)
    assert model.seen_device == torch.device("meta")
