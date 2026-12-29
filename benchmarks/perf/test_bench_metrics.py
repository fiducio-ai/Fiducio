"""Calibration metrics, boundary extraction, the segmentation audit and diagnostics."""

from __future__ import annotations

import math

import fiducio


def test_negative_log_likelihood(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    value = benchmark(fiducio.negative_log_likelihood, eval_probs, labels)

    assert math.isfinite(value)


def test_brier_score(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    value = benchmark(fiducio.brier_score, eval_probs, labels)

    assert math.isfinite(value)


def test_expected_calibration_error(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    value = benchmark(fiducio.expected_calibration_error, eval_probs, labels, n_bins=50)

    assert math.isfinite(value)


def test_expected_calibration_error_per_case(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    value = benchmark(
        fiducio.expected_calibration_error, eval_probs, labels, n_bins=50, reduction="case"
    )

    assert math.isfinite(value)


def test_reliability_curve(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    curve = benchmark(fiducio.reliability_curve, eval_probs, labels)

    assert math.isfinite(curve.ece)


def test_boundary_mask(benchmark, eval_volume):
    _, labels = eval_volume

    mask = benchmark(fiducio.boundary_mask, labels, dilation=2)

    assert mask.shape == labels.shape


def test_boundary_aware_ece(benchmark, eval_probs, eval_volume):
    _, labels = eval_volume

    value = benchmark(fiducio.boundary_aware_ece, eval_probs, labels)

    assert math.isfinite(value)


def test_segmentation_audit(benchmark, eval_probs, eval_volume):
    logits, labels = eval_volume
    calibrated = (logits / 2.5).softmax(1)

    audit = benchmark(fiducio.segmentation_audit, eval_probs, calibrated, labels)

    assert audit.n_images == labels.shape[0]


def test_diagnose(benchmark, eval_volume):
    logits, labels = eval_volume

    report = benchmark(fiducio.diagnose, logits, labels, min_images=1)

    assert report is not None
