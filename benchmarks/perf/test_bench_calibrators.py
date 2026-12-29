"""Fit and transform cost of every registered calibrator, with default settings."""

from __future__ import annotations

import pytest
import torch

from fiducio import Calibrator
from fiducio.registry import get_calibrator_class

MULTICLASS_IDS = [
    "temperature_scaling",
    "ensemble_temperature_scaling",
    "vector_scaling",
    "matrix_scaling",
    "translation_invariant_matrix_scaling",
    "dirichlet_calibration",
    "class_conditional_matrix_scaling",
    "argmax_preserving_matrix_scaling",
    "order_preserving_matrix_scaling",
]
TRANSFORM_IDS = [
    "temperature_scaling",
    "matrix_scaling",
    "dirichlet_calibration",
    "class_conditional_matrix_scaling",
    "order_preserving_matrix_scaling",
]


def _calibrator(calibrator_id: str) -> Calibrator:
    calibrator: Calibrator = get_calibrator_class(calibrator_id)(device="cpu")
    return calibrator


@pytest.mark.parametrize("calibrator_id", MULTICLASS_IDS)
def test_fit(benchmark, calibrator_id, fit_split):
    logits, labels = fit_split

    calibrator = benchmark(lambda: _calibrator(calibrator_id).fit(logits, labels))

    assert calibrator.is_fitted


def test_fit_binary_isotonic(benchmark, fit_split_binary):
    logits, labels = fit_split_binary

    calibrator = benchmark(lambda: _calibrator("binary_isotonic_calibration").fit(logits, labels))

    assert calibrator.is_fitted


@pytest.fixture(scope="module")
def fitted(fit_split) -> dict[str, Calibrator]:
    logits, labels = fit_split
    return {cid: _calibrator(cid).fit(logits, labels) for cid in TRANSFORM_IDS}


@pytest.mark.parametrize("calibrator_id", TRANSFORM_IDS)
def test_transform(benchmark, calibrator_id, fitted, eval_volume):
    logits, _ = eval_volume
    calibrator = fitted[calibrator_id]

    probs = benchmark(calibrator.transform, logits)

    assert probs.shape == logits.shape
    assert torch.isfinite(probs).all()
