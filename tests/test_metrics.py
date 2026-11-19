"""Tests for calibration metrics."""

from __future__ import annotations

import math

import pytest
import torch

from conftest import synthetic_logits, to_probs
from fiducio import (
    average_calibration_error,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    reliability_curve,
    unweighted_calibration_error,
)


def test_perfect_predictions_have_zero_metrics():
    labels = torch.tensor([[0, 1, 2]])
    probs = torch.zeros(1, 3, 3)
    for i, c in enumerate([0, 1, 2]):
        probs[0, c, i] = 1.0
    assert negative_log_likelihood(probs, labels) < 1e-5
    assert brier_score(probs, labels) < 1e-6
    assert expected_calibration_error(probs, labels) < 1e-6
    assert average_calibration_error(probs, labels) < 1e-6


def test_nll_matches_manual():
    probs = torch.tensor([[[0.7], [0.2], [0.1]]])  # (1, 3, 1)
    labels = torch.tensor([[0]])
    assert math.isclose(negative_log_likelihood(probs, labels), -math.log(0.7), rel_tol=1e-5)


def test_metrics_respect_mask_and_ignore_index():
    logits, labels = synthetic_logits((2, 3, 6, 6), seed=40)
    probs = to_probs(logits)
    full = negative_log_likelihood(probs, labels)
    labels_ignored = labels.clone()
    labels_ignored[0] = -100
    partial = negative_log_likelihood(probs, labels_ignored)
    assert not math.isclose(full, partial)
    mask = torch.ones(2, 6, 6, dtype=torch.bool)
    mask[0] = False
    masked = negative_log_likelihood(probs, labels, mask=mask)
    assert math.isclose(masked, partial, rel_tol=1e-5)


def test_ece_and_ace_match_hand_computed_values():
    probs = torch.tensor([[[0.9, 0.8, 0.6, 0.2], [0.05, 0.1, 0.2, 0.7], [0.05, 0.1, 0.2, 0.1]]])
    labels = torch.tensor([[0, 0, 1, 1]])
    curve = reliability_curve(probs, labels, n_bins=5)
    assert curve.bin_counts.tolist() == [0, 0, 1, 2, 1]
    assert curve.bin_confidence.tolist() == pytest.approx([0.0, 0.0, 0.6, 0.75, 0.9], abs=1e-6)
    assert curve.bin_accuracy.tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0, 1.0], abs=1e-6)
    assert curve.ece == pytest.approx(0.3, abs=1e-6)
    assert curve.ace == pytest.approx((0.6 + 0.25 + 0.1) / 3, abs=1e-6)
    assert expected_calibration_error(probs, labels, n_bins=5) == pytest.approx(0.3, abs=1e-6)
    assert average_calibration_error(probs, labels, n_bins=5) == pytest.approx(
        (0.6 + 0.25 + 0.1) / 3, abs=1e-6
    )


def test_ace_gives_sparse_bins_equal_weight_unlike_ece():
    # A large, well-calibrated bin (confidence ~0.95, accuracy ~0.95) and a
    # small, badly-calibrated bin (confidence ~0.55, accuracy ~1.0) land in
    # different confidence bins. ECE is dominated by the populous bin; ACE
    # gives the sparse, badly-calibrated bin equal weight.
    n_large, n_small = 1000, 10
    probs_large = torch.tensor([0.95, 0.05]).repeat(n_large, 1)
    labels_large = torch.zeros(n_large, dtype=torch.long)
    labels_large[: int(0.05 * n_large)] = 1  # ~5% wrong -> accuracy ~0.95

    probs_small = torch.tensor([0.55, 0.45]).repeat(n_small, 1)
    labels_small = torch.zeros(n_small, dtype=torch.long)  # all correct -> gap ~0.45

    probs = torch.cat([probs_large, probs_small], dim=0)
    labels = torch.cat([labels_large, labels_small], dim=0)

    curve = reliability_curve(probs, labels, n_bins=10)
    assert curve.ece < 0.05, "ECE should be dominated by the large, well-calibrated bin"
    assert curve.ace > 0.15, "ACE should reflect the small, badly-calibrated bin fully"
    assert curve.ace > curve.ece


def test_empty_valid_returns_nan():
    probs = to_probs(torch.randn(1, 3, 4, 4))
    labels = torch.full((1, 4, 4), -100, dtype=torch.long)
    assert math.isnan(negative_log_likelihood(probs, labels))
    assert math.isnan(expected_calibration_error(probs, labels))
    assert math.isnan(average_calibration_error(probs, labels))
    assert math.isnan(brier_score(probs, labels))
    # Non-finite predictions at ignored voxels do not turn that NaN into an error.
    probs[0, 0, 0, 0] = float("nan")
    assert math.isnan(negative_log_likelihood(probs, labels))


def test_nan_predictions_at_ignore_index_voxels_are_excluded():
    logits, labels = synthetic_logits((2, 3, 6, 6), seed=41)
    probs = to_probs(logits)
    ignored = labels.clone()
    ignored[0, 0, 0] = -100
    contaminated = probs.clone()
    contaminated[0, :, 0, 0] = float("nan")
    assert negative_log_likelihood(contaminated, ignored) == pytest.approx(
        negative_log_likelihood(probs, ignored)
    )
    assert reliability_curve(contaminated, ignored, n_bins=5).ece == pytest.approx(
        reliability_curve(probs, ignored, n_bins=5).ece
    )
    # A NaN at a voxel that is actually labelled still fails validation.
    with pytest.raises(ValueError, match="non-finite"):
        negative_log_likelihood(contaminated, labels)


def test_binning_boundaries_and_edge_n_bins():
    # A confidence of exactly 1.0 lands in the last bin, not dropped.
    p = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    labels = torch.tensor([0, 0])
    curve = reliability_curve(p, labels, n_bins=5)
    assert curve.bin_counts.tolist() == [0, 0, 1, 0, 1]
    assert curve.ece == pytest.approx(0.25, abs=1e-6)
    # A class-conditional confidence of exactly 0.0 lands in the first bin.
    p = torch.tensor([[0.0, 1.0], [0.5, 0.5]])
    labels = torch.tensor([1, 0])
    curve = reliability_curve(p, labels, n_bins=5, class_index=0)
    assert curve.bin_counts.tolist() == [1, 0, 1, 0, 0]
    # n_bins=1 puts everything in a single bin; n_bins > N leaves most empty.
    p = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    labels = torch.tensor([0, 1])
    assert reliability_curve(p, labels, n_bins=1).ece == pytest.approx(0.15, abs=1e-6)
    assert reliability_curve(p, labels, n_bins=100).ece == pytest.approx(0.15, abs=1e-6)


def test_saturated_probabilities_are_stable():
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])
    assert negative_log_likelihood(p, labels) < 1e-5
    assert brier_score(p, labels) == 0.0
    assert expected_calibration_error(p, labels) == 0.0
    # A zero probability on the true class caps the NLL at log(1e-12), not inf.
    p = torch.tensor([[1.0, 0.0]])
    assert negative_log_likelihood(p, torch.tensor([1])) == pytest.approx(math.log(1e12), rel=1e-3)


def test_half_precision_inputs_stay_finite():
    labels = torch.tensor([0, 1])
    for dtype in (torch.float16, torch.bfloat16):
        p = torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=dtype)
        assert math.isfinite(negative_log_likelihood(p, labels))
        assert math.isfinite(brier_score(p, labels))
        assert math.isfinite(expected_calibration_error(p, labels))


def test_float64_matches_closed_form():
    p = torch.tensor([[0.7, 0.3], [0.4, 0.6]], dtype=torch.float64)
    labels = torch.tensor([0, 1])
    assert negative_log_likelihood(p, labels) == pytest.approx(
        -(math.log(0.7) + math.log(0.6)) / 2, rel=1e-12
    )
    assert brier_score(p, labels) == pytest.approx(
        ((0.7 - 1) ** 2 + 0.3**2 + 0.4**2 + (0.6 - 1) ** 2) / 2, rel=1e-12
    )


def test_3d_and_noncontig_inputs_match_closed_form():
    # 3D volume: class axis is dim 1, each voxel sums to 1.
    p = torch.tensor([[[0.7, 0.5], [0.3, 0.5]], [[0.4, 0.2], [0.6, 0.8]]])
    labels = torch.tensor([[0, 0], [1, 1]])
    assert negative_log_likelihood(p, labels) == pytest.approx(
        -(math.log(0.7) + math.log(0.5) + math.log(0.6) + math.log(0.8)) / 4, rel=1e-5
    )
    assert brier_score(p, labels) == pytest.approx(
        (
            (0.7 - 1) ** 2
            + 0.3**2
            + (0.5 - 1) ** 2
            + 0.5**2
            + 0.4**2
            + (0.6 - 1) ** 2
            + 0.2**2
            + (0.8 - 1) ** 2
        )
        / 4,
        rel=1e-5,
    )
    # Non-contiguous (strided) predictions give the same result as the subset.
    p = torch.tensor([[0.7, 0.3], [0.4, 0.6], [0.5, 0.5]])
    labels = torch.tensor([0, 1, 0])
    sub = p[::2]
    assert negative_log_likelihood(sub, labels[:2]) == pytest.approx(
        -(math.log(0.7) + math.log(0.5)) / 2, rel=1e-5
    )
    assert brier_score(sub, labels[:2]) == pytest.approx(
        ((0.7 - 1) ** 2 + 0.3**2 + 0.5**2 + 0.5**2) / 2, rel=1e-5
    )


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_n_bins_rejects_non_positive_integers(bad):
    with pytest.raises(ValueError, match="n_bins"):
        reliability_curve(torch.tensor([[0.3, 0.7]]), torch.tensor([1]), n_bins=bad)


def test_scalar_metrics_match_curve():
    p = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    labels = torch.tensor([0, 1, 0])
    for n_bins in (1, 3, 15, 50):
        curve = reliability_curve(p, labels, n_bins=n_bins)
        assert expected_calibration_error(p, labels, n_bins=n_bins) == curve.ece
        assert unweighted_calibration_error(p, labels, n_bins=n_bins) == curve.ace
        class_curve = reliability_curve(p, labels, n_bins=n_bins, class_index=1)
        assert (
            expected_calibration_error(p, labels, n_bins=n_bins, class_index=1) == class_curve.ece
        )


def test_class_conditional_ece_closed_form():
    p = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.2, 0.7]])
    labels = torch.tensor([2, 1])
    # class 2: confs [0.5, 0.7], accs [1, 0]; n_bins=2 -> gaps 0.5 and 0.7.
    assert expected_calibration_error(p, labels, class_index=2, n_bins=2) == pytest.approx(
        0.5 * 0.5 + 0.5 * 0.7, abs=1e-6
    )


def test_non_probability_inputs_are_rejected():
    # Out-of-range values trip the [0, 1] check; a sub-1 sum trips the normalisation check.
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        negative_log_likelihood(torch.tensor([[7, 3], [4, 6]]), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="sum to 1"):
        negative_log_likelihood(torch.tensor([[0.7, 0.2], [0.4, 0.6]]), torch.tensor([0, 1]))


def test_masked_soft_target_matches_reference_and_is_not_copied():
    # (B=1, C=3, 2x2 spatial); the bottom-right voxel is masked out.
    p = torch.tensor(
        [
            [
                [[0.7, 0.2], [0.1, 0.6]],
                [[0.2, 0.3], [0.4, 0.3]],
                [[0.1, 0.5], [0.5, 0.1]],
            ]
        ]
    )
    q = torch.tensor(
        [
            [
                [[0.5, 0.4], [0.2, 0.6]],
                [[0.3, 0.4], [0.5, 0.3]],
                [[0.2, 0.2], [0.3, 0.1]],
            ]
        ]
    )
    mask = torch.tensor([[[True, True], [True, False]]])

    # Manual reference over the three valid voxels only.
    resid = (p - q).square().sum(dim=1)
    assert brier_score(p, q, mask=mask) == pytest.approx(resid[mask].mean().item())
    nll_ref = -(q * p.log()).sum(dim=1)
    assert negative_log_likelihood(p, q, mask=mask) == pytest.approx(nll_ref[mask].mean().item())

    # Regression: a masked soft target must not be copied (the old code ran
    # masked_fill over the full (B, C, *spatial) distribution for no benefit).
    from fiducio.metrics.calibration import _voxels

    _, y, _ = _voxels(p, q, mask=mask, ignore_index=-100)
    assert y.data_ptr() == q.data_ptr()
