"""Tests for segmentation evaluation metrics, case reduction, and audit."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
import torch

from conftest import synthetic_logits, to_probs
from fiducio.metrics import (
    SegmentationAudit,
    average_calibration_error,
    ba_ece,
    boundary_aware_ece,
    boundary_mask,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    segmentation_audit,
    unweighted_calibration_error,
)

# ---------------------------------------------------------------------------
# boundary_mask
# ---------------------------------------------------------------------------


def test_boundary_mask_2d_full_vs_axial_exact():
    # Single foreground pixel at bottom-right corner of a 3x3 image.
    labels = torch.tensor([[[0, 0, 0], [0, 0, 0], [0, 0, 1]]], dtype=torch.long)

    axial = boundary_mask(labels, connectivity="axial")
    assert axial.dtype == torch.bool
    assert axial.shape == (1, 3, 3)
    expected_axial = torch.tensor(
        [[[False, False, False], [False, False, True], [False, True, True]]]
    )
    assert torch.equal(axial, expected_axial)

    full = boundary_mask(labels, connectivity="full")
    expected_full = torch.tensor(
        [[[False, False, False], [False, True, True], [False, True, True]]]
    )
    assert torch.equal(full, expected_full)


def test_boundary_mask_3d_full_vs_axial_exact():
    # Single foreground voxel at (2, 2, 2) in a (1, 3, 3, 3) volume.
    labels = torch.zeros((1, 3, 3, 3), dtype=torch.long)
    labels[0, 2, 2, 2] = 1

    axial = boundary_mask(labels, connectivity="axial")
    expected_axial = torch.zeros((1, 3, 3, 3), dtype=torch.bool)
    for d, h, w in [(2, 2, 2), (1, 2, 2), (2, 1, 2), (2, 2, 1)]:
        expected_axial[0, d, h, w] = True
    assert torch.equal(axial, expected_axial)

    full = boundary_mask(labels, connectivity="full")
    expected_full = torch.zeros((1, 3, 3, 3), dtype=torch.bool)
    expected_full[0, 1:3, 1:3, 1:3] = True
    assert torch.equal(full, expected_full)


def test_boundary_mask_dilation_2d_and_3d():
    # Vertical split between columns 2 and 3 in a 5x6 image.
    labels = torch.zeros((1, 5, 6), dtype=torch.long)
    labels[:, :, 3:] = 1

    d1 = boundary_mask(labels, dilation=1, connectivity="axial")
    d2 = boundary_mask(labels, dilation=2, connectivity="axial")
    d3 = boundary_mask(labels, dilation=3, connectivity="axial")

    exp1 = torch.zeros((1, 5, 6), dtype=torch.bool)
    exp1[:, :, 2:4] = True
    exp2 = torch.zeros((1, 5, 6), dtype=torch.bool)
    exp2[:, :, 1:5] = True
    exp3 = torch.ones((1, 5, 6), dtype=torch.bool)

    assert torch.equal(d1, exp1)
    assert torch.equal(d2, exp2)
    assert torch.equal(d3, exp3)

    # Diagonal point distinguishes axial (L1) vs full (Linf) dilation.
    corner = torch.zeros((1, 5, 5), dtype=torch.long)
    corner[0, 0, 0] = 1
    full_d2 = boundary_mask(corner, dilation=2, connectivity="full")
    axial_d2 = boundary_mask(corner, dilation=2, connectivity="axial")
    # (2, 2) is Linf distance 2 from (0,0) (distance 1 from (1,1)), so full_d2 includes it,
    # while axial transitions are {(0,0),(0,1),(1,0)} and L1-dilating by 1 reaches (1,1) but not (2,2).
    assert bool(full_d2[0, 2, 2]) is True
    assert bool(axial_d2[0, 2, 2]) is False
    assert bool(axial_d2[0, 1, 1]) is True

    # 3D dilation=2 grows around a single transition plane.
    vol = torch.zeros((1, 5, 3, 3), dtype=torch.long)
    vol[:, 2:, :, :] = 1
    vol_d2 = boundary_mask(vol, dilation=2, connectivity="full")
    expected_vol_d2 = torch.zeros((1, 5, 3, 3), dtype=torch.bool)
    expected_vol_d2[:, 0:4, :, :] = True
    assert torch.equal(vol_d2, expected_vol_d2)


@pytest.mark.parametrize("connectivity", ["full", "axial"])
def test_boundary_mask_valid_neighbor_rule_no_spurious_borders(connectivity):
    # Uniform valid region bordered by masked-out and ignore_index voxels -> NO boundary.
    labels = torch.ones((1, 5, 5), dtype=torch.long)
    labels[:, 0, :] = -100
    labels[:, -1, :] = 2  # different class, but masked out below
    mask = torch.ones((1, 5, 5), dtype=torch.bool)
    mask[:, -1, :] = False

    b = boundary_mask(labels, connectivity=connectivity, mask=mask, ignore_index=-100)
    assert not bool(b.any())
    # Even with dilation > 1, no valid transitions exist so mask stays empty.
    b3 = boundary_mask(labels, dilation=3, connectivity=connectivity, mask=mask, ignore_index=-100)
    assert not bool(b3.any())

    # Two distinct valid regions separated by a 1-pixel ignored barrier -> NO boundary!
    separated = torch.zeros((1, 4, 5), dtype=torch.long)
    separated[:, :, 2] = -100
    separated[:, :, 3:] = 1
    assert not bool(boundary_mask(separated, connectivity=connectivity).any())

    # Same separation via boolean mask instead of ignore_index -> NO boundary!
    separated_labels = torch.zeros((1, 4, 5), dtype=torch.long)
    separated_labels[:, :, 2:] = 1
    sep_mask = torch.ones((1, 4, 5), dtype=torch.bool)
    sep_mask[:, :, 2] = False
    assert not bool(boundary_mask(separated_labels, connectivity=connectivity, mask=sep_mask).any())

    # Valid transition adjacent to a masked voxel: dilation must NOT leak into masked voxels.
    mixed = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1]]], dtype=torch.long)
    m = torch.tensor([[[False, True, True, False], [True, True, True, True]]])
    b_dil = boundary_mask(mixed, dilation=2, connectivity=connectivity, mask=m)
    assert bool(b_dil[0, 0, 0]) is False
    assert bool(b_dil[0, 0, 3]) is False
    assert bool(b_dil[0, 0, 1]) is True
    assert bool(b_dil[0, 0, 2]) is True


def test_boundary_mask_soft_targets_2d_and_3d_and_hard_3d_disambiguation():
    # 2D soft targets (B=1, C=3, H=3, W=3) — 4D floating tensor -> returns (1, 3, 3)
    hard_2d = torch.tensor([[[0, 0, 1], [0, 0, 1], [0, 2, 2]]], dtype=torch.long)
    soft_2d = torch.nn.functional.one_hot(hard_2d, 3).permute(0, 3, 1, 2).float()
    assert torch.equal(boundary_mask(soft_2d), boundary_mask(hard_2d))

    # Masked NaN padding in soft targets is ignored; ignore_index has no effect on soft targets.
    soft_padded = soft_2d.clone()
    soft_padded[0, :, 0, 0] = float("nan")
    mask_2d = torch.ones((1, 3, 3), dtype=torch.bool)
    mask_2d[0, 0, 0] = False
    b_soft = boundary_mask(soft_padded, mask=mask_2d, ignore_index=0)
    b_hard = boundary_mask(hard_2d, mask=mask_2d, ignore_index=-100)
    assert torch.equal(b_soft, b_hard)

    # 3D hard labels (B=1, D=3, H=3, W=3) — 4D integer tensor -> returns (1, 3, 3, 3)
    hard_3d = torch.zeros((1, 3, 3, 3), dtype=torch.int32)
    hard_3d[0, 1:, :, :] = 1
    b_hard_3d = boundary_mask(hard_3d)
    assert b_hard_3d.shape == (1, 3, 3, 3)

    # 3D soft targets (B=1, C=2, D=3, H=3, W=3) — 5D floating tensor -> returns (1, 3, 3, 3)
    soft_3d = torch.nn.functional.one_hot(hard_3d.long(), 2).permute(0, 4, 1, 2, 3).float()
    assert torch.equal(boundary_mask(soft_3d), b_hard_3d)


def test_boundary_mask_edge_cases_batch_and_numpy():
    # Batch independence: item 0 is uniform, item 1 has a transition.
    labels = torch.zeros((2, 3, 3), dtype=torch.uint8)
    labels[1, :, 2] = 1
    b = boundary_mask(labels)
    assert not bool(b[0].any())
    assert bool(b[1, :, 1:].all()) and not bool(b[1, :, 0].any())

    # Empty batch and singleton spatial axes.
    empty = torch.zeros((0, 4, 4), dtype=torch.long)
    assert boundary_mask(empty).shape == (0, 4, 4)

    strip = torch.tensor([[[0, 0, 1, 1]]], dtype=torch.long)  # (1, 1, 4)
    assert torch.equal(boundary_mask(strip), torch.tensor([[[False, True, True, False]]]))
    assert torch.equal(
        boundary_mask(strip, dilation=2, connectivity="axial"),
        torch.tensor([[[True, True, True, True]]]),
    )
    assert torch.equal(
        boundary_mask(strip, dilation=2, connectivity="full"),
        torch.tensor([[[True, True, True, True]]]),
    )

    # All-ignored -> empty boundary.
    ignored = torch.full((1, 3, 3), -100, dtype=torch.long)
    assert not bool(boundary_mask(ignored).any())

    # Read-only NumPy array and numpy integer hyperparameters.
    arr = labels.numpy()
    arr.setflags(write=False)
    b_np = boundary_mask(arr, dilation=np.int64(1), ignore_index=np.int64(-100))
    assert torch.equal(b_np, b)


@pytest.mark.parametrize(
    ("args", "kwargs", "exc", "match"),
    [
        ((torch.zeros(10, dtype=torch.long),), {}, ValueError, "2D .* or 3D"),
        ((torch.zeros(4, 5, dtype=torch.long),), {}, ValueError, "2D .* or 3D"),
        ((torch.zeros(1, 2, 2, 2, 2, dtype=torch.long),), {}, ValueError, "2D .* or 3D"),
        ((torch.zeros(1, 3, 3, dtype=torch.bool),), {}, ValueError, "integer dtype"),
        ((torch.full((4, 3), 1 / 3),), {}, ValueError, "soft targets must have"),
        ((torch.full((1, 3, 4), 1 / 3),), {}, ValueError, "soft targets must have"),
        ((torch.full((1, 2, 2, 2, 2, 2), 0.5),), {}, ValueError, "soft targets must have"),
        ((torch.full((1, 2, 3, 3), 0.25),), {}, ValueError, "sum to 1"),
        (
            (torch.zeros(1, 3, 3, dtype=torch.long),),
            {"mask": torch.ones(1, 4, 4, dtype=torch.bool)},
            ValueError,
            "mask must have shape",
        ),
        ((torch.zeros(1, 3, 3, dtype=torch.long),), {"dilation": 0}, ValueError, "dilation"),
        ((torch.zeros(1, 3, 3, dtype=torch.long),), {"dilation": -2}, ValueError, "dilation"),
        ((torch.zeros(1, 3, 3, dtype=torch.long),), {"dilation": True}, ValueError, "dilation"),
        ((torch.zeros(1, 3, 3, dtype=torch.long),), {"dilation": 1.5}, ValueError, "dilation"),
        ((torch.zeros(1, 3, 3, dtype=torch.long),), {"dilation": "2"}, ValueError, "dilation"),
        (
            (torch.zeros(1, 3, 3, dtype=torch.long),),
            {"connectivity": "diag"},
            ValueError,
            "connectivity",
        ),
        (
            (torch.zeros(1, 3, 3, dtype=torch.long),),
            {"ignore_index": True},
            TypeError,
            "ignore_index",
        ),
        (
            (torch.zeros(1, 3, 3, dtype=torch.long),),
            {"ignore_index": 1.5},
            TypeError,
            "ignore_index",
        ),
    ],
)
def test_boundary_mask_invalid_inputs(args, kwargs, exc, match):
    with pytest.raises(exc, match=match):
        boundary_mask(*args, **kwargs)


# ---------------------------------------------------------------------------
# boundary_aware_ece & ba_ece
# ---------------------------------------------------------------------------


def test_ba_ece_alias_and_exact_equivalence_to_masked_ece():
    assert ba_ece is boundary_aware_ece

    for shape in [(3, 4, 8, 8), (2, 3, 4, 5, 5)]:
        logits, labels = synthetic_logits(shape, seed=101)
        probs = to_probs(logits)
        mask = torch.ones((shape[0], *shape[2:]), dtype=torch.bool)
        mask[0, ..., 0] = False
        labels = labels.clone()
        labels[0, ..., -1] = -100

        for dilation in (1, 2):
            for conn in ("full", "axial"):
                bm = boundary_mask(
                    labels, dilation=dilation, connectivity=conn, mask=mask, ignore_index=-100
                )
                ref = expected_calibration_error(probs, labels, mask=bm, n_bins=15)
                got = boundary_aware_ece(
                    probs,
                    labels,
                    mask=mask,
                    ignore_index=-100,
                    n_bins=15,
                    dilation=dilation,
                    connectivity=conn,
                )
                assert got == ref

                ref_c = expected_calibration_error(probs, labels, mask=bm, n_bins=10, class_index=1)
                got_c = ba_ece(
                    probs,
                    labels,
                    mask=mask,
                    ignore_index=-100,
                    n_bins=10,
                    class_index=1,
                    dilation=dilation,
                    connectivity=conn,
                )
                assert got_c == ref_c


def test_ba_ece_boundary_source_union_and_valid_neighbor_rule():
    # Ground truth is uniform class 0 (no GT boundary), prediction splits into classes 0 and 1.
    labels = torch.zeros((1, 4, 4), dtype=torch.long)
    probs = torch.zeros((1, 2, 4, 4))
    probs[:, 0, :, :2] = 0.8
    probs[:, 1, :, :2] = 0.2
    probs[:, 0, :, 2:] = 0.3
    probs[:, 1, :, 2:] = 0.7

    assert math.isnan(boundary_aware_ece(probs, labels, boundary_source="targets"))

    pred_bm = boundary_mask(probs.argmax(dim=1), dilation=1, connectivity="full")
    expected_union = expected_calibration_error(probs, labels, mask=pred_bm)
    got_union = boundary_aware_ece(probs, labels, boundary_source="union")
    assert got_union == expected_union
    assert math.isfinite(got_union)

    # Masked border next to uniform prediction and uniform GT must still yield no union boundary.
    uniform_probs = torch.zeros((1, 2, 4, 4))
    uniform_probs[:, 0] = 0.9
    uniform_probs[:, 1] = 0.1
    uniform_probs[:, 0, :, 3] = 0.1
    uniform_probs[:, 1, :, 3] = 0.9  # different argmax, but masked out
    mask = torch.ones((1, 4, 4), dtype=torch.bool)
    mask[:, :, 3] = False
    assert math.isnan(boundary_aware_ece(uniform_probs, labels, mask=mask, boundary_source="union"))


def test_ba_ece_case_reduction_and_soft_targets():
    logits, labels = synthetic_logits((3, 3, 6, 6), seed=102)
    probs = to_probs(logits)
    # Make case 1 uniform so it has zero boundary voxels and must be skipped in case mean.
    labels = labels.clone()
    labels[1] = 0

    per_case = []
    for b in (0, 2):
        bm_b = boundary_mask(labels[b : b + 1])
        per_case.append(expected_calibration_error(probs[b : b + 1], labels[b : b + 1], mask=bm_b))
    expected_case = sum(per_case) / len(per_case)
    got_case = boundary_aware_ece(probs, labels, reduction="case")
    assert got_case == pytest.approx(expected_case, rel=1e-12)

    # All uniform -> NaN for both voxel and case reductions.
    uniform = torch.zeros_like(labels)
    assert math.isnan(boundary_aware_ece(probs, uniform, reduction="voxel"))
    assert math.isnan(boundary_aware_ece(probs, uniform, reduction="case"))

    # Soft targets.
    soft = to_probs(logits * 0.5)
    bm_soft = boundary_mask(soft)
    assert boundary_aware_ece(probs, soft) == expected_calibration_error(probs, soft, mask=bm_soft)


@pytest.mark.parametrize(
    ("shape", "kwargs", "match"),
    [
        ((8, 3), {}, "2D .* or 3D"),
        ((2, 3, 8), {}, "2D .* or 3D"),
        ((2, 3, 4, 4), {"boundary_source": "preds"}, "boundary_source"),
        ((2, 3, 4, 4), {"reduction": "image"}, "reduction"),
        ((2, 3, 4, 4), {"n_bins": 0}, "n_bins"),
        ((2, 3, 4, 4), {"class_index": 5}, "class_index"),
        ((2, 3, 4, 4), {"dilation": 0}, "dilation"),
        ((2, 3, 4, 4), {"connectivity": "8"}, "connectivity"),
    ],
)
def test_ba_ece_invalid_inputs(shape, kwargs, match):
    probs = to_probs(torch.randn(shape))
    labels = torch.zeros((shape[0], *shape[2:]), dtype=torch.long)
    with pytest.raises(ValueError, match=match):
        boundary_aware_ece(probs, labels, **kwargs)


# ---------------------------------------------------------------------------
# reduction="case" vs "voxel" on calibration metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        expected_calibration_error,
        unweighted_calibration_error,
        average_calibration_error,
        negative_log_likelihood,
        brier_score,
    ],
)
def test_calibration_metrics_case_reduction_unequal_cases_and_masking(fn):
    # Case 0 has only 1 valid voxel (high error); Case 1 has 15 valid voxels (low error).
    probs = torch.zeros((2, 2, 4, 4), dtype=torch.float64)
    labels = torch.zeros((2, 4, 4), dtype=torch.long)
    mask = torch.ones((2, 4, 4), dtype=torch.bool)

    # Case 0: only (0, 0) is valid; confident wrong prediction p=[0.05, 0.95] vs label=0.
    # Shares the same confidence bin as Case 1 so pooled voxel ACE also differs from case ACE.
    mask[0] = False
    mask[0, 0, 0] = True
    probs[0, 0] = 0.05
    probs[0, 1] = 0.95

    # Case 1: all 16 voxels valid; confident correct prediction p=[0.95, 0.05] vs label=0.
    probs[1, 0] = 0.95
    probs[1, 1] = 0.05

    v0 = fn(probs[0:1], labels[0:1], mask=mask[0:1])
    v1 = fn(probs[1:2], labels[1:2], mask=mask[1:2])
    expected_case = (v0 + v1) / 2.0

    got_case = fn(probs, labels, mask=mask, reduction="case")
    got_voxel = fn(probs, labels, mask=mask, reduction="voxel")
    got_default = fn(probs, labels, mask=mask)

    assert got_voxel == got_default
    assert got_case == pytest.approx(expected_case, rel=1e-12)
    assert not math.isclose(got_case, got_voxel, rel_tol=1e-3)

    # Adding a third all-masked case must skip it and keep the exact same case mean.
    probs3 = torch.cat([probs, probs[0:1]], dim=0)
    labels3 = torch.cat([labels, labels[0:1]], dim=0)
    mask3 = torch.cat([mask, torch.zeros((1, 4, 4), dtype=torch.bool)], dim=0)
    assert fn(probs3, labels3, mask=mask3, reduction="case") == pytest.approx(
        expected_case, rel=1e-12
    )

    # All-empty mask -> NaN.
    empty_mask = torch.zeros_like(mask)
    assert math.isnan(fn(probs, labels, mask=empty_mask, reduction="case"))

    # Empty batch (B=0) and zero-size spatial dim -> NaN.
    assert math.isnan(fn(probs[:0], labels[:0], reduction="case"))
    zero_sp_p = torch.zeros((2, 2, 0, 4))
    zero_sp_y = torch.zeros((2, 0, 4), dtype=torch.long)
    assert math.isnan(fn(zero_sp_p, zero_sp_y, reduction="case"))

    # Soft targets with case reduction.
    soft = torch.nn.functional.one_hot(labels, 2).permute(0, 3, 1, 2).double()
    assert fn(probs, soft, mask=mask, reduction="case") == pytest.approx(expected_case, rel=1e-12)
    assert math.isnan(fn(probs, soft, mask=empty_mask, reduction="case"))

    # Flat (N, C) table rejected for reduction="case".
    flat_p = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
    flat_y = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="spatial"):
        fn(flat_p, flat_y, reduction="case")

    # Unknown reduction rejected.
    with pytest.raises(ValueError, match="reduction"):
        fn(probs, labels, reduction="mean")


def test_case_reduction_with_class_index():
    logits, labels = synthetic_logits((3, 3, 5, 5), seed=103)
    probs = to_probs(logits)
    for fn in (expected_calibration_error, unweighted_calibration_error):
        expected = (
            sum(fn(probs[b : b + 1], labels[b : b + 1], n_bins=10, class_index=2) for b in range(3))
            / 3.0
        )
        assert fn(probs, labels, n_bins=10, class_index=2, reduction="case") == pytest.approx(
            expected, rel=1e-12
        )


# ---------------------------------------------------------------------------
# segmentation_audit & SegmentationAudit
# ---------------------------------------------------------------------------


def test_segmentation_audit_argmax_preserving_and_metric_agreement():
    logits, labels = synthetic_logits((3, 4, 8, 8), seed=201)
    uncal = to_probs(logits * 2.5)
    cal = to_probs(logits * 1.0)  # positive temperature scaling preserves argmax
    mask = torch.ones((3, 8, 8), dtype=torch.bool)
    mask[0, :2, :2] = False
    labels = labels.clone()
    labels[1, 0, 0] = -100

    audit = segmentation_audit(uncal, cal, labels, mask=mask, ignore_index=-100, n_bins=15)
    assert isinstance(audit, SegmentationAudit)
    assert audit.n_images == 3
    assert audit.n_classes == 4
    assert audit.n_valid == int((mask & (labels != -100)).sum().item())
    assert audit.n_boundary == int(boundary_mask(labels, mask=mask, ignore_index=-100).sum().item())
    assert audit.flip_rate == 0.0
    assert audit.dice_before == audit.dice_after
    assert audit.dice_delta == 0.0
    for name in ("0", "1", "2", "3"):
        assert audit.per_class_dice_before[name] == audit.per_class_dice_after[name]
        assert audit.per_class_dice_delta[name] == 0.0

    assert audit.ece_before == expected_calibration_error(uncal, labels, mask=mask)
    assert audit.ece_after == expected_calibration_error(cal, labels, mask=mask)
    assert audit.ba_ece_before == boundary_aware_ece(uncal, labels, mask=mask)
    assert audit.ba_ece_after == boundary_aware_ece(cal, labels, mask=mask)
    assert audit.nll_before == negative_log_likelihood(uncal, labels, mask=mask)
    assert audit.nll_after == negative_log_likelihood(cal, labels, mask=mask)
    assert audit.brier_before == brier_score(uncal, labels, mask=mask)
    assert audit.brier_after == brier_score(cal, labels, mask=mask)


def test_segmentation_audit_argmax_changing_background_class_and_names():
    # 1x2x2 image, 3 classes: class 2 is absent from both label and predictions.
    labels = torch.tensor([[[0, 0], [1, 1]]], dtype=torch.long)
    # Before: predicts [[0, 1], [1, 1]] -> class 0 TP=1, lab=2, pred=1 => Dice=2/3;
    #                                      class 1 TP=2, lab=2, pred=3 => Dice=4/5.
    uncal = torch.tensor(
        [
            [
                [[0.8, 0.3], [0.1, 0.1]],
                [[0.2, 0.7], [0.9, 0.9]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        ]
    )
    # After: predicts [[0, 0], [1, 1]] -> 1 of 4 voxels flipped -> flip_rate = 0.25;
    #                                     class 0 Dice=1.0, class 1 Dice=1.0.
    cal = torch.tensor(
        [
            [
                [[0.8, 0.7], [0.1, 0.1]],
                [[0.2, 0.3], [0.9, 0.9]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        ]
    )

    names = ["bg", "lesion", "unused"]
    audit = segmentation_audit(uncal, cal, labels, background_class=0, class_names=names)
    assert audit.flip_rate == pytest.approx(0.25)
    assert audit.per_class_dice_before["bg"] == pytest.approx(2 / 3)
    assert audit.per_class_dice_after["bg"] == pytest.approx(1.0)
    assert audit.per_class_dice_delta["bg"] == pytest.approx(1 / 3)
    assert audit.per_class_dice_before["lesion"] == pytest.approx(4 / 5)
    assert audit.per_class_dice_after["lesion"] == pytest.approx(1.0)
    assert audit.per_class_dice_delta["lesion"] == pytest.approx(1 / 5)
    assert math.isnan(audit.per_class_dice_before["unused"])
    assert math.isnan(audit.per_class_dice_after["unused"])
    assert math.isnan(audit.per_class_dice_delta["unused"])
    # background_class=0 excluded and "unused" is NaN -> macro Dice equals "lesion" Dice!
    assert audit.dice_before == pytest.approx(4 / 5)
    assert audit.dice_after == pytest.approx(1.0)
    assert audit.dice_delta == pytest.approx(1 / 5)

    # Without background_class, averages both present classes ("bg" and "lesion").
    audit_all = segmentation_audit(uncal, cal, labels, class_names=tuple(names))
    assert audit_all.dice_before == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert audit_all.dice_after == pytest.approx(1.0)

    # Summary & JSON serialization.
    text = audit.summary()
    assert str(audit) == text
    assert "bg" in text and "lesion" in text and "unused" in text
    assert "25.00%" in text
    assert "n/a" in text
    data = json.loads(json.dumps(audit.to_dict(), allow_nan=False))
    assert data["per_class_dice_before"]["unused"] is None
    assert data["flip_rate"] == pytest.approx(0.25)


def test_segmentation_audit_union_boundary_and_3d():
    logits, labels = synthetic_logits((2, 3, 4, 4, 4), seed=202)
    uncal = to_probs(logits)
    cal = to_probs(logits + torch.tensor([0.5, -0.5, 0.0]).view(1, 3, 1, 1, 1))

    audit = segmentation_audit(uncal, cal, labels, boundary_source="union", dilation=2)
    assert audit.ba_ece_before == boundary_aware_ece(
        uncal, labels, boundary_source="union", dilation=2
    )
    assert audit.ba_ece_after == boundary_aware_ece(
        cal, labels, boundary_source="union", dilation=2
    )
    bm_gt = boundary_mask(labels, dilation=2)
    bm_b = boundary_mask(uncal.argmax(dim=1), dilation=2)
    bm_a = boundary_mask(cal.argmax(dim=1), dilation=2)
    assert audit.n_boundary == int((bm_gt | bm_b | bm_a).sum().item())


def test_segmentation_audit_soft_targets_and_empty_mask():
    logits, labels = synthetic_logits((2, 3, 6, 6), seed=203)
    uncal = to_probs(logits * 2.0)
    cal = to_probs(logits + torch.tensor([0.4, -0.2, -0.2]).view(1, 3, 1, 1))
    soft = to_probs(logits * 0.7)

    audit_soft = segmentation_audit(uncal, cal, soft)
    assert math.isnan(audit_soft.dice_before)
    assert math.isnan(audit_soft.dice_after)
    assert math.isnan(audit_soft.dice_delta)
    assert all(math.isnan(v) for v in audit_soft.per_class_dice_before.values())
    assert all(math.isnan(v) for v in audit_soft.per_class_dice_after.values())
    assert all(math.isnan(v) for v in audit_soft.per_class_dice_delta.values())
    assert math.isfinite(audit_soft.flip_rate) and audit_soft.flip_rate > 0.0
    assert audit_soft.ece_before == expected_calibration_error(uncal, soft)
    assert audit_soft.ba_ece_after == boundary_aware_ece(cal, soft)
    assert audit_soft.nll_before == negative_log_likelihood(uncal, soft)
    assert audit_soft.brier_after == brier_score(cal, soft)
    json.loads(json.dumps(audit_soft.to_dict(), allow_nan=False))

    # Empty mask -> valid SegmentationAudit with all NaN metrics and strict JSON.
    empty_mask = torch.zeros((2, 6, 6), dtype=torch.bool)
    audit_empty = segmentation_audit(uncal, cal, labels, mask=empty_mask)
    assert audit_empty.n_images == 2
    assert audit_empty.n_valid == 0
    assert audit_empty.n_boundary == 0
    assert math.isnan(audit_empty.flip_rate)
    assert math.isnan(audit_empty.dice_before)
    assert math.isnan(audit_empty.ece_before)
    assert math.isnan(audit_empty.ba_ece_before)
    assert math.isnan(audit_empty.nll_before)
    assert math.isnan(audit_empty.brier_before)
    assert "n/a" in audit_empty.summary()
    parsed = json.loads(json.dumps(audit_empty.to_dict(), allow_nan=False))
    assert parsed["flip_rate"] is None
    assert parsed["ece_before"] is None

    # Only background class present -> macro Dice is NaN while per-class bg Dice is 1.0.
    bg_only_labels = torch.zeros((1, 4, 4), dtype=torch.long)
    bg_probs = torch.zeros((1, 2, 4, 4))
    bg_probs[:, 0] = 0.9
    bg_probs[:, 1] = 0.1
    audit_bg = segmentation_audit(bg_probs, bg_probs, bg_only_labels, background_class=0)
    assert audit_bg.per_class_dice_before["0"] == 1.0
    assert math.isnan(audit_bg.dice_before)
    assert math.isnan(audit_bg.dice_after)
    assert math.isnan(audit_bg.dice_delta)


@pytest.mark.parametrize(
    ("uncal_shape", "cal_shape", "kwargs", "exc", "match"),
    [
        ((2, 3, 4, 4), (2, 3, 5, 5), {}, ValueError, "identical shape"),
        ((8, 3), (8, 3), {}, ValueError, "2D .* or 3D"),
        ((2, 3, 8), (2, 3, 8), {}, ValueError, "2D .* or 3D"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"background_class": True}, ValueError, "background_class"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"background_class": 3}, ValueError, "background_class"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"background_class": -1}, ValueError, "background_class"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"class_names": "abc"}, ValueError, "class_names"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"class_names": 123}, ValueError, "class_names"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"class_names": ["a", 1, "c"]}, ValueError, "only strings"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"class_names": ["a", "b"]}, ValueError, "one name per class"),
        ((2, 3, 4, 4), (2, 3, 4, 4), {"class_names": ["a", "a", "b"]}, ValueError, "unique"),
    ],
)
def test_segmentation_audit_validation_errors(uncal_shape, cal_shape, kwargs, exc, match):
    uncal = to_probs(torch.randn(uncal_shape))
    cal = to_probs(torch.randn(cal_shape))
    labels = torch.zeros((uncal_shape[0], *uncal_shape[2:]), dtype=torch.long)
    with pytest.raises(exc, match=match):
        segmentation_audit(uncal, cal, labels, **kwargs)


def test_default_dtype_float64_invariance():
    logits, labels = synthetic_logits((2, 3, 6, 6), seed=301)
    uncal = to_probs(logits * 2.0)
    cal = to_probs(logits)

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        bm_f32 = boundary_mask(labels, dilation=2)
        ba_f32 = boundary_aware_ece(uncal, labels, dilation=2, reduction="case")
        ece_f32 = expected_calibration_error(uncal, labels, reduction="case")
        audit_f32 = segmentation_audit(uncal, cal, labels)

        torch.set_default_dtype(torch.float64)
        bm_f64 = boundary_mask(labels, dilation=2)
        ba_f64 = boundary_aware_ece(uncal, labels, dilation=2, reduction="case")
        ece_f64 = expected_calibration_error(uncal, labels, reduction="case")
        audit_f64 = segmentation_audit(uncal, cal, labels)
    finally:
        torch.set_default_dtype(previous)

    assert torch.equal(bm_f32, bm_f64)
    assert ba_f32 == ba_f64
    assert ece_f32 == ece_f64
    assert audit_f32.to_dict() == audit_f64.to_dict()


def test_no_scipy_imported_by_segmentation_metrics():
    assert "scipy" not in sys.modules
