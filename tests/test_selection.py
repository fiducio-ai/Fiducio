"""Tests for turnkey calibrator selection (fiducio.selection)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest
import torch

from conftest import synthetic_logits, to_probs
from fiducio.calibrators import (
    ArgmaxPreservingMatrixScaling,
    BinaryIsotonicCalibration,
    EnsembleTemperatureScaling,
    MatrixScaling,
    OrderPreservingMatrixScaling,
    TemperatureScaling,
    VectorScaling,
)
from fiducio.metrics import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    unweighted_calibration_error,
)
from fiducio.selection import ComparisonResult, ComparisonRow, compare_calibrators
from fiducio.utils import mean_human_response


def _fast_custom_suite(*, input_type: str = "logits", ignore_index: int = -100):
    """Small, fast custom suite covering preserving and non-preserving calibrators."""
    return {
        "TS": TemperatureScaling(input_type=input_type, ignore_index=ignore_index, device="cpu"),
        "VS": VectorScaling(
            max_iter=40, input_type=input_type, ignore_index=ignore_index, device="cpu"
        ),
        "MS": MatrixScaling(
            max_iter=40,
            lambda_reg=1e-2,
            input_type=input_type,
            ignore_index=ignore_index,
            device="cpu",
        ),
        "CMSap": ArgmaxPreservingMatrixScaling(
            max_iter=30,
            patience=5,
            lr_patience=3,
            input_type=input_type,
            ignore_index=ignore_index,
            device="cpu",
        ),
        "CMSop": OrderPreservingMatrixScaling(
            max_iter=30,
            patience=5,
            lr_patience=3,
            input_type=input_type,
            ignore_index=ignore_index,
            device="cpu",
        ),
    }


def test_import_selection_does_not_load_matplotlib():
    code = (
        "import sys, fiducio.selection; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib loaded eagerly'; "
        "print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_multiclass_2d_default_suite():
    cal_logits, cal_labels = synthetic_logits((3, 3, 8, 8), seed=10, scale=3.5)
    val_logits, val_labels = synthetic_logits((3, 3, 8, 8), seed=11, scale=3.5)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        n_bins=10,
    )

    assert isinstance(res, ComparisonResult)
    names = {row.name for row in res.rows}
    assert names == {"TS", "VS", "MS", "MSc", "CMSap", "CMSop"}
    assert "Isotonic" not in names
    assert res.rank_by == "nll"
    assert res.best_name == res.rows[0].name
    assert res.best is res.fitted[res.best_name]
    assert res.best.is_fitted
    assert res.uncalibrated.name == "uncalibrated"
    assert res.uncalibrated.calibrator_id == "uncalibrated"
    assert res.uncalibrated.flip_rate == 0.0
    assert res.uncalibrated.dice_delta == 0.0
    assert res.uncalibrated.fit_seconds == 0.0
    assert res.uncalibrated.preserves_argmax is True
    assert res.uncalibrated.preserves_order is True

    # Rows sorted ascending by NLL.
    nlls = [r.nll for r in res.rows]
    assert nlls == sorted(nlls)

    # Verify metrics against direct metric calls for uncalibrated and best.
    uncal_probs = to_probs(val_logits)
    assert math.isclose(
        res.uncalibrated.nll, negative_log_likelihood(uncal_probs, val_labels), rel_tol=1e-6
    )
    assert math.isclose(
        res.uncalibrated.ece,
        expected_calibration_error(uncal_probs, val_labels, n_bins=10),
        rel_tol=1e-6,
    )
    assert math.isclose(
        res.uncalibrated.ace,
        unweighted_calibration_error(uncal_probs, val_labels, n_bins=10),
        rel_tol=1e-6,
    )
    assert math.isclose(res.uncalibrated.brier, brier_score(uncal_probs, val_labels), rel_tol=1e-6)

    best_probs = res.best.transform(val_logits)
    assert math.isclose(
        res.rows[0].nll, negative_log_likelihood(best_probs, val_labels), rel_tol=1e-6
    )
    assert res.rows[0].nll < res.uncalibrated.nll
    for row in res.rows:
        assert row.fit_seconds >= 0.0
        assert 0.0 <= row.flip_rate <= 1.0
        assert math.isclose(row.dice_delta, row.dice - res.uncalibrated.dice, abs_tol=1e-12)


def test_multiclass_3d_segmentation():
    cal_logits, cal_labels = synthetic_logits((2, 4, 4, 4, 4), seed=20, scale=3.0)
    val_logits, val_labels = synthetic_logits((2, 4, 4, 4, 4), seed=21, scale=3.0)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=_fast_custom_suite(),
        n_bins=10,
    )
    assert len(res.rows) == 5
    assert res.best.transform(val_logits).shape == val_logits.shape
    assert math.isfinite(res.uncalibrated.dice)
    assert all(math.isfinite(r.nll) and math.isfinite(r.ece) for r in res.rows)


def test_binary_default_suite_includes_isotonic_and_excludes_msc():
    cal_logits, cal_labels = synthetic_logits((4, 2, 8, 8), seed=30, scale=3.5)
    val_logits, val_labels = synthetic_logits((4, 2, 8, 8), seed=31, scale=3.5)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        n_bins=10,
    )

    names = {row.name for row in res.rows}
    assert "Isotonic" in names
    assert "MSc" not in names
    assert names == {"TS", "VS", "MS", "CMSap", "CMSop", "Isotonic"}
    assert isinstance(res.fitted["Isotonic"], BinaryIsotonicCalibration)
    iso_row = next(r for r in res.rows if r.name == "Isotonic")
    assert iso_row.calibrator_id == "binary_isotonic_calibration"
    assert iso_row.preserves_argmax is False
    assert iso_row.preserves_order is False


def test_flat_nc_inputs_and_numpy_arrays():
    cal_logits, cal_labels = synthetic_logits((128, 3), seed=40, scale=3.0)
    val_logits, val_labels = synthetic_logits((128, 3), seed=41, scale=3.0)

    res = compare_calibrators(
        cal_logits.numpy(),
        cal_labels.numpy(),
        val_predictions=val_logits.numpy(),
        val_targets=val_labels.numpy(),
        calibrators=_fast_custom_suite(),
    )
    assert math.isnan(res.uncalibrated.ba_ece)
    assert all(math.isnan(r.ba_ece) for r in res.rows)
    assert math.isfinite(res.uncalibrated.dice)
    assert res.best.transform(val_logits).shape == (128, 3)


def test_soft_mhr_targets():
    g = torch.Generator().manual_seed(50)
    cal_logits = torch.randn(3, 3, 6, 6, generator=g) * 2.5
    val_logits = torch.randn(3, 3, 6, 6, generator=g) * 2.5
    # Construct synthetic multi-rater annotations with 4 raters and compute MHR.
    cal_votes = torch.randint(0, 3, (3, 4, 6, 6), generator=g)
    val_votes = torch.randint(0, 3, (3, 4, 6, 6), generator=g)
    cal_mhr, cal_mask = mean_human_response(cal_votes, num_classes=3)
    val_mhr, val_mask = mean_human_response(val_votes, num_classes=3)

    res = compare_calibrators(
        cal_logits,
        cal_mhr,
        cal_mask=cal_mask,
        val_predictions=val_logits,
        val_targets=val_mhr,
        val_mask=val_mask,
        calibrators=_fast_custom_suite(),
    )

    assert math.isnan(res.uncalibrated.dice)
    assert math.isnan(res.uncalibrated.dice_delta)
    assert res.uncalibrated.flip_rate == 0.0
    for row in res.rows:
        assert math.isnan(row.dice)
        assert math.isnan(row.dice_delta)
        assert math.isfinite(row.nll)
        assert math.isfinite(row.ece)
        assert math.isfinite(row.ace)
        assert math.isfinite(row.brier)
        assert 0.0 <= row.flip_rate <= 1.0


def test_masks_and_ignore_index_with_nonfinite_padding():
    cal_logits, cal_labels = synthetic_logits((3, 3, 8, 8), seed=60, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 8, 8), seed=61, scale=3.0)

    cal_mask = torch.ones_like(cal_labels, dtype=torch.bool)
    cal_mask[:, 0, :] = False
    val_mask = torch.ones_like(val_labels, dtype=torch.bool)
    val_mask[:, 0, :] = False

    # Also mark some positions with custom ignore_index and inject NaN padding there.
    ignore_index = 255
    cal_labels = cal_labels.clone()
    val_labels = val_labels.clone()
    cal_labels[:, -1, :] = ignore_index
    val_labels[:, -1, :] = ignore_index
    cal_logits = cal_logits.clone()
    val_logits = val_logits.clone()
    cal_logits[:, :, 0, :] = float("nan")
    val_logits[:, :, 0, :] = float("nan")
    cal_logits[:, :, -1, :] = float("inf")
    val_logits[:, :, -1, :] = float("inf")

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        cal_mask=cal_mask,
        val_predictions=val_logits,
        val_targets=val_labels,
        val_mask=val_mask,
        calibrators=_fast_custom_suite(ignore_index=ignore_index),
        ignore_index=ignore_index,
    )
    assert math.isfinite(res.uncalibrated.nll)
    assert all(math.isfinite(r.nll) and math.isfinite(r.dice) for r in res.rows)


def test_input_type_probs():
    cal_logits, cal_labels = synthetic_logits((3, 3, 8, 8), seed=70, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 8, 8), seed=71, scale=3.0)
    cal_probs = to_probs(cal_logits)
    val_probs = to_probs(val_logits)

    # Unmasked probs path.
    res_unmasked = compare_calibrators(
        cal_probs,
        cal_labels,
        val_predictions=val_probs,
        val_targets=val_labels,
        calibrators={"TS": TemperatureScaling(input_type="probs", device="cpu")},
        input_type="probs",
    )
    assert res_unmasked.best.input_type == "probs"
    assert math.isfinite(res_unmasked.uncalibrated.nll)

    # Also test masked probs with NaN at masked position.
    val_mask = torch.ones_like(val_labels, dtype=torch.bool)
    val_mask[:, 0, 0] = False
    val_probs_masked = val_probs.clone()
    val_probs_masked[:, :, 0, 0] = float("nan")

    res = compare_calibrators(
        cal_probs,
        cal_labels,
        val_predictions=val_probs_masked,
        val_targets=val_labels,
        val_mask=val_mask,
        calibrators=_fast_custom_suite(input_type="probs"),
        input_type="probs",
    )
    assert res.best.input_type == "probs"
    assert math.isfinite(res.uncalibrated.nll)
    assert all(math.isfinite(r.nll) for r in res.rows)


def test_require_argmax_and_order_preserving_filters():
    # Well-separated logits ensure exact argmax preservation has zero flips in float32.
    g = torch.Generator().manual_seed(80)
    cal_base = torch.randn(3, 3, 8, 8, generator=g)
    val_base = torch.randn(3, 3, 8, 8, generator=g)
    cal_labels = cal_base.argmax(dim=1)
    val_labels = val_base.argmax(dim=1)
    # Construct logits with wide margin around the winning class.
    cal_logits = cal_base * 3.0 + torch.nn.functional.one_hot(cal_labels, 3).movedim(-1, 1) * 2.0
    val_logits = val_base * 3.0 + torch.nn.functional.one_hot(val_labels, 3).movedim(-1, 1) * 2.0
    # Add some label noise so temperature scaling changes T != 1.
    noise_mask = torch.rand(cal_labels.shape, generator=g) < 0.15
    cal_labels = torch.where(noise_mask, (cal_labels + 1) % 3, cal_labels)
    val_noise = torch.rand(val_labels.shape, generator=g) < 0.15
    val_labels = torch.where(val_noise, (val_labels + 1) % 3, val_labels)

    suite = {
        **_fast_custom_suite(),
        "ETS": EnsembleTemperatureScaling(max_iter=40, device="cpu"),
    }

    res_ap = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        require_argmax_preserving=True,
    )
    assert {r.name for r in res_ap.rows} == {"TS", "ETS", "CMSap", "CMSop"}
    assert all(r.preserves_argmax for r in res_ap.rows)
    for r in res_ap.rows:
        assert r.flip_rate == 0.0
        assert r.dice_delta == 0.0

    res_op = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        require_order_preserving=True,
    )
    assert {r.name for r in res_op.rows} == {"TS", "ETS", "CMSop"}
    assert all(r.preserves_argmax and r.preserves_order for r in res_op.rows)
    for r in res_op.rows:
        assert r.flip_rate == 0.0

    # Filtering removes all custom candidates -> clear ValueError.
    with pytest.raises(ValueError, match="no candidate calibrators remain"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={"VS": VectorScaling(device="cpu"), "MS": MatrixScaling(device="cpu")},
            require_argmax_preserving=True,
        )

    with pytest.raises(ValueError, match="no candidate calibrators remain"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={"CMSap": ArgmaxPreservingMatrixScaling(device="cpu")},
            require_order_preserving=True,
        )


def test_custom_calibrators_deepcopy_and_validation():
    cal_logits, cal_labels = synthetic_logits((3, 3, 6, 6), seed=90)
    val_logits, val_labels = synthetic_logits((3, 3, 6, 6), seed=91)

    ts = TemperatureScaling(device="cpu")
    vs = VectorScaling(max_iter=30, lr_patience=5, device="cpu")
    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators={"my_ts": ts, "my_vs": vs},
    )
    # Originals must NOT be mutated.
    assert not ts.is_fitted
    assert not vs.is_fitted
    assert res.fitted["my_ts"].is_fitted
    assert res.fitted["my_vs"].is_fitted
    assert res.fitted["my_ts"] is not ts
    assert res.fitted["my_vs"] is not vs

    # Mismatched input_type rejected.
    with pytest.raises(ValueError, match="does not match"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={"bad": TemperatureScaling(input_type="probs", device="cpu")},
            input_type="logits",
        )

    # Empty dict rejected.
    with pytest.raises(ValueError, match="must not be empty"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={},
        )

    # Non-mapping rejected.
    with pytest.raises(TypeError, match="must be a mapping"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators=[ts],  # type: ignore[arg-type]
        )

    # Non-Calibrator value rejected.
    with pytest.raises(TypeError, match="must be a Calibrator"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={"bad": object()},  # type: ignore[dict-item]
        )

    # Blank calibrator name rejected.
    with pytest.raises(ValueError, match="non-empty strings"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators={"  ": ts},
        )


@pytest.mark.parametrize("rank_by", ["nll", "ece", "ace", "brier"])
def test_rank_by_metrics(rank_by):
    cal_logits, cal_labels = synthetic_logits((3, 3, 8, 8), seed=100, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 8, 8), seed=101, scale=3.0)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=_fast_custom_suite(),
        rank_by=rank_by,
    )
    assert res.rank_by == rank_by
    values = [getattr(r, rank_by) for r in res.rows]
    assert values == sorted(values)
    assert res.best_name == res.rows[0].name


def test_rank_by_ba_ece_all_nan_raises_and_when_available_ranks(monkeypatch):
    import fiducio.selection as selection_mod
    from fiducio.metrics import boundary_aware_ece

    cal_logits, cal_labels = synthetic_logits((2, 3, 6, 6), seed=110)
    val_logits, val_labels = synthetic_logits((2, 3, 6, 6), seed=111)
    suite = {"TS": TemperatureScaling(device="cpu"), "VS": VectorScaling(max_iter=20, device="cpu")}

    # On 2D spatial inputs, real boundary_aware_ece is computed and used for ranking.
    res_real = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        rank_by="ba_ece",
    )
    assert math.isfinite(res_real.uncalibrated.ba_ece)
    expected_uncal = boundary_aware_ece(torch.softmax(val_logits, dim=1), val_labels)
    assert math.isclose(res_real.uncalibrated.ba_ece, expected_uncal, rel_tol=1e-6, abs_tol=1e-6)
    assert all(math.isfinite(r.ba_ece) for r in res_real.rows)
    assert [r.ba_ece for r in res_real.rows] == sorted(r.ba_ece for r in res_real.rows)

    # Also verify NaN sorts after finite values when one candidate returns NaN.
    calls = {"n": 0}

    def fake_ba_ece(probs, targets, *, mask=None, ignore_index=-100, n_bins=15):
        calls["n"] += 1
        if calls["n"] == 2:
            return float("nan")
        return expected_calibration_error(
            probs, targets, mask=mask, ignore_index=ignore_index, n_bins=n_bins
        )

    monkeypatch.setattr(selection_mod, "boundary_aware_ece", fake_ba_ece)
    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        rank_by="ba_ece",
    )
    assert res.best_name == "VS"
    assert math.isfinite(res.rows[0].ba_ece)
    assert math.isnan(res.rows[1].ba_ece)

    # Flat (N, C) inputs have no spatial boundary -> NaN -> ValueError.
    flat_cal, flat_cal_y = synthetic_logits((64, 3), seed=112)
    flat_val, flat_val_y = synthetic_logits((64, 3), seed=113)
    with pytest.raises(ValueError, match="all candidate values are NaN"):
        compare_calibrators(
            flat_cal,
            flat_cal_y,
            val_predictions=flat_val,
            val_targets=flat_val_y,
            calibrators=suite,
            rank_by="ba_ece",
        )


def test_background_class_effect_and_validation():
    cal_logits, cal_labels = synthetic_logits((3, 3, 8, 8), seed=120, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 8, 8), seed=121, scale=3.0)
    suite = {"TS": TemperatureScaling(device="cpu")}

    res_all = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        background_class=None,
    )
    res_bg0 = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=suite,
        background_class=0,
    )
    # Manually compute per-class Dice for classes 1 and 2 on uncalibrated predictions.
    pred = val_logits.argmax(dim=1)
    dices = []
    for c in (1, 2):
        tp = ((val_labels == c) & (pred == c)).sum().item()
        denom = (val_labels == c).sum().item() + (pred == c).sum().item()
        dices.append(2.0 * tp / denom)
    assert math.isclose(res_bg0.uncalibrated.dice, sum(dices) / 2.0, rel_tol=1e-6)
    assert res_all.uncalibrated.dice != res_bg0.uncalibrated.dice

    # When only background_class is present in labels and predictions, Dice is NaN.
    only_bg_logits = torch.zeros(2, 2, 4, 4)
    only_bg_logits[:, 0] = 4.0
    only_bg_labels = torch.zeros(2, 4, 4, dtype=torch.long)
    res_only_bg = compare_calibrators(
        only_bg_logits,
        only_bg_labels,
        val_predictions=only_bg_logits,
        val_targets=only_bg_labels,
        calibrators=suite,
        background_class=0,
    )
    assert math.isnan(res_only_bg.uncalibrated.dice)
    assert math.isnan(res_only_bg.uncalibrated.dice_delta)
    assert math.isnan(res_only_bg.rows[0].dice)
    assert math.isnan(res_only_bg.rows[0].dice_delta)

    # Invalid background_class values rejected.
    for bad_bg in (-1, 3, True, "0", 1.5):
        with pytest.raises(ValueError, match="background_class"):
            compare_calibrators(
                cal_logits,
                cal_labels,
                val_predictions=val_logits,
                val_targets=val_labels,
                calibrators=suite,
                background_class=bad_bg,  # type: ignore[arg-type]
            )


def test_summary_str_and_to_dict_json_roundtrip():
    cal_logits, cal_labels = synthetic_logits((3, 3, 6, 6), seed=130, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 6, 6), seed=131, scale=3.0)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators={"TS": TemperatureScaling(device="cpu"), "VS": VectorScaling(max_iter=20)},
    )

    text = res.summary()
    assert str(res) == text
    assert "uncalibrated" in text
    assert f"* {res.best_name}" in text
    for col in ("NLL", "ECE", "BA-ECE", "Brier", "Dice", "Delta Dice", "Flip %", "Fit (s)"):
        assert col in text
    assert text.encode("ascii")
    assert text.encode("cp1252")

    payload = res.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["best_name"] == res.best_name
    assert decoded["rank_by"] == "nll"
    assert decoded["uncalibrated"]["name"] == "uncalibrated"
    assert isinstance(decoded["uncalibrated"]["ba_ece"], float)
    assert len(decoded["rows"]) == 2
    assert all(isinstance(r["ba_ece"], float) for r in decoded["rows"])
    assert isinstance(decoded["rows"][0]["preserves_argmax"], bool)

    # Flat (N, C) inputs render NaN ba_ece as "n/a" in summary and None in to_dict().
    flat_cal, flat_cal_y = synthetic_logits((64, 3), seed=132, scale=3.0)
    flat_val, flat_val_y = synthetic_logits((64, 3), seed=133, scale=3.0)
    flat_res = compare_calibrators(
        flat_cal,
        flat_cal_y,
        val_predictions=flat_val,
        val_targets=flat_val_y,
        calibrators={"TS": TemperatureScaling(device="cpu")},
    )
    assert "n/a" in flat_res.summary()
    flat_payload = json.loads(json.dumps(flat_res.to_dict(), allow_nan=False))
    assert flat_payload["uncalibrated"]["ba_ece"] is None
    assert flat_payload["rows"][0]["ba_ece"] is None


def test_plot_variants_and_errors():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal_logits, cal_labels = synthetic_logits((3, 3, 6, 6), seed=140, scale=3.0)
    val_logits, val_labels = synthetic_logits((3, 3, 6, 6), seed=141, scale=3.0)
    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators={"TS": TemperatureScaling(device="cpu"), "VS": VectorScaling(max_iter=20)},
    )

    # Default ax=None, default metrics=("nll", "ece").
    fig = res.plot()
    assert fig.__class__.__name__ == "Figure"
    assert len(fig.axes) == 2
    plt.close(fig)

    # Plot including ba_ece on spatial inputs, and NaN ba_ece on flat inputs.
    fig_ba = res.plot(metrics=("nll", "ba_ece"))
    assert len(fig_ba.axes) == 2
    plt.close(fig_ba)

    flat_cal, flat_cal_y = synthetic_logits((64, 3), seed=142, scale=3.0)
    flat_val, flat_val_y = synthetic_logits((64, 3), seed=143, scale=3.0)
    flat_res = compare_calibrators(
        flat_cal,
        flat_cal_y,
        val_predictions=flat_val,
        val_targets=flat_val_y,
        calibrators={"TS": TemperatureScaling(device="cpu")},
    )
    fig_nan = flat_res.plot(metrics=("nll", "ba_ece"))
    assert len(fig_nan.axes) == 2
    plt.close(fig_nan)

    # Single provided Axes with 1 metric.
    fig1, ax1 = plt.subplots()
    out1 = res.plot(ax=ax1, metrics=("ece",))
    assert out1 is fig1
    plt.close(fig1)

    # Single provided Axes with multiple metrics -> grouped bars.
    fig2, ax2 = plt.subplots()
    out2 = res.plot(ax=ax2, metrics=("nll", "ece", "brier"))
    assert out2 is fig2
    plt.close(fig2)

    # Sequence of Axes matching metrics length.
    fig3, axes3 = plt.subplots(1, 2, sharey=True)
    out3 = res.plot(ax=axes3, metrics=("nll", "ace"))
    assert out3 is fig3
    plt.close(fig3)

    # Invalid metrics should fail before opening any figure.
    assert plt.get_fignums() == []
    for bad_metrics in ("nll", (), ("mce",), (123,), 42):
        with pytest.raises(ValueError):
            res.plot(metrics=bad_metrics)  # type: ignore[arg-type]
    assert plt.get_fignums() == []

    # Mismatched number of axes or non-axes sequence raises ValueError.
    fig4, axes4 = plt.subplots(1, 3)
    with pytest.raises(ValueError, match="expected 2 matplotlib Axes"):
        res.plot(ax=axes4, metrics=("nll", "ece"))
    plt.close(fig4)

    with pytest.raises(ValueError, match="expected 2 matplotlib Axes"):
        res.plot(ax=[object(), object()], metrics=("nll", "ece"))


def test_split_and_parameter_error_validation():
    cal_logits, cal_labels = synthetic_logits((2, 3, 6, 6), seed=150)
    val_logits, val_labels = synthetic_logits((2, 3, 6, 6), seed=151)
    suite = {"TS": TemperatureScaling(device="cpu")}

    # Class count mismatch between cal and val.
    val_4c, val_4c_y = synthetic_logits((2, 4, 6, 6), seed=152)
    with pytest.raises(ValueError, match="classes"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_4c,
            val_targets=val_4c_y,
            calibrators=suite,
        )

    # Target kind mismatch (hard cal vs soft val).
    val_soft = to_probs(val_logits)
    with pytest.raises(ValueError, match="both be hard labels or both be soft"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_soft,
            calibrators=suite,
        )

    # Empty mask in calibration or validation split.
    empty_mask = torch.zeros_like(cal_labels, dtype=torch.bool)
    with pytest.raises(ValueError, match="no valid voxels in calibration split"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            cal_mask=empty_mask,
            val_predictions=val_logits,
            val_targets=val_labels,
            calibrators=suite,
        )
    with pytest.raises(ValueError, match="no valid voxels in validation split"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            val_mask=empty_mask,
            calibrators=suite,
        )

    # Invalid input_type, ignore_index, n_bins, rank_by.
    with pytest.raises(ValueError, match="input_type"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            input_type="scores",
        )
    with pytest.raises(TypeError, match="ignore_index"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            ignore_index=True,  # type: ignore[arg-type]
        )
    for bad_bins in (0, -5, True, 1.5, "15"):
        with pytest.raises(ValueError, match="n_bins"):
            compare_calibrators(
                cal_logits,
                cal_labels,
                val_predictions=val_logits,
                val_targets=val_labels,
                n_bins=bad_bins,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="rank_by"):
        compare_calibrators(
            cal_logits,
            cal_labels,
            val_predictions=val_logits,
            val_targets=val_labels,
            rank_by="dice",
        )


def test_integer_predictions_cast_to_float_and_comparison_row_fields():
    cal_logits = torch.randint(-3, 4, (2, 3, 4, 4), dtype=torch.int64)
    cal_labels = cal_logits.argmax(dim=1)
    val_logits = torch.randint(-3, 4, (2, 3, 4, 4), dtype=torch.int64)
    val_labels = val_logits.argmax(dim=1)

    res = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators={"TS": TemperatureScaling(device="cpu")},
    )
    row = res.rows[0]
    assert isinstance(row, ComparisonRow)
    assert row.calibrator_id == "temperature_scaling"
    assert row.preserves_argmax is True
    assert row.preserves_order is True
    assert math.isfinite(row.nll)


def test_half_precision_probs_and_ignore_index_validation():
    g = torch.Generator().manual_seed(150)
    for dtype in (torch.bfloat16, torch.float16):
        probs = torch.softmax(torch.randn(3, 5, 8, 8, generator=g), dim=1).to(dtype)
        labels = torch.randint(0, 5, (3, 8, 8), generator=g)
        mask = torch.ones((3, 8, 8), dtype=torch.bool)
        mask[:, 0, 0] = False
        probs[:, :, 0, 0] = float("nan")
        res = compare_calibrators(
            probs,
            labels,
            val_predictions=probs,
            val_targets=labels,
            cal_mask=mask,
            val_mask=mask,
            calibrators={"TS": TemperatureScaling(input_type="probs", device="cpu")},
            input_type="probs",
        )
        assert math.isfinite(res.uncalibrated.nll)
        assert math.isfinite(res.rows[0].nll)

    cal_z, cal_y = synthetic_logits((2, 3, 6, 6), seed=151)
    val_z, val_y = synthetic_logits((2, 3, 6, 6), seed=152)
    cal_y[:, 0, 0] = 255
    val_y[:, 0, 0] = 255
    with pytest.raises(ValueError, match="ignore_index"):
        compare_calibrators(
            cal_z,
            cal_y,
            val_predictions=val_z,
            val_targets=val_y,
            calibrators={"TS": TemperatureScaling(device="cpu")},
            ignore_index=255,
        )
    # Matching ignore_index=255 works cleanly.
    res_255 = compare_calibrators(
        cal_z,
        cal_y,
        val_predictions=val_z,
        val_targets=val_y,
        calibrators={"TS": TemperatureScaling(ignore_index=255, device="cpu")},
        ignore_index=255,
    )
    assert math.isfinite(res_255.rows[0].nll)

    # Boolean ignore_index=True must not match integer ignore_index=1.
    bool_cal = TemperatureScaling(device="cpu")
    bool_cal.ignore_index = True
    with pytest.raises(ValueError, match="ignore_index"):
        compare_calibrators(
            cal_z,
            cal_y.clamp_max(2),
            val_predictions=val_z,
            val_targets=val_y.clamp_max(2),
            calibrators={"TS": bool_cal},
            ignore_index=1,
        )

    # compare_calibrators works under torch.inference_mode() on 2D soft targets.
    with torch.inference_mode():
        z_2d = torch.randn(32, 3)
        y_2d = torch.softmax(torch.randn_like(z_2d), dim=1)
        res_inf = compare_calibrators(
            z_2d,
            y_2d,
            val_predictions=z_2d,
            val_targets=y_2d,
            calibrators={"VS": VectorScaling(max_iter=5, device="cpu")},
        )
    assert math.isfinite(res_inf.rows[0].nll)


def test_rank_by_ba_ece_fails_fast_before_fitting():
    cal_z, cal_y = synthetic_logits((32, 3), seed=160)
    val_z, val_y = synthetic_logits((32, 3), seed=161)

    class ExplodingCalibrator(TemperatureScaling):
        def fit(self, *args, **kwargs):
            raise AssertionError("fit should not be called when uncalibrated ba_ece is NaN")

    with pytest.raises(ValueError, match="all candidate values are NaN"):
        compare_calibrators(
            cal_z,
            cal_y,
            val_predictions=val_z,
            val_targets=val_y,
            calibrators={"TS": ExplodingCalibrator(device="cpu")},
            rank_by="ba_ece",
        )


def test_grouped_plot_annotates_nan_bars():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    flat_cal, flat_cal_y = synthetic_logits((64, 3), seed=170, scale=3.0)
    flat_val, flat_val_y = synthetic_logits((64, 3), seed=171, scale=3.0)
    flat_res = compare_calibrators(
        flat_cal,
        flat_cal_y,
        val_predictions=flat_val,
        val_targets=flat_val_y,
        calibrators={"TS": TemperatureScaling(device="cpu")},
    )
    fig, ax = plt.subplots()
    flat_res.plot(ax=ax, metrics=("nll", "ba_ece"))
    texts = [t.get_text().strip() for t in ax.texts]
    assert "n/a" in texts
    plt.close(fig)
