import pytest
import torch

from fiducio import (
    BinaryIsotonicCalibration,
    TemperatureScaling,
    load_calibrator,
    save_calibrator,
    two_channel_from_binary,
)


def test_binary_single_channel_input():
    """Verify that passing a single-channel input to a calibrator (expecting C=2) fails properly."""
    # The docs say: "Binary segmentation is two channels (C = 2)"
    # and "Symmetry binary segmentation should be expressed as two channels".
    # If a user passes (B, 1, H, W), it should likely raise ValueError during fit or transform.
    cal = TemperatureScaling(input_type="logits")
    logits = torch.randn(2, 1, 8, 8)
    labels = torch.randint(0, 1, (2, 8, 8))
    with pytest.raises(ValueError):
        cal.fit(logits, labels)


def test_zero_size_spatial_batch():
    """Test behavior with zero-size spatial dimensions."""
    cal = TemperatureScaling()
    logits = torch.randn(2, 3, 0, 0)
    labels = torch.randint(0, 3, (2, 0, 0))
    # This might crash or return empty. The contract doesn't specify.
    # But it should not segfault or raise an obscure internal error.
    with pytest.raises((ValueError, RuntimeError)):
        cal.fit(logits, labels)


def test_single_valid_voxel():
    """Test fitting with only one valid voxel (too few for some calibrators)."""
    torch.manual_seed(0)
    cal = TemperatureScaling()
    logits = torch.randn(1, 3, 1, 1)
    labels = torch.randint(0, 3, (1, 1, 1))
    # TS should work with 1 voxel.
    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert probs.shape == (1, 3, 1, 1)
    assert torch.isfinite(probs).all()
    assert (probs >= 0).all()
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(1, 1, 1))
    torch.testing.assert_close(probs, torch.softmax(logits / cal.temperature, dim=1))


def test_class_absent_during_fit():
    """Test fitting when some classes are completely absent from labels."""
    cal = TemperatureScaling()
    # 3 classes, but labels only contain 0 and 1.
    logits = torch.randn(2, 3, 4, 4)
    labels = torch.randint(0, 2, (2, 4, 4))
    # Should not crash.
    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert not torch.isnan(probs).any()


def test_logits_extremes():
    """Test numerical stability with extreme logits."""
    cal = TemperatureScaling()
    logits = torch.tensor([[[[1e30]], [[-1e30]], [[0.0]]]])  # (1, 3, 1, 1)
    labels = torch.tensor([[[0]]])
    # Should not result in NaNs
    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert not torch.isnan(probs).any()
    assert torch.allclose(probs.sum(dim=1), torch.ones(1, 1, 1), atol=1e-3)


def test_tiny_temperature():
    """Test TS with very small temperature (should be handled by fitting)."""
    # We can't easily force a tiny temperature via fit unless we control the data,
    # but we can check if the transform handles it.
    cal = TemperatureScaling()
    # Manually set a tiny T if possible, or just fit on very confident data.
    logits = torch.randn(2, 3, 4, 4) * 100
    labels = torch.randint(0, 3, (2, 4, 4))
    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert not torch.isnan(probs).any()


def test_non_contiguous_tensors():
    """Verify support for transposed or non-contiguous tensors."""
    torch.manual_seed(0)
    cal = TemperatureScaling()
    logits = torch.randn(2, 3, 4, 4).transpose(2, 3)
    labels = torch.randint(0, 3, (2, 4, 4)).transpose(1, 2)
    assert not logits.is_contiguous() and not labels.is_contiguous()

    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert probs.shape == (2, 3, 4, 4)
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(2, 4, 4))
    torch.testing.assert_close(probs, cal.transform(logits.contiguous()))

    reference = TemperatureScaling().fit(logits.contiguous(), labels.contiguous())
    assert cal.temperature == pytest.approx(reference.temperature)
    torch.testing.assert_close(probs, reference.transform(logits))


def test_float16_stability():
    """Test with float16 tensors."""
    cal = TemperatureScaling()
    logits = torch.randn(2, 3, 4, 4).half()
    labels = torch.randint(0, 3, (2, 4, 4))
    # Many PyTorch ops are unstable in half on CPU. Fiducio docs say:
    # "Predictions compute in float32".
    # Let's see if it casts internally.
    cal.fit(logits, labels)
    probs = cal.transform(logits)
    assert probs.dtype == torch.float32


def test_load_on_different_device(tmp_path):
    """Verify load_calibrator handles map_location."""
    cal = TemperatureScaling().fit(torch.randn(2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4)))
    path = tmp_path / "test_cal.pt"
    save_calibrator(cal, path)
    # Load explicitly to CPU (default)
    cal_loaded = load_calibrator(path, map_location="cpu")
    assert isinstance(cal_loaded, TemperatureScaling)


def test_malformed_checkpoint(tmp_path):
    """Test loading a file that is not a calibrator."""
    path = tmp_path / "malformed.pt"
    path.write_text("not a torch file")
    with pytest.raises(ValueError):
        load_calibrator(path)


def test_negative_n_bins_isotonic():
    """Test BinaryIsotonicCalibration with invalid n_bins."""
    with pytest.raises(ValueError):
        BinaryIsotonicCalibration(n_bins=-1)


def test_C1_calibrator():
    """Test behavior when C=1 (which should be invalid for softmax-based)."""
    cal = TemperatureScaling()
    logits = torch.randn(2, 1, 4, 4)
    labels = torch.randint(0, 1, (2, 4, 4))
    # Should fail because softmax on C=1 is always 1.0, and Fiducio expects C >= 2.
    with pytest.raises(ValueError):
        cal.fit(logits, labels)


def test_single_valid_voxel_mask():
    """Test fitting with a mask that leaves only one voxel."""
    torch.manual_seed(0)
    cal = TemperatureScaling()
    logits = torch.randn(2, 3, 4, 4)
    labels = torch.randint(0, 3, (2, 4, 4))
    mask = torch.zeros((2, 4, 4), dtype=torch.bool)
    mask[0, 0, 0] = True

    cal.fit(logits, labels, mask=mask)
    probs = cal.transform(logits)
    assert probs.shape == (2, 3, 4, 4)
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(2, 4, 4))
    masked_probs = cal.transform(logits, mask=mask)
    flat = masked_probs.permute(0, 2, 3, 1)
    assert torch.all(flat[~mask] == 0)
    torch.testing.assert_close(flat[mask], probs.permute(0, 2, 3, 1)[mask])


def test_saturated_probs_input():
    """Test input_type='probs' with saturated (0 or 1) probabilities."""
    cal = TemperatureScaling(input_type="probs")
    probs = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]])  # (1, 3, 1, 1)
    labels = torch.tensor([[[0]]])
    # Logits of 0.0 prob are -inf. Should be handled.
    cal.fit(probs, labels)
    res = cal.transform(probs)
    assert not torch.isnan(res).any()


def test_refit_preservation():
    """Verify that a failed refit preserves the previous fitted state."""
    torch.manual_seed(0)
    cal = TemperatureScaling()
    logits = torch.randn(2, 3, 4, 4)
    labels = torch.randint(0, 3, (2, 4, 4))
    cal.fit(logits, labels)
    classes, temperature = cal.num_classes, cal.temperature

    cal.lr = 1e308  # overflow during optimisation, after the state is usable
    with pytest.raises(ValueError, match="non-finite"):
        cal.fit(logits, labels)

    assert cal.num_classes == classes
    assert cal.is_fitted
    assert cal.temperature == temperature


def test_mismatch_classes_transform():
    """Verify ValueError when transform is called with different C than fit."""
    cal = TemperatureScaling().fit(torch.randn(2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4)))
    with pytest.raises(ValueError):
        cal.transform(torch.randn(2, 4, 4, 4))


def test_two_channel_from_binary_shapes():
    """Test two_channel_from_binary with various shapes."""
    # (B, 1, H, W) -> (B, 2, H, W)
    logits = torch.randn(2, 1, 8, 8)
    out = two_channel_from_binary(logits)
    assert out.shape == (2, 2, 8, 8)

    # (N, 1) -> (N, 2)
    logits_flat = torch.randn(100, 1)
    out_flat = two_channel_from_binary(logits_flat)
    assert out_flat.shape == (100, 2)
