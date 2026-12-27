"""Tests for streaming voxel sampling, Calibrator.fit_loader, and TS L-BFGS default."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from conftest import synthetic_logits, to_probs
from fiducio import (
    BinaryIsotonicCalibration,
    MatrixScaling,
    TemperatureScaling,
    expected_calibration_error,
    load_calibrator,
    negative_log_likelihood,
)
from fiducio.sampling import VoxelSample, _water_fill_quotas, collect_voxel_sample


class ScaleModel(torch.nn.Module):
    """Simple parameterized module returning scaled logits."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class BufferOnlyModel(torch.nn.Module):
    """Module with a buffer and no parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset


class ParameterlessModel(torch.nn.Module):
    """Module with neither parameters nor buffers."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class UnwrapInputModel(torch.nn.Module):
    """Accepts dict, tuple, or list inputs and returns the logits tensor inside."""

    def forward(self, x):
        if isinstance(x, dict):
            return x["logits"]
        return x[0]


class UnconsumedLoader:
    """Sentinel iterable that fails the test if iteration ever starts."""

    def __init__(self) -> None:
        self.iterated = False

    def __iter__(self):
        self.iterated = True
        raise AssertionError("loader should not have been iterated on invalid configuration")


# ------------------------------------------------------------ water-filling


def test_water_fill_quotas_edge_cases():
    assert _water_fill_quotas([3, 4, 5], 20) == [3, 4, 5]
    assert _water_fill_quotas([3, 100, 100], 10) == [3, 4, 3]
    assert _water_fill_quotas([4, 100, 100], 10) == [4, 3, 3]
    assert _water_fill_quotas([10, 0, 10, 10], 5) == [2, 0, 2, 1]
    # Budget smaller than the number of active classes goes to lowest class ids.
    assert _water_fill_quotas([10, 10, 10, 10], 2) == [1, 1, 0, 0]


# --------------------------------------------------- collect_voxel_sample basics


@pytest.mark.parametrize("shape", [(4, 3, 8, 8), (3, 4, 4, 6, 6), (60, 3)])
@pytest.mark.parametrize("strategy", ["stratified", "uniform"])
def test_collect_voxel_sample_2d_3d_and_tabular(shape, strategy):
    logits, labels = synthetic_logits(shape, seed=10)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    model = ScaleModel(1.0)
    sample = collect_voxel_sample(model, loader, max_voxels=50, strategy=strategy, seed=7)

    assert isinstance(sample, VoxelSample)
    assert sample.predictions.device.type == "cpu"
    assert sample.predictions.dtype == torch.float32
    assert sample.targets.device.type == "cpu"
    assert sample.targets.dtype == torch.long
    assert sample.predictions.shape[1] == shape[1]
    assert sample.predictions.shape[0] == sample.targets.shape[0]
    assert sample.predictions.shape[0] <= 50
    total_voxels = int(labels.numel())
    assert sample.n_seen == total_voxels
    assert sample.n_images == shape[0]
    assert sample.strategy == strategy
    assert sample.seed == 7


@pytest.mark.parametrize("container", ["dict", "tuple", "list"])
def test_collect_voxel_sample_structured_inputs_and_models(container):
    logits, labels = synthetic_logits((4, 3, 4, 4), seed=11)
    batches = []
    for i in range(0, 4, 2):
        x = logits[i : i + 2]
        y = labels[i : i + 2]
        if container == "dict":
            inp = {"logits": x, "meta": "case"}
        elif container == "tuple":
            inp = (x, "extra")
        else:
            inp = [x, 123]
        batches.append((inp, y))

    sample = collect_voxel_sample(UnwrapInputModel(), batches, max_voxels=100, seed=0)
    assert sample.n_seen == labels.numel()
    assert sample.n_images == 4
    assert sample.predictions.shape == (labels.numel(), 3)


def test_collect_voxel_sample_parameterless_buffer_and_callable_models():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=12)
    loader = [(logits, labels)]
    for model in (ParameterlessModel(), BufferOnlyModel(), lambda x: x):
        sample = collect_voxel_sample(model, loader, max_voxels=100, seed=0)
        assert sample.n_seen == labels.numel()
        assert sample.predictions.dtype == torch.float32
    # Explicit device and a class appearing in batch 1 only while total <= max_voxels.
    b1 = (torch.randn(4, 3), torch.tensor([0, 0, 2, 2]))
    b2 = (torch.randn(4, 3), torch.tensor([0, 0, 1, 1]))
    sample = collect_voxel_sample(
        ParameterlessModel(), [b1, b2], max_voxels=20, device="cpu", seed=0
    )
    assert sample.n_seen == 8 and sample.predictions.shape == (8, 3)


def test_collect_voxel_sample_masks_ignore_index_and_empty_batches():
    logits, labels = synthetic_logits((4, 3, 4, 4), seed=13)
    labels = labels.clone()
    labels[0, :2, :] = 255
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[1, :, :2] = False
    # Put NaNs in masked-out locations to verify masked positions are skipped.
    logits = logits.clone()
    logits[~mask.unsqueeze(1).expand_as(logits)] = float("nan")

    empty_x = torch.empty(0, 3, 4, 4)
    empty_y = torch.empty(0, 4, 4, dtype=torch.long)
    all_masked_y = torch.full((1, 4, 4), 255, dtype=torch.long)
    all_masked_x = torch.randn(1, 3, 4, 4)

    batches = [
        (empty_x, empty_y),
        (all_masked_x, all_masked_y),
        (logits[:2], labels[:2], mask[:2]),
        (logits[2:], labels[2:], mask[2:]),
    ]
    sample = collect_voxel_sample(
        ParameterlessModel(), batches, max_voxels=1000, ignore_index=255, seed=0
    )
    expected_valid = int((mask & (labels != 255)).sum())
    assert sample.n_seen == expected_valid
    assert sample.n_images == 5  # 1 all-masked + 4 real; empty batch adds 0
    assert sample.predictions.shape == (expected_valid, 3)
    assert torch.isfinite(sample.predictions).all()
    assert not bool((sample.targets == 255).any())


def test_collect_voxel_sample_empty_batch_does_not_lock_target_kind():
    # First batch is empty with hard-shaped targets; subsequent batches are soft.
    logits, _ = synthetic_logits((2, 3, 4, 4), seed=14)
    soft = to_probs(logits * 0.5)
    batches = [
        (torch.empty(0, 3, 4, 4), torch.empty(0, 4, 4, dtype=torch.long)),
        (logits, soft),
    ]
    sample = collect_voxel_sample(ParameterlessModel(), batches, max_voxels=50, seed=0)
    assert sample.targets.ndim == 2
    assert sample.targets.shape == sample.predictions.shape
    assert sample.targets.dtype == torch.float32


def test_collect_voxel_sample_soft_targets_including_exact_onehot_batch():
    logits, labels = synthetic_logits((4, 3, 4, 4), seed=15)
    # Batch 0 has exact one-hot soft targets (which flatten_valid would collapse
    # to hard labels); batch 1 has fractional MHR targets.
    onehot = torch.nn.functional.one_hot(labels[:2], 3).permute(0, 3, 1, 2).float()
    fractional = to_probs(logits[2:] * 0.7)
    mask0 = torch.ones(2, 4, 4, dtype=torch.bool)
    mask0[0, 0, :] = False
    batches = [
        (logits[:2], onehot, mask0),
        (logits[2:], fractional, torch.ones(2, 4, 4, dtype=torch.bool)),
    ]
    for strategy in ("stratified", "uniform"):
        sample = collect_voxel_sample(
            ParameterlessModel(), batches, max_voxels=40, strategy=strategy, seed=3
        )
        assert sample.predictions.shape == (40, 3)
        assert sample.targets.shape == (40, 3)
        assert sample.targets.dtype == torch.float32
        torch.testing.assert_close(sample.targets.sum(dim=1), torch.ones(40), atol=1e-5, rtol=1e-5)


def test_collect_voxel_sample_preserves_model_training_mode():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=16)
    loader = [(logits, labels)]
    for training in (False, True):
        model = ScaleModel(1.0)
        model.train(training)
        collect_voxel_sample(model, loader, max_voxels=20, seed=0)
        assert model.training is training


# -------------------------------------------- sampling strategies & determinism


def test_stratified_preserves_rare_class_under_small_budget():
    # Class 0: 9,800 voxels; Class 1: 180 voxels; Class 2 (rare lesion): 20 voxels.
    g = torch.Generator().manual_seed(20)
    n = 10_000
    labels = torch.zeros(n, dtype=torch.long)
    labels[9_800:9_980] = 1
    labels[9_980:] = 2
    logits = torch.randn(n, 3, generator=g)

    # Stream in chunks so rare class appears only in the last batch after class 0 filled the budget.
    batches = [(logits[i : i + 1000], labels[i : i + 1000]) for i in range(0, n, 1000)]

    strat = collect_voxel_sample(
        ParameterlessModel(), batches, max_voxels=300, strategy="stratified", seed=0
    )
    assert strat.predictions.shape[0] == 300
    assert strat.n_seen == n
    counts = torch.bincount(strat.targets, minlength=3).tolist()
    # Water-filling: class 2 gets all 20; remaining 280 split evenly -> [140, 140, 20].
    assert counts == [140, 140, 20]

    # Uniform on the same stream mostly samples the dominant background class.
    unif = collect_voxel_sample(
        ParameterlessModel(), batches, max_voxels=300, strategy="uniform", seed=0
    )
    assert unif.predictions.shape[0] == 300
    assert int((unif.targets == 2).sum()) < 20


def test_stratified_and_uniform_peak_retained_voxels_bounded(monkeypatch):
    import fiducio.sampling as sampling_mod

    peaks: list[int] = []
    orig_merge = sampling_mod._merge_into_reservoir

    def tracking_merge(*args, **kwargs):
        res = orig_merge(*args, **kwargs)
        if res is not None:
            peaks.append(int(res[0].numel()))
        return res

    monkeypatch.setattr(sampling_mod, "_merge_into_reservoir", tracking_merge)

    g = torch.Generator().manual_seed(21)
    # 5 batches of 400 voxels each -> 2000 total, cap at 120.
    batches = [
        (torch.randn(2, 4, 10, 20, generator=g), torch.randint(0, 4, (2, 10, 20), generator=g))
        for _ in range(5)
    ]
    for strategy in ("uniform", "stratified"):
        peaks.clear()
        sample = collect_voxel_sample(
            ParameterlessModel(), batches, max_voxels=120, strategy=strategy, seed=4
        )
        assert sample.predictions.shape[0] == 120
        assert max(peaks) <= 120


def test_uniform_reservoir_handles_all_rejected_and_oversized_batches():
    # Tiny cap (5) across many batches ensures branches where incoming batch exceeds
    # cap and branches where no incoming keys beat the reservoir threshold are hit.
    g = torch.Generator().manual_seed(22)
    batches = [
        (torch.randn(200, 3, generator=g), torch.randint(0, 3, (200,), generator=g))
        for _ in range(15)
    ]
    sample = collect_voxel_sample(
        ParameterlessModel(), batches, max_voxels=5, strategy="uniform", seed=0
    )
    assert sample.predictions.shape == (5, 3)
    assert sample.n_seen == 3000


def test_stratified_quota_shrink_and_zero_quota_class():
    # max_voxels = 2 with 3 classes: class 2 appears first, then classes 0 and 1
    # take the 2 slots (lowest class ids) and class 2 is dropped to cap=0.
    g = torch.Generator().manual_seed(23)
    b1 = (torch.randn(10, 3, generator=g), torch.full((10,), 2, dtype=torch.long))
    b2 = (
        torch.randn(10, 3, generator=g),
        torch.cat([torch.zeros(5, dtype=torch.long), torch.ones(5, dtype=torch.long)]),
    )
    sample = collect_voxel_sample(
        ParameterlessModel(), [b1, b2], max_voxels=2, strategy="stratified", seed=0
    )
    assert sample.predictions.shape == (2, 3)
    assert sample.targets.tolist() == [0, 1]


@pytest.mark.parametrize("strategy", ["stratified", "uniform"])
def test_sampling_determinism_seeds_and_default_dtype(strategy):
    logits, labels = synthetic_logits((4, 3, 8, 8), seed=24)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    model = ParameterlessModel()

    s0_a = collect_voxel_sample(model, loader, max_voxels=80, strategy=strategy, seed=0)
    s0_b = collect_voxel_sample(model, loader, max_voxels=80, strategy=strategy, seed=0)
    s1 = collect_voxel_sample(model, loader, max_voxels=80, strategy=strategy, seed=1)

    assert torch.equal(s0_a.predictions, s0_b.predictions)
    assert torch.equal(s0_a.targets, s0_b.targets)
    assert not torch.equal(s0_a.predictions, s1.predictions)

    # seed=None succeeds and returns seed=None.
    s_none = collect_voxel_sample(model, loader, max_voxels=80, strategy=strategy, seed=None)
    assert s_none.seed is None
    assert s_none.predictions.shape == (80, 3)

    # float64 default dtype must not alter sampled values or output dtypes.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        s0_f64 = collect_voxel_sample(model, loader, max_voxels=80, strategy=strategy, seed=0)
    finally:
        torch.set_default_dtype(previous)
    assert s0_f64.predictions.dtype == torch.float32
    assert s0_f64.targets.dtype == torch.long
    assert torch.equal(s0_f64.predictions, s0_a.predictions)
    assert torch.equal(s0_f64.targets, s0_a.targets)


# ------------------------------------------------ collect_voxel_sample errors


def test_collect_voxel_sample_validation_errors():
    logits, labels = synthetic_logits((2, 3, 4, 4), seed=30)
    loader = [(logits, labels)]
    model = ParameterlessModel()

    with pytest.raises(TypeError, match="model must be callable"):
        collect_voxel_sample("not_callable", loader)
    with pytest.raises(ValueError, match="loader must be an iterable"):
        collect_voxel_sample(model, logits)
    with pytest.raises(ValueError, match="max_voxels must be an integer >= 1"):
        collect_voxel_sample(model, loader, max_voxels=0)
    with pytest.raises(ValueError, match="max_voxels must be an integer >= 1"):
        collect_voxel_sample(model, loader, max_voxels=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_voxels must be an integer >= 1"):
        collect_voxel_sample(model, loader, max_voxels=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strategy must be one of"):
        collect_voxel_sample(model, loader, strategy="random")
    with pytest.raises(ValueError, match="seed must be an integer or None"):
        collect_voxel_sample(model, loader, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed must be an integer or None"):
        collect_voxel_sample(model, loader, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_type must be"):
        collect_voxel_sample(model, loader, input_type="scores")
    with pytest.raises(TypeError, match="ignore_index must be an int"):
        collect_voxel_sample(model, loader, ignore_index=True)  # type: ignore[arg-type]

    # Empty loader and all-ignored loader
    with pytest.raises(ValueError, match="no valid voxels found in loader"):
        collect_voxel_sample(model, [])
    with pytest.raises(ValueError, match="no valid voxels found in loader"):
        collect_voxel_sample(model, [(logits, torch.full_like(labels, -100))])

    # Bad batch structure / model return type / complex output
    with pytest.raises(ValueError, match="each loader batch must be"):
        collect_voxel_sample(model, [123])
    with pytest.raises(ValueError, match="each loader batch must be"):
        collect_voxel_sample(model, [(logits,)])
    with pytest.raises(TypeError, match="the model must return a tensor"):
        collect_voxel_sample(lambda x: "bad", loader)
    with pytest.raises(TypeError, match="complex tensors are not supported"):
        collect_voxel_sample(lambda x: x.to(torch.complex64), loader)

    # Integer output is cast to float32 cleanly
    int_sample = collect_voxel_sample(lambda x: x.long(), loader, max_voxels=20)
    assert int_sample.predictions.dtype == torch.float32

    # Inconsistent class counts across batches
    logits4, labels4 = synthetic_logits((2, 4, 4, 4), seed=31)
    with pytest.raises(ValueError, match="expected|C=3"):
        collect_voxel_sample(model, [(logits, labels), (logits4, labels4)])

    # Mixed hard and soft targets across batches
    with pytest.raises(ValueError, match="hard and soft targets must not be mixed"):
        collect_voxel_sample(model, [(logits, labels), (logits, to_probs(logits))])


# ------------------------------------------------------- Calibrator.fit_loader


def test_fit_loader_3d_temperature_and_matrix_scaling():
    logits, labels = synthetic_logits((4, 3, 6, 8, 8), seed=40, scale=4.0)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    model = ScaleModel(1.0)
    model.eval()
    raw_nll = float(negative_log_likelihood(to_probs(logits), labels))

    ts = TemperatureScaling(device="cpu").fit_loader(model, loader, max_voxels=500, seed=0)
    assert ts.is_fitted and ts.num_classes == 3 and ts.optimizer == "lbfgs"
    assert float(negative_log_likelihood(ts.transform(logits), labels)) < raw_nll - 1e-2

    ms = MatrixScaling(device="cpu", max_iter=50).fit_loader(
        model, loader, max_voxels=500, strategy="uniform", seed=0
    )
    assert ms.is_fitted and ms.num_classes == 3
    assert float(negative_log_likelihood(ms.transform(logits), labels)) < raw_nll - 1e-2
    assert not model.training


def test_fit_loader_with_val_loader_and_early_stopping():
    fit_x, fit_y = synthetic_logits((4, 3, 6, 6), seed=41, scale=4.0)
    val_x, val_y = synthetic_logits((4, 3, 6, 6), seed=42, scale=4.0)
    fit_loader = DataLoader(TensorDataset(fit_x, fit_y), batch_size=2)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=2)
    model = ScaleModel(1.0)

    ts = TemperatureScaling(patience=4, lr_patience=2, device="cpu").fit_loader(
        model, fit_loader, max_voxels=100, val_loader=val_loader, val_max_voxels=80, seed=0
    )
    assert ts.is_fitted and ts.optimizer == "adam" and ts._val is None
    raw_val_nll = float(negative_log_likelihood(to_probs(val_x), val_y))
    assert float(negative_log_likelihood(ts.transform(val_x), val_y)) <= raw_val_nll

    ms = MatrixScaling(patience=4, max_iter=80, device="cpu").fit_loader(
        model, fit_loader, max_voxels=100, val_loader=val_loader, seed=None
    )
    assert ms.is_fitted and ms._val is None


def test_fit_loader_binary_isotonic_and_probs_input():
    logits, labels = synthetic_logits((4, 2, 6, 6), seed=43, scale=3.0)
    probs = to_probs(logits)
    loader = DataLoader(TensorDataset(probs, labels), batch_size=2)
    iso = BinaryIsotonicCalibration(input_type="probs", n_bins=20, device="cpu")
    iso.fit_loader(ParameterlessModel(), loader, max_voxels=100, seed=0)
    assert iso.is_fitted and iso.num_classes == 2
    out = iso.transform(probs)
    assert out.shape == probs.shape and torch.isfinite(out).all()


def test_fit_loader_works_inside_inference_mode():
    logits, labels = synthetic_logits((2, 3, 6, 6), seed=44, scale=3.0)
    loader = [(logits, labels)]
    with torch.inference_mode():
        cal = TemperatureScaling(device="cpu").fit_loader(
            ParameterlessModel(), loader, max_voxels=50, seed=0
        )
    assert cal.is_fitted
    assert torch.isfinite(cal.transform(logits)).all()


def test_fit_loader_fail_fast_before_iterating_loader():
    model = ParameterlessModel()

    # Early stopping configured without val_loader
    loader = UnconsumedLoader()
    with pytest.raises(ValueError, match="requires val_loader"):
        TemperatureScaling(patience=3, device="cpu").fit_loader(model, loader)
    assert not loader.iterated

    # val_loader given without early stopping
    loader = UnconsumedLoader()
    val_loader = UnconsumedLoader()
    with pytest.raises(ValueError, match="early stopping is not configured"):
        TemperatureScaling(device="cpu").fit_loader(model, loader, val_loader=val_loader)
    assert not loader.iterated and not val_loader.iterated

    # val_loader given to BinaryIsotonicCalibration
    loader = UnconsumedLoader()
    val_loader = UnconsumedLoader()
    with pytest.raises(ValueError, match="does not support early stopping"):
        BinaryIsotonicCalibration(device="cpu").fit_loader(model, loader, val_loader=val_loader)
    assert not loader.iterated and not val_loader.iterated

    # Invalid sampling args (max_voxels, strategy, seed, val_max_voxels)
    for kw, match in [
        ({"max_voxels": 0}, "max_voxels"),
        ({"max_voxels": True}, "max_voxels"),
        ({"strategy": "bad"}, "strategy"),
        ({"seed": False}, "seed"),
        ({"val_max_voxels": 0}, "val_max_voxels"),
        ({"val_max_voxels": True}, "val_max_voxels"),
    ]:
        loader = UnconsumedLoader()
        with pytest.raises(ValueError, match=match):
            TemperatureScaling(device="cpu").fit_loader(model, loader, **kw)
        assert not loader.iterated

    # Invalid mutated calibrator hyperparameter
    loader = UnconsumedLoader()
    cal = TemperatureScaling(device="cpu")
    cal.max_iter = 0
    with pytest.raises(ValueError, match="max_iter must be > 0"):
        cal.fit_loader(model, loader)
    assert not loader.iterated

    # Invalid val_loader type
    loader = UnconsumedLoader()
    with pytest.raises(ValueError, match="val_loader must be an iterable"):
        TemperatureScaling(patience=3, device="cpu").fit_loader(
            model, loader, val_loader=torch.zeros(2, 3)
        )
    assert not loader.iterated


# ----------------------------------------- TemperatureScaling L-BFGS default


def test_temperature_scaling_default_optimizer_resolution_and_persistence(tmp_path):
    ts_default = TemperatureScaling(device="cpu")
    assert ts_default.optimizer == "lbfgs"
    assert ts_default.lr == 1.0
    assert ts_default.max_iter == 100
    assert ts_default.get_config()["optimizer"] == "lbfgs"

    ts_pat = TemperatureScaling(patience=5, device="cpu")
    assert ts_pat.optimizer == "adam"
    assert ts_pat.lr == 0.1
    assert ts_pat.max_iter == 200
    assert ts_pat.get_config()["optimizer"] == "adam"

    ts_lr_pat = TemperatureScaling(lr_patience=3, device="cpu")
    assert ts_lr_pat.optimizer == "adam"
    assert ts_lr_pat.get_config()["optimizer"] == "adam"

    # Explicit optimizer='lbfgs' with early stopping must still raise.
    with pytest.raises(ValueError, match="requires optimizer='adam'"):
        TemperatureScaling(optimizer="lbfgs", patience=5, device="cpu")
    with pytest.raises(ValueError, match="requires optimizer='adam'"):
        TemperatureScaling(optimizer="lbfgs", lr_patience=2, device="cpu")

    # Explicit optimizer='lbfgs' also rejects post-construction patience assignment.
    ts_explicit = TemperatureScaling(optimizer="lbfgs", device="cpu")
    ts_explicit.patience = 3
    with pytest.raises(ValueError, match="requires optimizer='adam'"):
        ts_explicit.get_config()

    # Invalid post-construction patience on implicit TS does not mutate optimizer.
    ts_bad = TemperatureScaling(device="cpu")
    ts_bad.patience = 0
    with pytest.raises(ValueError, match="patience must be > 0"):
        ts_bad.get_config()
    assert ts_bad.optimizer == "lbfgs"

    # Custom lr assigned before post-construction patience is preserved.
    ts_custom_lr = TemperatureScaling(device="cpu")
    ts_custom_lr.lr = 0.05
    ts_custom_lr.patience = 3
    cfg = ts_custom_lr.get_config()
    assert cfg["optimizer"] == "adam" and cfg["lr"] == 0.05 and cfg["patience"] == 3

    # Round-trip save/load for both default L-BFGS and patience-resolved Adam.
    logits, labels = synthetic_logits((4, 3, 6, 6), seed=50, scale=4.0)
    val_x, val_y = synthetic_logits((2, 3, 6, 6), seed=51, scale=4.0)
    ts_default.fit(logits, labels)
    ts_pat.fit(logits, labels, val_predictions=val_x, val_targets=val_y)

    for name, cal in (("lbfgs.pt", ts_default), ("adam.pt", ts_pat)):
        path = tmp_path / name
        cal.save(path)
        loaded = load_calibrator(path)
        assert loaded.get_config() == cal.get_config()
        assert loaded.optimizer == cal.optimizer
        torch.testing.assert_close(loaded.transform(logits), cal.transform(logits))


def test_temperature_scaling_lbfgs_numerical_edge_cases_and_adam_equivalence():
    # Well-behaved case: L-BFGS default matches Adam to high precision.
    logits, labels = synthetic_logits((8, 4, 10, 10), seed=60, scale=3.5)
    ts_lbfgs = TemperatureScaling(device="cpu").fit(logits, labels)
    ts_adam = TemperatureScaling(optimizer="adam", device="cpu").fit(logits, labels)
    assert ts_lbfgs.temperature == pytest.approx(ts_adam.temperature, rel=1e-2)
    torch.testing.assert_close(
        ts_lbfgs.transform(logits), ts_adam.transform(logits), atol=1e-3, rtol=1e-3
    )

    # Saturated logits (1e4 * z) with errors
    g = torch.Generator().manual_seed(61)
    base = torch.randn(500, 4, generator=g)
    sat_labels = base.argmax(dim=1).clone()
    sat_labels[:50] = (sat_labels[:50] + 1) % 4
    sat_cal = TemperatureScaling(device="cpu").fit(base * 1e4, sat_labels)
    sat_probs = sat_cal.transform(base * 1e4)
    assert torch.isfinite(sat_probs).all() and sat_cal.temperature > 100.0

    # Extreme 1e30 logits with wrong label and huge initial temperature (tests exp clamp guard)
    ext_z = torch.tensor([[1e30, 0.0, 0.0]])
    ext_y = torch.tensor([1])
    ext_cal = TemperatureScaling(device="cpu").fit(ext_z, ext_y)
    assert math.isfinite(ext_cal.temperature) and ext_cal.temperature >= 1e-6
    assert torch.isfinite(ext_cal.transform(ext_z)).all()

    huge_init_cal = TemperatureScaling(init_temperature=1e37, device="cpu").fit(logits, labels)
    assert math.isfinite(huge_init_cal.temperature) and huge_init_cal.temperature >= 1e-6
    assert torch.isfinite(huge_init_cal.transform(logits)).all()

    # Noisy labels requiring very large T
    g2 = torch.Generator().manual_seed(62)
    noisy_y = torch.randint(0, 10, (5_000,), generator=g2)
    noisy_z = torch.randn(5_000, 10, generator=g2) * 3.0
    noisy_cal = TemperatureScaling(device="cpu").fit(noisy_z, noisy_y)
    noisy_p = noisy_cal.transform(noisy_z)
    assert noisy_cal.temperature > 100.0
    assert float(negative_log_likelihood(noisy_p, noisy_y)) < math.log(10) + 2e-3
    assert float(expected_calibration_error(noisy_p, noisy_y)) < 2e-2

    # Tiny N=8 and missing class
    tiny_z = torch.randn(8, 5, generator=g2) * 2.0
    tiny_y = torch.randint(0, 2, (8,), generator=g2)  # classes 2, 3, 4 absent
    tiny_cal = TemperatureScaling(device="cpu").fit(tiny_z, tiny_y)
    tiny_p = tiny_cal.transform(tiny_z)
    assert torch.isfinite(tiny_p).all() and tiny_cal.temperature >= 1e-6

    # float64 default dtype
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        cal_f64 = TemperatureScaling(device="cpu").fit(logits, labels)
        out_f64 = cal_f64.transform(logits)
    finally:
        torch.set_default_dtype(previous)
    assert out_f64.dtype == torch.float32
    torch.testing.assert_close(out_f64, ts_lbfgs.transform(logits), rtol=0, atol=0)
    assert np.isfinite(cal_f64.temperature)


def test_half_precision_probs_and_soft_targets_renormalized():
    g = torch.Generator().manual_seed(70)
    for dtype in (torch.bfloat16, torch.float16):
        probs = torch.softmax(torch.randn(4, 5, 8, 8, generator=g), dim=1).to(dtype)
        labels = torch.randint(0, 5, (4, 8, 8), generator=g)
        cal = TemperatureScaling(input_type="probs", device="cpu").fit_loader(
            lambda x: x, [(probs, labels)], max_voxels=200, seed=0
        )
        assert cal.is_fitted and math.isfinite(cal.temperature)

        logits = torch.randn(2, 5, 8, 8, generator=g)
        y_soft = torch.softmax(torch.randn(2, 5, 8, 8, generator=g), dim=1).to(dtype)
        cal_soft = TemperatureScaling(device="cpu").fit_loader(
            lambda x: x, [(logits, y_soft)], max_voxels=100, seed=0
        )
        assert cal_soft.is_fitted and math.isfinite(cal_soft.temperature)

        # Also exercise uniform strategy with half-precision probs and soft targets.
        s_unif = collect_voxel_sample(
            lambda x: x,
            [(probs, labels)],
            max_voxels=120,
            strategy="uniform",
            seed=1,
            input_type="probs",
        )
        assert s_unif.predictions.dtype == torch.float32
        assert torch.allclose(
            s_unif.predictions.sum(dim=1),
            torch.ones(s_unif.predictions.shape[0]),
            atol=1e-5,
        )


def test_collect_voxel_sample_under_inference_mode_soft_targets():
    g = torch.Generator().manual_seed(71)
    z = torch.randn(2, 3, 8, 8, generator=g)
    y_soft = torch.softmax(torch.randn(2, 3, 8, 8, generator=g), dim=1)
    with torch.inference_mode():
        inf_z = z.clone()
        inf_y = y_soft.clone()
        sample = collect_voxel_sample(lambda x: x, [(inf_z, inf_y)], max_voxels=60, seed=0)
    assert not sample.predictions.is_inference()
    assert not sample.targets.is_inference()
    cal = TemperatureScaling(device="cpu").fit(sample.predictions, sample.targets)
    assert cal.is_fitted and math.isfinite(cal.temperature)


def test_temperature_scaling_lbfgs_small_scale_and_huge_init():
    torch.manual_seed(0)
    z_base = torch.randn(4000, 4)
    y = torch.multinomial(torch.softmax(z_base, dim=1), 1).squeeze(1)
    z_small = z_base * 1e-4

    ts_lbfgs = TemperatureScaling(device="cpu").fit(z_small, y)
    ts_adam = TemperatureScaling(optimizer="adam", max_iter=500, device="cpu").fit(z_small, y)
    assert ts_lbfgs.optimizer == "lbfgs"
    assert abs(ts_lbfgs.temperature - 1e-4) < 5e-5
    assert negative_log_likelihood(ts_lbfgs.transform(z_small), y) <= (
        negative_log_likelihood(ts_adam.transform(z_small), y) + 1e-4
    )

    # init_temperature > exp(85) clamps strictly inside the active interval and still optimizes.
    z_huge = z_base * 1e35
    ts_huge = TemperatureScaling(init_temperature=1e38, device="cpu").fit(z_huge, y)
    assert math.isfinite(ts_huge.temperature)
    assert ts_huge.temperature < 1e36
    assert abs(ts_huge.temperature - 1e35) / 1e35 < 0.2


def test_fit_loader_non_iterable_val_and_max_int64_seed_and_failed_fit_rollback():
    consumed = False

    def spy_loader():
        nonlocal consumed
        consumed = True
        yield torch.randn(1, 3, 4, 4), torch.randint(0, 3, (1, 4, 4))

    cal = TemperatureScaling(patience=5, device="cpu")
    with pytest.raises(ValueError, match="val_loader must be an iterable"):
        cal.fit_loader(lambda x: x, spy_loader(), val_loader=42)
    assert not consumed

    # seed = 2**63 - 1 wraps safely when deriving val_seed.
    g = torch.Generator().manual_seed(72)
    batch = (torch.randn(2, 3, 4, 4, generator=g), torch.randint(0, 3, (2, 4, 4), generator=g))
    cal_max_seed = TemperatureScaling(patience=3, max_iter=10, device="cpu").fit_loader(
        lambda x: x, [batch], val_loader=[batch], max_voxels=32, seed=(1 << 63) - 1
    )
    assert cal_max_seed.is_fitted

    # Failed fit after mutating patience leaves optimizer unchanged on self.
    ts_default = TemperatureScaling(device="cpu")
    assert ts_default.optimizer == "lbfgs"
    ts_default.patience = 5
    with pytest.raises(ValueError, match="requires val_predictions"):
        ts_default.fit(batch[0], batch[1])
    assert ts_default.optimizer == "lbfgs"

    # Out-of-range seeds fail cleanly with ValueError before consuming loader.
    for bad_seed in (-(1 << 63) - 1, 1 << 64):
        with pytest.raises(ValueError, match="seed must lie"):
            collect_voxel_sample(lambda x: x, spy_loader(), max_voxels=16, seed=bad_seed)
    assert not consumed


def test_half_precision_logits_with_float32_soft_targets_fit_loader():
    soft_y = torch.full((2, 3, 4, 4), 1.0 / 3.0, dtype=torch.float32)
    for dtype in (torch.bfloat16, torch.float16):
        x_half = torch.randn(2, 3, 4, 4, dtype=dtype)
        cal = TemperatureScaling(device="cpu").fit_loader(
            lambda x: x, [(x_half, soft_y)], max_voxels=100, seed=0
        )
        assert cal.is_fitted and math.isfinite(cal.temperature)


def test_fit_under_inference_mode_soft_targets_2d_and_channels_last():
    from fiducio import VectorScaling

    with torch.inference_mode():
        z_2d = torch.randn(32, 3)
        y_2d = torch.softmax(torch.randn_like(z_2d), dim=1)
        vs_2d = VectorScaling(max_iter=5, device="cpu").fit(z_2d, y_2d)
        assert vs_2d.is_fitted

        z_cl = torch.randn(2, 3, 4, 4).to(memory_format=torch.channels_last)
        y_cl = torch.softmax(torch.randn_like(z_cl), dim=1)
        vs_cl = VectorScaling(max_iter=5, patience=3, device="cpu").fit(
            z_cl, y_cl, val_predictions=z_cl, val_targets=y_cl
        )
        assert vs_cl.is_fitted


def test_slotted_calibrator_subclass_commit():
    from fiducio import Calibrator

    class SlottedCalibrator(Calibrator):
        __slots__ = ("scale",)
        calibrator_id = "slotted_test_audit"

        def __init__(self) -> None:
            super().__init__(device="cpu")
            self.scale: float | None = None

        def _fit_core(self, z_flat: torch.Tensor, y_flat: torch.Tensor, num_classes: int) -> None:
            self.scale = 2.0

        def _map_logits(self, canonical: torch.Tensor) -> torch.Tensor:
            assert self.scale is not None
            return canonical * self.scale

        def _get_state(self) -> dict[str, object]:
            return {"scale": self.scale}

        def _set_state(self, state: dict[str, object]) -> None:
            self.scale = float(state["scale"]) if state["scale"] is not None else None  # type: ignore[arg-type]

    z = torch.randn(2, 3, 4, 4)
    y = torch.randint(0, 3, (2, 4, 4))
    cal_fit = SlottedCalibrator().fit(z, y)
    assert cal_fit.is_fitted and cal_fit.scale == 2.0
    cal_loader = SlottedCalibrator().fit_loader(lambda x: x, [(z, y)], max_voxels=32, seed=0)
    assert cal_loader.is_fitted and cal_loader.scale == 2.0


def test_temperature_scaling_lbfgs_ultra_tiny_logits():
    torch.manual_seed(0)
    z_base = torch.randn(500, 4)
    y = torch.multinomial(torch.softmax(z_base, dim=1), 1).squeeze(1)
    z_tiny = z_base * 1e-6

    ts = TemperatureScaling(device="cpu").fit(z_tiny, y)
    assert ts.optimizer == "lbfgs"
    assert abs(ts.temperature - 1e-6) < 5e-7
    assert negative_log_likelihood(ts.transform(z_tiny), y) < math.log(4) - 0.1
