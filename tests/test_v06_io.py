"""Regression tests for the 0.6.0 persistence, registry and tensor-helper audit."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import fiducio.registry as registry
from fiducio import (
    DirichletCalibration,
    MatrixScaling,
    TemperatureScaling,
    VectorScaling,
    expected_calibration_error,
    load_calibrator,
)
from fiducio.base import Calibrator
from fiducio.registry import get_calibrator_class, register_calibrator, registered_ids
from fiducio.utils import mean_human_response, to_tensor, validate_predictions


@pytest.fixture
def registry_copy(monkeypatch):
    """Let a test register throwaway classes without leaking them."""
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))


def _fitted_matrix_scaling():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 4, 4, generator=g)
    return MatrixScaling(device="cpu", max_iter=2).fit(z, z.argmax(1)), z


# --------------------------------------------------------------- corrupt files


@pytest.mark.parametrize(
    "payload",
    [
        b"r",  # struct.error from torch's legacy loader
        b"h\xc0\xb3IN\xe4\x88\xca\xcd\xffO#\xad'E\t",  # KeyError from the unpickler
        b"\x00\x01\x02not a torch file",
    ],
)
def test_corrupt_archive_raises_value_error_with_the_friendly_message(tmp_path, payload):
    path = tmp_path / "junk.pt"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="could not read Fiducio calibrator file"):
        load_calibrator(path)


def test_truncated_archive_raises_value_error(tmp_path):
    cal, _ = _fitted_matrix_scaling()
    path = tmp_path / "cal.pt"
    cal.save(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="could not read Fiducio calibrator file"):
        load_calibrator(path)


# ------------------------------------------------------------------ path input


def test_bytes_paths_roundtrip(tmp_path):
    cal, z = _fitted_matrix_scaling()
    path = os.fsencode(tmp_path / "bytes.pt")
    cal.save(path)
    assert torch.allclose(load_calibrator(path).transform(z), cal.transform(z), atol=1e-6)


def test_path_is_normalized_before_use(tmp_path):
    cal, _ = _fitted_matrix_scaling()
    path = tmp_path / "normalized.pt"
    cal.save(os.fspath(path) + os.sep)
    assert load_calibrator(os.fspath(path) + os.sep).calibrator_id == "matrix_scaling"


def test_empty_path_raises_value_error():
    with pytest.raises(ValueError, match="is a directory"):
        MatrixScaling(device="cpu").save("")


def test_load_accepts_a_device_object(tmp_path):
    cal, _ = _fitted_matrix_scaling()
    path = tmp_path / "device.pt"
    cal.save(path)
    assert load_calibrator(path, map_location=torch.device("cpu")).is_fitted


def test_missing_parent_directories_are_created(tmp_path):
    cal, _ = _fitted_matrix_scaling()
    path = tmp_path / "a" / "b" / "cal.pt"
    cal.save(path)
    assert load_calibrator(path).is_fitted


# ------------------------------------------------------- third-party calibrators


class PlainStateCalibrator(Calibrator):
    """Registered calibrator whose state is plain Python values."""

    def __init__(self, *, gain: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.gain = gain
        self.note: str | None = None

    def _fit_core(self, z_flat, y_flat, num_classes):
        self.gain = 2.0

    def _map_logits(self, canonical):
        return canonical * self.gain

    def _constructor_config(self):
        return {"gain": self.gain}

    def _get_state(self):
        return {"gain": self.gain, "note": self.note}

    def _set_state(self, state):
        self.gain = state["gain"]
        self.note = state["note"]


class LazyStateCalibrator(Calibrator):
    """Registered calibrator whose tensor parameter is created only in fit()."""

    def _fit_core(self, z_flat, y_flat, num_classes):
        self.coef = torch.ones(num_classes, device=z_flat.device)

    def _map_logits(self, canonical):
        return canonical * self.coef.view(1, -1, *([1] * (canonical.ndim - 2)))

    def _get_state(self):
        return {"coef": self.coef}

    def _set_state(self, state):
        self.coef = state["coef"]


def test_plain_python_state_roundtrips(tmp_path, registry_copy):
    register_calibrator("v06_plain_state")(PlainStateCalibrator)
    path = tmp_path / "plain.pt"
    cal = PlainStateCalibrator(device="cpu", gain=2.5)
    cal.note = "step"
    cal.save(path)
    loaded = load_calibrator(path)
    assert (loaded.gain, loaded.note) == (2.5, "step")

    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, 2, 3, 3, generator=g)
    fitted = PlainStateCalibrator(device="cpu").fit(z, z.argmax(1))
    fitted.save(path)
    loaded = load_calibrator(path)
    assert loaded.is_fitted and loaded.gain == fitted.gain == 2.0


def test_plain_state_values_do_not_disable_tensor_checks(tmp_path, registry_copy):
    register_calibrator("v06_tensor_state")(PlainStateCalibrator)
    path = tmp_path / "tensor.pt"
    cal = PlainStateCalibrator(device="cpu", gain=2.0)
    cal._get_state = lambda: {"gain": torch.tensor(2.0), "note": None}  # noqa: SLF001
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    payload["state"]["gain"] = torch.tensor(float("nan"))
    torch.save(payload, path)
    with pytest.raises(ValueError, match="finite floating tensor"):
        load_calibrator(path)


def test_lazily_created_third_party_state_roundtrips(tmp_path, registry_copy):
    register_calibrator("v06_lazy_state")(LazyStateCalibrator)
    g = torch.Generator().manual_seed(11)
    z = torch.randn(2, 3, 4, 4, generator=g)
    cal = LazyStateCalibrator(device="cpu").fit(z, z.argmax(1))
    path = tmp_path / "lazy.pt"
    cal.save(path)
    torch.testing.assert_close(load_calibrator(path).transform(z), cal.transform(z))


def test_plain_state_non_finite_values_are_rejected(tmp_path, registry_copy):
    register_calibrator("v06_plain_state")(PlainStateCalibrator)
    path = tmp_path / "plain_nan.pt"
    PlainStateCalibrator(device="cpu", gain=2.0).save(path)
    payload = torch.load(path, weights_only=True)
    payload["state"]["gain"] = float("nan")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="must be finite"):
        load_calibrator(path)


@pytest.mark.parametrize(
    "value",
    [
        {"thresholds": [1.0, float("nan")]},
        {"settings": {"x": float("inf")}},
        ({"inner": (float("-inf"),)},),
        complex(float("nan"), 0.0),
        {float("nan")},
        {float("nan"): 1.0},
        [torch.tensor(float("nan"))],
    ],
)
def test_nested_plain_state_non_finite_values_are_rejected(tmp_path, registry_copy, value):
    register_calibrator("v06_plain_state")(PlainStateCalibrator)
    path = tmp_path / "nested_nan.pt"
    cal = PlainStateCalibrator(device="cpu", gain=2.0)
    cal.note = value
    cal.save(path)
    with pytest.raises(ValueError, match="must be finite"):
        load_calibrator(path)


def test_huge_plain_integer_state_roundtrips(tmp_path, registry_copy):
    register_calibrator("v06_plain_state")(PlainStateCalibrator)
    path = tmp_path / "huge_int.pt"
    cal = PlainStateCalibrator(device="cpu", gain=2.0)
    cal.note = 10**400
    cal.save(path)
    assert load_calibrator(path).note == 10**400


@pytest.mark.parametrize("cls", [VectorScaling, MatrixScaling, DirichletCalibration])
@pytest.mark.parametrize("bad_row_sum", ["foo", 1.5, [1.0], torch.tensor(1.0), torch.ones(2)])
def test_fitted_affine_row_sum_tampering_is_rejected(tmp_path, cls, bad_row_sum):
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 4, 4, generator=g)
    cal = cls(device="cpu", max_iter=2).fit(z, z.argmax(1))
    path = tmp_path / "row_sum.pt"
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    payload["state"]["row_sum"] = bad_row_sum
    torch.save(payload, path)
    with pytest.raises(ValueError, match="unexpected saved parameter row_sum"):
        load_calibrator(path)


def test_lazy_third_party_missing_state_field_raises_value_error(tmp_path, registry_copy):
    register_calibrator("v06_lazy_state")(LazyStateCalibrator)
    g = torch.Generator().manual_seed(11)
    z = torch.randn(2, 3, 4, 4, generator=g)
    cal = LazyStateCalibrator(device="cpu").fit(z, z.argmax(1))
    path = tmp_path / "lazy_missing.pt"
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    del payload["state"]["coef"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="invalid saved calibrator state"):
        load_calibrator(path)


def test_unregistered_subclass_is_not_saved_under_the_parent_id(tmp_path):
    class CustomTemperature(TemperatureScaling):
        def _map_logits(self, canonical):
            return canonical * 100

    path = tmp_path / "subclass.pt"
    with pytest.raises(ValueError, match="not registered"):
        CustomTemperature(device="cpu").save(path)
    assert not path.exists()


def test_isotonic_plain_value_in_state_is_rejected(tmp_path):
    from fiducio import BinaryIsotonicCalibration

    p = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    cal = BinaryIsotonicCalibration(device="cpu").fit(p, torch.tensor([1, 0]))
    path = tmp_path / "isotonic.pt"
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    payload["state"]["x"] = 0.5
    torch.save(payload, path)
    with pytest.raises(ValueError, match="isotonic coordinates"):
        load_calibrator(path)


# ---------------------------------------------------------------------- registry


def test_alias_registration_keeps_the_first_id(registry_copy, tmp_path):
    class Aliased(Calibrator):
        def _fit_core(self, z_flat, y_flat, num_classes):
            pass

        def _map_logits(self, canonical):
            return canonical

        def _get_state(self):
            return {}

        def _set_state(self, state):
            pass

    register_calibrator("v06_canonical")(Aliased)
    register_calibrator("v06_alias")(Aliased)

    assert Aliased.calibrator_id == "v06_canonical"
    assert get_calibrator_class("v06_alias") is Aliased
    path = tmp_path / "alias.pt"
    Aliased(device="cpu").save(path)
    payload = torch.load(path, weights_only=True)
    assert payload["calibrator_id"] == "v06_canonical"
    # A file that stores the alias still resolves to the same class.
    payload["calibrator_id"] = "v06_alias"
    torch.save(payload, path)
    assert type(load_calibrator(path)) is Aliased


@pytest.mark.parametrize("bad_id", [None, 1, ""])
def test_registry_rejects_invalid_ids(registry_copy, bad_id):
    class Bad(Calibrator):
        def _fit_core(self, z_flat, y_flat, num_classes):
            pass

        def _map_logits(self, canonical):
            return canonical

        def _get_state(self):
            return {}

        def _set_state(self, state):
            pass

    with pytest.raises(ValueError, match="non-empty string"):
        register_calibrator(bad_id)(Bad)
    assert all(isinstance(i, str) and i for i in registered_ids())


def test_historical_registry_ids_are_stable():
    # Ids written by 0.1.0 must keep resolving for backward compatibility.
    assert {
        "argmax_preserving_matrix_scaling",
        "binary_isotonic_calibration",
        "class_conditional_matrix_scaling",
        "dirichlet_calibration",
        "ensemble_temperature_scaling",
        "matrix_scaling",
        "order_preserving_matrix_scaling",
        "temperature_scaling",
        "translation_invariant_matrix_scaling",
        "vector_scaling",
    } <= set(registered_ids())


# ------------------------------------------------------------ tensor conversion


def test_mean_human_response_matches_the_direct_definition():
    g = torch.Generator().manual_seed(4)
    a = torch.randint(-1, 4, (2, 3, 5, 6), generator=g)
    a[a == -1] = -100
    proportions, valid = mean_human_response(a, num_classes=4)
    present = a != -100
    counts = present.sum(dim=1)
    expected = torch.stack([((a == c) & present).sum(dim=1) for c in range(4)], dim=1).float()
    expected /= counts.clamp_min(1).unsqueeze(1)
    assert torch.equal(proportions, expected)
    assert torch.equal(valid, counts > 0)


def test_negative_stride_numpy_arrays_are_accepted():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    flipped = x[:, :, ::-1]
    assert torch.equal(to_tensor(flipped), torch.from_numpy(flipped.copy()))


def test_fit_and_transform_accept_flipped_numpy_inputs():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(2, 3, 4, 4, generator=g).numpy()
    labels = logits.argmax(1)
    flipped, flipped_labels = logits[:, :, ::-1], labels[:, ::-1]
    cal = TemperatureScaling(max_iter=2, device="cpu")
    out = cal.fit_transform(flipped, flipped_labels)
    torch.testing.assert_close(out, cal.transform(np.ascontiguousarray(flipped)))


def test_metrics_accept_flipped_numpy_inputs():
    g = torch.Generator().manual_seed(4)
    probs = torch.softmax(torch.randn(2, 3, 4, 4, generator=g), dim=1).numpy()
    labels = probs.argmax(1)
    flipped, flipped_labels = probs[:, :, ::-1], labels[:, ::-1]
    assert expected_calibration_error(flipped, flipped_labels) == expected_calibration_error(
        np.ascontiguousarray(flipped), np.ascontiguousarray(flipped_labels)
    )


@pytest.mark.parametrize("mask", [np.ones((2, 4, 4), bool), [True]])
def test_non_tensor_mask_raises_type_error(mask):
    with pytest.raises(TypeError, match="mask must be a torch.Tensor"):
        validate_predictions(torch.randn(2, 3, 4, 4), input_type="logits", mask=mask)


def test_validate_predictions_on_a_grad_tensor_does_not_warn():
    # The suite runs with warnings-as-errors; float() on a grad tensor warns.
    probs = torch.softmax(torch.randn(2, 3, 4, 4, requires_grad=True), dim=1)
    assert validate_predictions(probs, input_type="probs") == 3
    assert (
        validate_predictions(probs, input_type="probs", mask=torch.ones(2, 4, 4, dtype=torch.bool))
        == 3
    )


# -------------------------------------------------------------- stopping rules


def test_assigned_optimizer_spelling_matches_the_constructor():
    g = torch.Generator().manual_seed(3)
    z = torch.randn(2, 3, 3, 3, generator=g)
    y = z.argmax(1)
    # The constructor resolves "Adam" case-insensitively; assignment must too.
    TemperatureScaling(device="cpu", optimizer="Adam", patience=2).fit(
        z, y, val_predictions=z, val_targets=y
    )
    cal = TemperatureScaling(device="cpu")
    cal.optimizer = "Adam"
    cal.patience = 2
    cal.fit(z, y, val_predictions=z, val_targets=y)
    assert cal._stopping is not None and cal._stopping.patience == 2


def test_assigned_lbfgs_spelling_selects_lbfgs():
    g = torch.Generator().manual_seed(5)
    z = torch.randn(2, 3, 4, 4, generator=g)
    y = z.argmax(1)
    reference = TemperatureScaling(device="cpu", optimizer="lbfgs", max_iter=10).fit(z, y)
    cal = TemperatureScaling(device="cpu", optimizer="adam", lr=1.0, max_iter=10)
    cal.optimizer = "LBFGS"
    cal.fit(z, y)
    assert cal.temperature == reference.temperature


def test_bool_min_delta_is_rejected():
    with pytest.raises(ValueError, match="min_delta must be >= 0 and finite"):
        TemperatureScaling(device="cpu", patience=2, min_delta=True)
    assert TemperatureScaling(device="cpu", patience=2, min_delta=1).min_delta == 1.0
