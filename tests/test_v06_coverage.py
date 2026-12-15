"""v0.6.0 independent coverage tests: contracts and branches missed by the main suite.

Each test targets user-visible behaviour: inputs the API must accept or reject,
errors a user actually sees, and safety of loading tampered files.
"""

from __future__ import annotations

import pytest
import torch

from conftest import make_calibrator, synthetic_logits
from fiducio import (
    Calibrator,
    TemperatureScaling,
    brier_score,
    load_calibrator,
    negative_log_likelihood,
    save_calibrator,
)

# ------------------------------------------------------------------- input dtype


def test_integer_logit_inputs_match_float_inputs():
    # Integer prediction tensors are a degenerate but legal input; they must be
    # cast and give the same result as their float32 equivalents.
    z = torch.tensor([[4, 1], [1, 4], [3, 2], [2, 3]])
    y = torch.tensor([0, 1, 0, 1])
    int_cal = TemperatureScaling(device="cpu", max_iter=50).fit(z, y)
    float_cal = TemperatureScaling(device="cpu", max_iter=50).fit(z.float(), y)
    assert torch.allclose(int_cal.transform(z), float_cal.transform(z.float()), atol=1e-6)


def test_metrics_accept_integer_probabilities():
    p = torch.tensor([[1, 0], [0, 1]])
    y = torch.tensor([0, 1])
    assert brier_score(p, y) == 0.0
    assert negative_log_likelihood(p, y) == 0.0


# ------------------------------------------------------------------ optimizer safety


def test_fit_reports_nonfinite_optimizer_parameters():
    # lr=1e308 is a finite, valid learning rate; the first Adam step overflows
    # float32. The fit must fail loudly and leave the calibrator unchanged.
    z = torch.tensor([[3.0, 0.5], [0.5, 3.0], [2.5, 1.0], [1.0, 2.5]])
    y = torch.tensor([0, 1, 0, 1])
    cal = TemperatureScaling(device="cpu", lr=1e308, max_iter=4)
    with pytest.raises(ValueError, match="non-finite"):
        cal.fit(z, y)
    assert not cal.is_fitted
    assert cal.temperature == 1.0  # transactional: previous state preserved


def test_nonfinite_validation_monitor_is_reported():
    from fiducio.calibrators._optim import minimize
    from fiducio.utils.stopping import StoppingRule

    # A finite training loss with a non-finite monitored validation loss must
    # abort with a clear error, not poison the bookkeeping.
    x = torch.tensor(1.0, requires_grad=True)
    with pytest.raises(ValueError, match="non-finite"):
        minimize(
            "adam",
            [x],
            lambda: x.square(),
            lr=0.1,
            max_iter=2,
            val_fn=lambda: x * float("inf"),
            stopping=StoppingRule(patience=2),
        )


def test_fit_rejects_invalid_assigned_optimizer_before_changing_state(tmp_path):
    z = torch.tensor([[3.0, 0.5], [0.5, 3.0], [2.5, 1.0], [1.0, 2.5]])
    y = torch.tensor([0, 1, 0, 1])
    cal = TemperatureScaling(device="cpu", max_iter=5)
    cal.optimizer = "bogus"
    with pytest.raises(ValueError, match="optimizer must be one of"):
        cal.fit(z, y)
    assert not cal.is_fitted
    assert cal.temperature == 1.0
    with pytest.raises(ValueError, match="optimizer must be one of"):
        cal.save(tmp_path / "invalid.pt")
    assert not (tmp_path / "invalid.pt").exists()


def test_fit_rejects_invalid_assigned_optimizer_preserving_fitted_state():
    z = torch.tensor([[3.0, 0.5], [0.5, 3.0], [2.5, 1.0], [1.0, 2.5]])
    y = torch.tensor([0, 1, 0, 1])
    cal = TemperatureScaling(device="cpu", max_iter=5).fit(z, y)
    before = cal.temperature
    cal.optimizer = "rmsprop"
    with pytest.raises(ValueError, match="optimizer must be one of"):
        cal.fit(z, y)
    assert cal.is_fitted
    assert cal.temperature == before


def test_minimize_rejects_unknown_optimizer():
    from fiducio.calibrators._optim import minimize

    x = torch.tensor(1.0, requires_grad=True)
    with pytest.raises(ValueError, match="optimizer must be one of"):
        minimize("bogus", [x], lambda: x.square(), lr=0.1, max_iter=2)


# --------------------------------------------------------------------- persistence


def test_save_rejects_unregistered_calibrator(tmp_path):
    class _Stub(Calibrator):
        def _fit_core(self, z_flat, y_flat, num_classes) -> None:
            pass

        def _map_logits(self, canonical):
            return canonical

        def _get_state(self):
            return {}

        def _set_state(self, state) -> None:
            pass

    with pytest.raises(ValueError, match="not registered"):
        save_calibrator(_Stub(device="cpu"), tmp_path / "stub.pt")


def _tamper(tmp_path, kind) -> str:
    """Save a real calibrator, apply the tampering for ``kind``, return the path."""
    path = tmp_path / "tampered.pt"
    z, y = synthetic_logits((2, 3, 4, 4), seed=90)
    if kind == "unfitted_state_param":
        cal = make_calibrator("vector_scaling")  # unfitted
    elif kind in {
        "zero_temperature",
        "missing_required_field",
        "non_string_id",
        "config_not_dict",
        "unfitted_with_classes",
        "plain_tensor_param",
    }:
        cal = make_calibrator("temperature_scaling", max_iter=20).fit(z, y)
    elif kind == "bad_mixture_weights":
        cal = make_calibrator("ensemble_temperature_scaling", max_iter=20).fit(z, y)
    else:
        cal = make_calibrator("matrix_scaling", max_iter=20).fit(z, y)
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    if kind == "extra_state":
        payload["state"]["extra"] = torch.tensor(1.0)
    elif kind == "zero_temperature":
        payload["state"]["temperature"] = torch.tensor(0.0)
    elif kind == "plain_tensor_param":
        payload["state"]["temperature"] = 1.0
    elif kind == "bad_mixture_weights":
        payload["state"]["weights"] = torch.tensor([2.0, 0.0, 0.0])
    elif kind == "missing_required_field":
        del payload["num_classes"]
    elif kind == "non_string_id":
        payload["calibrator_id"] = 123
    elif kind == "config_not_dict":
        payload["config"] = []
    elif kind == "unfitted_with_classes":
        payload["fitted"] = False
        payload["num_classes"] = 3
    elif kind == "invalid_config_kwarg":
        payload["config"]["input_type"] = "logprobs"
    elif kind == "unfitted_state_param":
        payload["state"]["weight"] = torch.ones(3)
    torch.save(payload, path)
    return str(path)


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("extra_state", "unexpected saved state fields"),
        ("zero_temperature", "saved temperature must be positive"),
        ("plain_tensor_param", "finite floating tensor"),
        ("bad_mixture_weights", "probability distribution"),
        ("missing_required_field", "missing required Fiducio payload fields"),
        ("non_string_id", "invalid calibrator id or package version"),
        ("config_not_dict", "config and state must be dictionaries"),
        ("unfitted_with_classes", "unfitted calibrator must have num_classes=None"),
        ("invalid_config_kwarg", "invalid saved calibrator configuration"),
        ("unfitted_state_param", "unexpected parameter"),
    ],
)
def test_load_rejects_tampered_payload(tmp_path, kind, match):
    with pytest.raises(ValueError, match=match):
        load_calibrator(_tamper(tmp_path, kind))


def test_load_tolerates_unparseable_saved_version(tmp_path):
    # A saved version without a numeric major (e.g. a dev build) must not block
    # loading; the compatibility warning simply cannot be computed.
    z, y = synthetic_logits((2, 3, 4, 4), seed=91)
    cal = make_calibrator("temperature_scaling", max_iter=20).fit(z, y)
    path = tmp_path / "version.pt"
    cal.save(path)
    payload = torch.load(path, weights_only=True)
    payload["fiducio_version"] = "alpha"
    torch.save(payload, path)
    loaded = load_calibrator(str(path))
    assert torch.allclose(cal.transform(z), loaded.transform(z), atol=1e-6)


# ------------------------------------------------------------------ logging helpers


def test_get_logger_names_under_fiducio():
    from fiducio.utils import get_logger

    assert get_logger(None).name == "fiducio"
    assert get_logger("fiducio").name == "fiducio"
    assert get_logger("persistence").name == "fiducio.persistence"
    assert get_logger("fiducio.persistence").name == "fiducio.persistence"
