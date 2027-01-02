"""Saving and loading calibrators via a controlled registry.

The on-disk format is a single :func:`torch.save` payload containing:

* ``format`` / ``format_version`` – format identification;
* ``fiducio_version`` – the Fiducio version that wrote the file;
* ``calibrator_id`` – a stable id resolved through the controlled registry;
* ``config`` – constructor keyword arguments (no device);
* ``num_classes`` / ``fitted`` – fit-time metadata;
* ``state`` – learned parameters as tensors / plain Python types.

Loading never imports an arbitrary module path stored in the file: the
``calibrator_id`` is looked up in :mod:`fiducio.registry`. By default the payload
is read with ``weights_only=True`` and onto CPU.
"""

from __future__ import annotations

import math
import numbers
import os
import uuid
from typing import TYPE_CHECKING, Any

import torch

from .registry import get_calibrator_class
from .utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .base import Calibrator

FORMAT_NAME = "fiducio-calibrator"
FORMAT_VERSION = 1

PathLike = str | bytes | os.PathLike[str] | os.PathLike[bytes]
MapLocation = str | torch.device

_logger = get_logger(__name__)


def _has_non_finite_plain(value: Any) -> bool:
    if isinstance(value, numbers.Integral):
        return False
    if isinstance(value, numbers.Real):
        try:
            return not math.isfinite(float(value))
        except OverflowError:
            return False
    if isinstance(value, numbers.Complex):
        try:
            return not (math.isfinite(value.real) and math.isfinite(value.imag))
        except (OverflowError, TypeError):
            return True
    if torch.is_tensor(value):
        if value.layout != torch.strided:
            return True
        try:
            return not bool(torch.isfinite(value).all())
        except (RuntimeError, TypeError):
            return True
    if isinstance(value, dict):
        return any(_has_non_finite_plain(k) or _has_non_finite_plain(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_has_non_finite_plain(item) for item in value)
    return False


def _validate_state(
    calibrator: Any, state: dict[str, Any], classes: int | None, fitted: bool
) -> None:
    """Validate built-in parameter layouts, including legacy full-matrix MSc."""
    cid = calibrator.calibrator_id
    expected: dict[str, tuple[int, ...]] = {}
    if cid in {"temperature_scaling", "ensemble_temperature_scaling"}:
        expected["temperature"] = ()
        if cid == "ensemble_temperature_scaling":
            expected["weights"] = (3,)
    elif classes is not None:
        if cid in {
            "vector_scaling",
            "matrix_scaling",
            "dirichlet_calibration",
            "translation_invariant_matrix_scaling",
        }:
            shape = (classes,) if cid == "vector_scaling" else (classes, classes)
            if cid == "translation_invariant_matrix_scaling" and state.get("row_sum") is not None:
                shape = (classes, classes - 1)
                expected["row_sum"] = ()
            expected.update(weight=shape, bias=(classes,))
        elif cid in {
            "class_conditional_matrix_scaling",
            "argmax_preserving_matrix_scaling",
            "order_preserving_matrix_scaling",
        }:
            k = classes if cid == "class_conditional_matrix_scaling" else classes - 1
            expected.update(raw_b=(classes, k, k), raw_mu=(classes, k))
    builtin = type(calibrator).__module__.startswith("fiducio.")
    try:
        template: dict[str, Any] | None = calibrator._get_state()
    except Exception:  # third-party state may only exist after fit
        template = None
    if template is not None:
        if set(state) - set(template):
            raise ValueError("unexpected saved state fields")
        for key in template:
            # row_sum was absent in pre-release MSc checkpoints.
            if key not in state and not (
                key == "row_sum" and cid == "translation_invariant_matrix_scaling"
            ):
                raise ValueError(f"missing saved parameter {key}")
    for name, value in state.items():
        if value is None:
            if name in expected or (fitted and builtin and name != "row_sum"):
                raise ValueError(f"missing saved parameter {name}")
            continue
        if name == "row_sum" and cid in {
            "vector_scaling",
            "matrix_scaling",
            "dirichlet_calibration",
        }:
            raise ValueError("unexpected saved parameter row_sum")
        if (
            name not in expected
            and not fitted
            and builtin
            and template is not None
            and template.get(name) is None
        ):
            raise ValueError(f"unexpected parameter {name} on an unfitted calibrator")
        if not torch.is_tensor(value):
            # Plain Python values are part of the format; only the built-in
            # layouts (and tensor-valued subclass defaults) must stay tensors.
            if _has_non_finite_plain(value):
                raise ValueError(f"saved parameter {name} must be finite")
            if name in expected or (template is not None and torch.is_tensor(template.get(name))):
                raise ValueError(f"saved parameter {name} must be a finite floating tensor")
            continue
        if (
            value.layout != torch.strided
            or not value.is_floating_point()
            or not torch.isfinite(value.to(torch.float32)).all()
        ):
            raise ValueError(f"saved parameter {name} must be a finite floating tensor")
        if name in expected and tuple(value.shape) != expected[name]:
            raise ValueError(f"invalid shape for saved parameter {name}")
        if name == "temperature" and value <= 0:
            raise ValueError("saved temperature must be positive")
        if name == "weights" and (
            (value < 0).any()
            or not torch.isclose(value.sum(), value.new_tensor(1.0), atol=1e-6, rtol=0)
        ):
            raise ValueError("saved mixture weights must be a probability distribution")
    if cid == "binary_isotonic_calibration" and fitted:
        x, y = state["x"], state["y"]
        if (
            not torch.is_tensor(x)
            or not torch.is_tensor(y)
            or classes != 2
            or x.ndim != 1
            or y.shape != x.shape
            or x.numel() == 0
            or x.dtype != torch.float64
            or y.dtype != torch.float64
            or (x < 0).any()
            or (x > 1).any()
            or (y < 0).any()
            or (y > 1).any()
            or (x[1:] <= x[:-1]).any()
            or (y[1:] < y[:-1]).any()
        ):
            raise ValueError("invalid saved isotonic coordinates or monotonicity")


def _major(version_str: str) -> int | None:
    try:
        return int(version_str.split(".")[0])
    except ValueError:
        return None


def _fiducio_version() -> str:
    from importlib.metadata import version

    try:
        return version("fiducio")
    except Exception:  # pragma: no cover - source checkout or unreadable metadata
        return "0.0.0+unknown"


def _to_cpu(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def save_calibrator(calibrator: Calibrator, path: PathLike) -> None:
    """Serialize ``calibrator`` to ``path``.

    Parameters
    ----------
    calibrator:
        A fitted (or at least constructed) :class:`fiducio.Calibrator` whose
        exact class is registered with :func:`fiducio.registry.register_calibrator`.
    path:
        Destination file. The ``.pt`` extension is conventional.
    """
    calibrator_id = getattr(calibrator, "calibrator_id", "")
    try:
        registered = get_calibrator_class(calibrator_id) if calibrator_id else None
    except KeyError:
        registered = None
    if registered is not type(calibrator):
        raise ValueError(
            f"{type(calibrator).__name__} is not registered as a fiducio calibrator; "
            "decorate it with register_calibrator() to make it saveable"
        )
    path = os.path.normpath(os.fsdecode(os.fspath(path)))
    if os.path.isdir(path):
        raise ValueError(f"calibrator path is a directory: {path}")
    config = calibrator.get_config()
    state = _to_cpu(calibrator._get_state())
    if type(calibrator).__module__.startswith("fiducio."):
        _validate_state(calibrator, state, calibrator.num_classes, calibrator.is_fitted)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    payload: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "fiducio_version": _fiducio_version(),
        "calibrator_id": calibrator_id,
        "config": config,
        "num_classes": calibrator.num_classes,
        "fitted": calibrator.is_fitted,
        "state": state,
    }
    # A unique, exclusively created name keeps concurrent saves from colliding.
    tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "xb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def load_calibrator(
    path: PathLike,
    map_location: MapLocation | None = "cpu",
) -> Calibrator:
    """Load a calibrator previously written by :func:`save_calibrator`.

    Parameters
    ----------
    path:
        File to load.
    map_location:
        Device for the loaded tensors and the reconstructed calibrator. Defaults
        to ``"cpu"``; the device saved on the original calibrator is **not**
        forced. Pass ``"cuda"`` to load onto a GPU.

    Notes
    -----
    The payload is read exclusively with ``weights_only=True``, which restricts
    deserialization to tensors and basic Python types. Only load files you trust.
    """
    path = os.path.normpath(os.fsdecode(os.fspath(path)))
    if not os.path.exists(path):
        raise FileNotFoundError(f"calibrator file not found: {path}")
    if not os.path.isfile(path):
        raise ValueError(f"calibrator path is not a file: {path}")

    location: MapLocation = "cpu" if map_location is None else map_location
    if not isinstance(location, (str, torch.device)):
        raise TypeError("map_location must be a device string or torch.device")
    try:
        device = torch.device(location)
    except RuntimeError as exc:
        raise ValueError(
            f"map_location must name a supported device ('cpu' or 'cuda'); got {location!r}"
        ) from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "map_location must be 'cpu' or 'cuda' (optionally with an index); "
            f"got {str(location)!r}"
        )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"map_location={location!r} but CUDA is not available")
    try:
        payload = torch.load(os.fspath(path), map_location=location, weights_only=True)
    except (OSError, TypeError):
        raise
    except Exception as exc:  # torch raises a zoo of types on corrupt archives
        raise ValueError(f"could not read Fiducio calibrator file: {path}") from exc

    if not isinstance(payload, dict) or payload.get("format") != FORMAT_NAME:
        raise ValueError(f"{path} is not a Fiducio calibrator file")

    if (
        type(payload.get("format_version")) is not int
        or payload["format_version"] != FORMAT_VERSION
    ):
        raise ValueError("unsupported or missing Fiducio format_version")
    required = {"fiducio_version", "calibrator_id", "config", "num_classes", "fitted", "state"}
    if not required <= payload.keys():
        raise ValueError("missing required Fiducio payload fields")
    if not isinstance(payload["calibrator_id"], str) or not isinstance(
        payload["fiducio_version"], str
    ):
        raise ValueError("invalid calibrator id or package version")
    if not isinstance(payload["config"], dict) or not isinstance(payload["state"], dict):
        raise ValueError("config and state must be dictionaries")
    fitted, classes = payload["fitted"], payload["num_classes"]
    if type(fitted) is not bool or (fitted and (type(classes) is not int or classes < 2)):
        raise ValueError("invalid fitted status or number of classes")
    if not fitted and classes is not None:
        raise ValueError("an unfitted calibrator must have num_classes=None")

    saved_version = payload["fiducio_version"]
    current_version = _fiducio_version()
    saved_major, current_major = _major(saved_version), _major(current_version)
    if saved_major is not None and current_major is not None and saved_major != current_major:
        _logger.warning(
            "calibrator was saved with fiducio %s but the installed version is %s; "
            "loading may not be fully compatible",
            saved_version,
            current_version,
        )

    calibrator_id = payload["calibrator_id"]
    try:
        cls = get_calibrator_class(calibrator_id)
    except KeyError as exc:
        raise ValueError(f"unsupported calibrator id {calibrator_id!r}") from exc

    config = payload["config"]
    if "device" in config:
        raise ValueError("saved config must not override map_location")
    try:
        calibrator = cls(device=device, **config)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid saved calibrator configuration: {exc}") from exc
    _validate_state(calibrator, payload["state"], classes, fitted)
    calibrator._num_classes = classes
    try:
        calibrator._set_state(payload["state"])
    except Exception as exc:
        raise ValueError(f"invalid saved calibrator state: {exc}") from exc
    calibrator._fitted = fitted
    return calibrator
