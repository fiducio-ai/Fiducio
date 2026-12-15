"""Extra 0.6.0 audit regressions for utils, temperature state and release scripts."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from fiducio import (
    EnsembleTemperatureScaling,
    MatrixScaling,
    TemperatureScaling,
    load_calibrator,
)
from fiducio.utils import validate_predictions
from fiducio.utils.tensors import validation_positions

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------- validation/dtype


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"lambda_reg": np.bool_(True)}, "not a bool"),
        ({"lambda_reg": "0.1"}, "must be a number"),
        ({"lr": np.bool_(True)}, "not a bool"),
        ({"lr": "0.1"}, "must be a number"),
    ],
)
def test_non_numeric_hyperparameters_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MatrixScaling(device="cpu", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patience": 2, "min_delta": "0.0"},
        {"patience": 2, "min_delta": np.bool_(True)},
        {"patience": 2, "lr_factor": "0.5"},
        {"patience": 2, "lr_factor": np.bool_(True)},
    ],
)
def test_strict_numeric_stopping_arguments(kwargs):
    with pytest.raises(ValueError):
        MatrixScaling(device="cpu", **kwargs)


def test_huge_integer_hyperparameter_raises_value_error():
    from fiducio.utils.tensors import positive_finite

    with pytest.raises(ValueError, match="must be finite"):
        MatrixScaling(device="cpu", lambda_reg=10**400)
    with pytest.raises(ValueError, match="must be finite"):
        positive_finite(10**400, "x")


@pytest.mark.parametrize("cls", [TemperatureScaling, EnsembleTemperatureScaling])
def test_bool_initial_temperature_is_rejected(cls):
    with pytest.raises(ValueError, match="not a bool"):
        cls(device="cpu", init_temperature=np.bool_(True))


@pytest.mark.parametrize("cls", [TemperatureScaling, EnsembleTemperatureScaling])
def test_unfitted_temperature_respects_the_documented_floor(cls):
    assert cls(device="cpu", init_temperature=1e-12).temperature >= 1e-6


@pytest.mark.parametrize("cls", [TemperatureScaling, EnsembleTemperatureScaling])
def test_saved_temperature_respects_the_documented_floor(tmp_path, cls):
    path = tmp_path / "temperature.pt"
    cls(device="cpu", init_temperature=1e-12).save(path)
    assert load_calibrator(path).temperature >= 1e-6


@pytest.mark.parametrize("input_type", ["scores", ["logits"], None])
def test_validate_predictions_rejects_unknown_input_type(input_type):
    with pytest.raises(ValueError, match="input_type"):
        validate_predictions(torch.randn(2, 2), input_type=input_type)


def test_validation_positions_hands_non_tensor_mask_to_validate_mask():
    predictions = torch.randn(2, 3, 4, 4)
    targets = torch.zeros(2, 4, 4, dtype=torch.long)
    positions = validation_positions(predictions, targets, [True], -100)
    with pytest.raises(TypeError, match="mask must be a torch.Tensor"):
        validate_predictions(predictions, input_type="logits", mask=positions)


# ---------------------------------------------------------- release script checks


DOCS_FILES = {
    "docs/paper/index.html": b"<html>paper</html>",
    "docs/paper/assets/page.js": b"console.log('ok')",
    "docs/paper/assets/page.css": b"body{}",
    "docs/paper/assets/fonts/OFL-Roboto.txt": b"OFL",
    "docs/paper/assets/fonts/OFL-RobotoMono.txt": b"OFL mono",
    "docs/assets/favicon.ico": b"icon",
    "docs/assets/fiducio-logo.png": b"logo",
    "docs/assets/fiducio-logo-white.png": b"logo white",
    "docs/stylesheets/extra.css": b"body{}",
}


def _digest(content: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip(
        "="
    )


def _write_dist(
    root: Path,
    *,
    sdist_extra: dict[str, bytes] | None = None,
    drop_record_entry: str | None = None,
    empty_digest_entry: str | None = None,
    omit_self_record: bool = False,
    wheel_paper: bool = False,
) -> Path:
    dist = root / "dist"
    dist.mkdir()
    package = {
        "fiducio/__init__.py": b"VERSION = '0.6.0'\n",
        "fiducio/py.typed": b"",
    }
    wheel_files = {
        **package,
        "fiducio-0.6.0.dist-info/licenses/LICENSE": b"Apache-2.0",
        "fiducio-0.6.0.dist-info/METADATA": b"Name: fiducio\n",
        "fiducio-0.6.0.dist-info/WHEEL": b"Wheel-Version: 1.0\n",
    }
    if wheel_paper:
        wheel_files["paper/index.html"] = b"<html>paper</html>"
    record_name = "fiducio-0.6.0.dist-info/RECORD"
    rows = []
    for name, content in wheel_files.items():
        digest = "" if name == empty_digest_entry else _digest(content)
        rows.append((name, digest, "" if not digest else str(len(content))))
    rows = [row for row in rows if row[0] != drop_record_entry]
    if not omit_self_record:
        rows.append((record_name, "", ""))
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    wheel_files[record_name] = buffer.getvalue().encode()

    with zipfile.ZipFile(dist / "fiducio-0.6.0-py3-none-any.whl", "w") as wheel:
        for name, content in wheel_files.items():
            wheel.writestr(name, content)

    sdist_files = {
        "PKG-INFO": b"Metadata-Version: 2.1\nName: fiducio\n",
        **DOCS_FILES,
        **{f"src/{name}": content for name, content in package.items()},
        **(sdist_extra or {}),
    }
    with tarfile.open(dist / "fiducio-0.6.0.tar.gz", "w:gz") as sdist:
        for name, content in sdist_files.items():
            info = tarfile.TarInfo(f"fiducio-0.6.0/{name}")
            info.size = len(content)
            sdist.addfile(info, io.BytesIO(content))
    return dist


@pytest.fixture
def dist_root(tmp_path, monkeypatch):
    for name, content in DOCS_FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_check_distribution_accepts_a_consistent_artifact_pair(dist_root):
    script = _load_script("check_distribution.py")
    script.check(_write_dist(dist_root))


def test_check_distribution_rejects_sdist_source_missing_from_wheel(dist_root):
    script = _load_script("check_distribution.py")
    dist = _write_dist(
        dist_root,
        sdist_extra={"src/fiducio/missing.py": b"x = 1\n"},
    )
    with pytest.raises(ValueError, match="source mismatch: fiducio/missing.py"):
        script.check(dist)


def test_check_distribution_rejects_wheel_file_missing_from_record(dist_root):
    script = _load_script("check_distribution.py")
    dist = _write_dist(
        dist_root,
        drop_record_entry="fiducio-0.6.0.dist-info/METADATA",
    )
    with pytest.raises(ValueError, match="wheel record is missing"):
        script.check(dist)


def test_check_distribution_rejects_record_entry_without_digest(dist_root):
    script = _load_script("check_distribution.py")
    dist = _write_dist(
        dist_root,
        empty_digest_entry="fiducio/__init__.py",
    )
    with pytest.raises(ValueError, match="missing a digest"):
        script.check(dist)


def test_check_distribution_rejects_top_level_paper_in_wheel(dist_root):
    script = _load_script("check_distribution.py")
    dist = _write_dist(dist_root, wheel_paper=True)
    with pytest.raises(ValueError, match="project page"):
        script.check(dist)


def test_check_distribution_rejects_record_without_itself(dist_root):
    script = _load_script("check_distribution.py")
    dist = _write_dist(dist_root, omit_self_record=True)
    with pytest.raises(ValueError, match="RECORD is missing its own entry"):
        script.check(dist)


def _write_site(root: Path, *, extra_asset: bool = False) -> tuple[Path, Path]:
    source = root / "docs" / "paper"
    site = root / "site"
    source.mkdir(parents=True)
    (site / "paper" / "assets").mkdir(parents=True)
    (site / "index.html").write_text("<html>docs</html>")
    html = (
        '<link rel="icon" href="../assets/favicon.ico">'
        '<a href="#top">top</a>'
        '<link rel="stylesheet" href="assets/page.css">'
    )
    css = 'url("fonts/a.woff2?v=1#iefix") url(#gradient)'
    (source / "index.html").write_text(html)
    (source / "assets" / "fonts").mkdir(parents=True)
    (source / "assets" / "page.css").write_text(css)
    (source / "assets" / "fonts" / "a.woff2").write_bytes(b"font")
    (site / "assets").mkdir()
    (site / "assets" / "favicon.ico").write_bytes(b"icon")
    (site / "paper" / "index.html").write_text(html)
    (site / "paper" / "assets" / "page.css").write_text(css)
    fonts = site / "paper" / "assets" / "fonts"
    fonts.mkdir()
    (fonts / "a.woff2").write_bytes(b"font")
    if extra_asset:
        (site / "paper" / "stale.txt").write_text("old")
    return source, site


def test_check_site_handles_query_and_fragment_references(tmp_path):
    script = _load_script("check_site.py")
    source, site = _write_site(tmp_path)
    script.check(source, site)


def test_check_site_rejects_root_relative_reference(tmp_path):
    script = _load_script("check_site.py")
    source, site = _write_site(tmp_path)
    page = site / "paper/index.html"
    html = page.read_text().replace("../assets/favicon.ico", "/assets/favicon.ico")
    page.write_text(html)
    (source / "index.html").write_text(html)
    with pytest.raises(ValueError, match="root-relative"):
        script.check(source, site)


def test_check_site_rejects_unexpected_built_paper_asset(tmp_path):
    script = _load_script("check_site.py")
    source, site = _write_site(tmp_path, extra_asset=True)
    with pytest.raises(ValueError, match="unexpected built paper asset"):
        script.check(source, site)


def test_check_release_rejects_non_string_ref():
    script = _load_script("check_release.py")
    with pytest.raises(ValueError, match="vX.Y.Z tag"):
        script.check(None)  # type: ignore[arg-type]
