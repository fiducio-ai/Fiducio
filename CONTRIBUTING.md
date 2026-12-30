# Contributing to Fiducio

Thanks for your interest in improving Fiducio! This document describes the
development setup and the conventions we follow.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) `0.12.3` or
newer, matching `tool.uv.required-version`; CI pins `0.12.3` for lock
reproducibility. The checkout defaults to Python 3.12; CI also checks 3.10, 3.11,
3.13 and 3.14.

```bash
git clone https://github.com/fiducio-ai/Fiducio.git
cd Fiducio
uv sync --locked --extra docs --group build
```

## Running the checks

```bash
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest
uv run --no-sync mkdocs build --strict
uv build --no-build-isolation
uv run --no-sync twine check dist/*
```

`uv sync` creates `.venv` and installs the project plus the default `dev` group,
here with documentation extras and locked build tools. `--locked` rejects an
out-of-date lockfile; `--no-sync` keeps later commands from changing that
environment.

The repository selects CPU PyTorch on Linux/Windows and PyPI PyTorch on macOS.
This is a development and CI choice, not a restriction on the installed library:
wheel metadata still requires only `torch>=2.10`, so GPU applications can install
Fiducio alongside their own compatible PyTorch build.

Commit `uv.lock` whenever dependencies change. Run `uv lock` after editing
dependency declarations, or `uv lock --upgrade-package PACKAGE` for a deliberate
update, then sync and repeat the checks. Do not hand-edit the lockfile. The lock
records compatible versions per Python and platform, not a single set of versions
for every environment.

These checks should pass before opening a pull request. New behaviour needs
tests, and public API changes should be reflected in `docs/` and `CHANGELOG.md`.

## Performance benchmarks

`benchmarks/perf/` holds [pytest-codspeed](https://codspeed.io/docs/reference/pytest-codspeed)
benchmarks of calibrator fit/transform, the calibration and boundary-aware
metrics, `segmentation_audit` and `diagnose`. The `CodSpeed` workflow runs them
in CPU simulation on every pull request and on `main`, and
[CodSpeed](https://app.codspeed.io/fiducio-ai/Fiducio) reports changes on the
pull request. To run them locally:

```bash
uv sync --locked --group bench
uv run --no-sync pytest benchmarks/perf --codspeed
```

Without the [`codspeed` CLI](https://codspeed.io/docs/cli) this only times the
benchmarks on your machine; `codspeed run -m simulation -- uv run --no-sync pytest
benchmarks/perf --codspeed` gives the same measurement as CI. The comparison harness
in `benchmarks/` (`run.py`) is separate and measures Fiducio against other libraries.

## Adding a calibrator

Calibrators subclass `fiducio.Calibrator` (or a shared helper base) and must:

1. implement the calibration math on flattened `(N, C)` tensors so the same code
   works for 2D, 3D and general n-D inputs;
2. register a **stable** `calibrator_id` via
   `from fiducio.registry import register_calibrator` and
   `@register_calibrator(...)` so that `save` / `load_calibrator` round-trips
   work;
3. implement `get_config`, `_get_state` and `_set_state` for persistence;
4. ship type annotations and NumPy-style docstrings;
5. come with tests covering 2D/3D, logits/probabilities, masks, `ignore_index`,
   save/load and any invariants the calibrator claims (e.g. argmax preservation).

## Conventions

- Public API is fully type-annotated; `py.typed` ships with the package.
- No `print` statements in library code — use the `logging` module.
- Keep heavy or domain-specific dependencies optional and imported lazily.
- Tensor layout is channel-first with the class axis at dimension 1:
  `(B, C, *spatial)` for predictions and `(B, *spatial)` for labels.

## Code of conduct

Be respectful and constructive. We follow the spirit of the
[Contributor Covenant](https://www.contributor-covenant.org/).

Release procedure: [docs/releasing.md](docs/releasing.md).
