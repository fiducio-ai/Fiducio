# Benchmark

Compares Fiducio's calibrators with netcal, torch-uncertainty and dirichletcal on
synthetic voxel logits, and measures fit time and peak memory. The committed
results are rendered on the [benchmark page](../docs/benchmark.md). The harness is
not part of the package: neither the wheel nor the sdist includes `benchmarks/`.

## Requirements and install

Python 3.12 or 3.13: dirichletcal needs at least 3.12, torch-uncertainty less
than 3.14. Install the competitors into a virtual environment:

```bash
cd benchmarks
python3.12 -m venv .venv-bench
. .venv-bench/bin/activate
pip install -r requirements.txt
```

Run the commands from `benchmarks/`: `requirements.txt` installs the repository
with `-e ..`, which pip resolves relative to the working directory. It pins the
competitor versions, scikit-learn, pandas and matplotlib, plus the CPU torch
build the committed timings used, and uses the PyTorch CPU index, so the install
stays CPU-only. `torch-uncertainty[cpu]` supplies the torchvision and lightning
imports its top-level package needs; they are not base dependencies. On macOS,
drop the `+cpu` pins (`torch` and `torchvision`) and use the PyPI builds; they
are the only platform-specific pins. Reinstall the editable package
(`pip install -e ..`) before a run: the version written to the CSVs is the
install-time metadata, which does not follow source edits.

## Commands

| command | what it does |
|---|---|
| `python run.py calibration` | fits every method on 20 synthetic cases per split, 10 seeds by default, and writes metrics to `results/calibration.csv` |
| `python run.py scaling` | measures median fit and transform time and peak RSS from 100 000 to 1 000 000 voxels, one process per (method, N), and writes `results/scaling.csv` |
| `python run.py downstream` | Fiducio only (identity as reference) on the `bias` and `rare` scenarios, 10 seeds, and writes per-class ECE, class volume bias, Dice and argmax change to `results/downstream.csv` |
| `python run.py robustness` | runs the saturated, tiny-N, absent-class and float32/float64 cases for every applicable method, 10 seeds, and writes `ok` / `timeout` / `oom` / `error` to `results/robustness.csv` |
| `python run.py report` | renders `../docs/benchmark.md` and regenerates the figures in `../docs/assets/benchmark/` |

`python run.py child` is internal: `scaling` spawns one per row so that memory
and time are isolated. Use `--seeds`, `--sizes`, `--reps`, `--threads`,
`--timeout`, `--device` and `--out` to shorten a run; `downstream` also takes
`--cases` and `robustness` takes `--methods`. The defaults reproduce the
committed results on an idle machine with the pinned versions. `robustness`
bounds each fit-and-transform with an in-process SIGALRM deadline rather than a
fresh process.

`scaling --device cuda` runs the torch adapters (Fiducio and torch-uncertainty) on
the GPU, synchronises before and after each timed call, and records peak VRAM next
to peak RSS. netcal and dirichletcal are numpy/JAX and stay on the host CPU, so a
CUDA run only makes the two torch libraries comparable to themselves: a GPU row is
not comparable with a CPU row from a different device. Install a CUDA build of torch
(and matching torchvision) after the requirements install above, replacing its CPU
wheels. For example: `pip install --force-reinstall torch==2.15.0 torchvision==0.29.2
--index-url https://download.pytorch.org/whl/cu132`.

On the 12-core (24 logical CPU) machine used for the committed run, the five CPU
commands take about 15–20 minutes; the CUDA scaling command adds about 3–4 minutes.

## Outputs

- `results/calibration.csv` — one row per scenario, class count, seed and method.
  It records the scenario, `C`, seed, calibration split size, rare-class
  prevalence, CPU model, logical CPU count, torch thread count, torch version,
  source commit (`git_sha`), method, library, dtype, library version, fit time,
  NLL/ECE/ACE/Brier/last-class ECE, the independent cross-check scores, argmax
  agreement and the sanitized traceback if a method failed.
- `results/scaling.csv` — one row per method and voxel count, with library
  version, repetitions, hardware (including logical CPU count and source
  commit), `device` (`cpu` or `cuda`), `status` (`ok`, `timeout`, `oom`,
  `error`), median fit and transform times, peak RSS and, for torch rows on a
  CUDA run, peak VRAM. `n` is the number of voxels actually measured (the
  `--sizes` value, exact at any size); fit seconds cover `fit` only, after a
  warm-up fit, with the process start and imports outside the timer.
- `results/scaling-gpu.csv` — the same rows for the committed RTX A4500 run
  (`scaling --device cuda`). `report` adds it as a separate GPU table when the
  file is present; its CPU rows are not comparable with the CPU table.
- `results/downstream.csv` — one row per scenario, seed and Fiducio method, with
  per-class ECE, per-class volume bias (predicted share minus label share),
  Dice and the share of changed argmax voxels. The report pairs Dice against
  identity to obtain Δ Dice.
- `results/robustness.csv` — one row per case, seed and method, always present,
  with `status` (`ok`, `timeout`, `oom`, `error`), NLL/ECE when successful and
  the sanitized traceback when not. Tracebacks replace local environment,
  Python, repository and home paths with `<env>`, `<python>`, `<repo>` and `~`.
- `docs/benchmark.md` — the generated page. It is committed, so a run that
  changes the CSVs shows up as a diff; edit `run.py` (including `FEATURES`), not
  the page.
- `docs/assets/benchmark/*.png` — light and dark figures, regenerated by
  `report`.

The cross-check recomputes NLL with `sklearn.metrics.log_loss` and ECE with
netcal on the same probabilities. It validates `fiducio.metrics`, not the
calibrators, so the page reports the maximum absolute difference over all
successful rows.

## Tests

```bash
python -m pytest benchmarks/tests
```

Run from the repository root. The oracle-temperature test needs only Fiducio;
each competitor test calls `importorskip` and is skipped when that library is not
installed. CI runs the suite with every competitor installed on Python 3.12.

## Limitations

Interpretation caveats (synthetic data, one metric implementation, paired
intervals, default optimiser budgets) are on the generated page. Harness-specific
limitations:

- Robustness cases are small and in-process. A SIGALRM deadline marks a slow fit
  as `timeout`; `oom` is caught from `MemoryError` / `torch.OutOfMemoryError`.
  The scaling axis isolates each row in a subprocess and reads its peak RSS; a
  row killed by the OS (exit signal 9) is recorded as `oom`, and a subprocess
  that passes `--timeout` as `timeout`.
  The saturated case scales the logits so `softmax` underflows to exact 0/1; the
  float32/float64 case is about input dtype; the `netcal TS (raw dtype)` variant
  exposes netcal's float32 pitfall, which the main adapter masks by casting to
  float64.
- CPU by default. Timings depend on the recorded hardware and thread count; peak
  RSS includes the interpreter and imported libraries (in MiB on Linux and
  macOS), and fit/transform times exclude imports and the warm-up. With
  `--device cuda`, timings are synchronised and peak VRAM is recorded for the
  torch adapters; netcal and dirichletcal stay on the CPU, so only the torch
  libraries are compared on equal footing.
- One process per scaling row: rows cannot share state, which makes memory and
  timeout results meaningful at the cost of process startup outside the measured
  window.
- Versions are pinned: results, cross-check deltas and timings are tied to them.
- Competitor inputs are adapted: netcal and dirichletcal receive `softmax(z)` in
  float64 and flattened `(N, C)`; flattening in the adapters is not proof that
  the library cannot accept spatial tensors.
