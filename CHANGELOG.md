# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **CodSpeed benchmarks**: `benchmarks/perf/` measures calibrator fit/transform,
  calibration and boundary-aware metrics, `segmentation_audit` and `diagnose` with
  pytest-codspeed (`bench` dependency group); the `CodSpeed` workflow runs them on
  pull requests and `main`.

### Fixed

- **Strict `ignore_index` validation**: calibrators, metrics, `diagnose`,
  `compare_calibrators`, `collect_voxel_sample`, `boundary_mask` and
  `mean_human_response` now reject booleans, non-integers and values outside
  the int64 range with `TypeError`/`ValueError` instead of coercing or raising
  a low-level `OverflowError`.
- **Strict `independent_experts` validation**: CDC/CMSap/CMSop require a real
  `bool` at construction and when loading checkpoints; malformed saved configs
  now raise `ValueError` instead of leaking a tensor truth-value `RuntimeError`.
- **`diagnose` argument/model validation**: seed range is validated even with
  bootstrap disabled (`n_boot=0`), complex model outputs raise `TypeError`
  instead of a warning-and-cast, and a non-iterable loader raises a clear
  `ValueError`.
- **`two_channel_from_binary(..., input_type="probs")`**: validates finite
  probabilities in `[0, 1]`.
- **Unhashable `input_type`**: calibrator construction and validation raise
  `ValueError` rather than `TypeError`.
- **Refit state cleanup**: `_commit_candidate` clears stale instance
  attributes and `__slots__` values deleted during fitting.
- **Isotonic bin-mean bounds**: `BinaryIsotonicCalibration` bounds each fitted
  bin's mean score by its bin extremes so float64 prefix-sum rounding cannot
  drift past `[0, 1]` and produce an unloadable checkpoint.
- **CMSap inference-mode cache safety**: `_ClassConditionalBase._competitor_indices`
  disables inference mode when populating its cache, preventing a cold-cache
  `transform()` under `torch.inference_mode()` from breaking subsequent fits.
- **Persistence state checks & extreme `init_temperature`**: `save_calibrator`
  validates built-in calibrator state before creating directories or writing
  files, and `TemperatureScaling` / `EnsembleTemperatureScaling` cap the
  initial stored temperature at `float32.max` so unfitted checkpoints with very
  large `init_temperature` reload cleanly.
- **Strict preservation-flag validation**: `compare_calibrators` requires
  `bool` / `numpy.bool_` for `require_argmax_preserving` and
  `require_order_preserving` instead of silently coercing non-booleans.
- **`diagnose` threshold normalization & buffer-only devices**: `diagnose`
  normalizes `dice_failure_threshold` and `min_class_fraction` to Python
  `float` (keeping `to_dict()` JSON-serializable for `np.float32`/`Fraction`)
  and resolves `device=None` from model buffers when a module has no parameters.
- **`two_channel_from_binary(..., input_type="probs")`**: validates finiteness
  and `[0, 1]` range before downcasting `float64` inputs to `float32`.

### Docs

- **Benchmark refreshed on Fiducio 0.8.1**: reran every benchmark axis at
  source commit `2120816` (commit and logical CPU count are now recorded in
  every CSV) on the pinned competitor versions, with CPU timings on Ryzen
  Threadripper PRO 5945WX (24 logical CPUs; 12 torch threads on calibration,
  downstream and robustness, 4 on scaling) and GPU timings on RTX A4500, updated
  the committed CSVs, figures and `docs/benchmark.md`, and removed the stale
  Fiducio 0.4.0 timing caveat. Temperature scaling now matches netcal's 1M-voxel
  fit time on CPU (0.48 s against 0.49 s), handles saturated logits in the
  robustness axis, and fits 1M voxels on GPU in 0.04 s against 5.44 s for
  torch-uncertainty TS, at the cost of 228.9 MB peak VRAM against 71.0 MB (and
  126.5 MB for Fiducio 0.4.0).
- **Benchmark report and figures**: the tradeoff scatter labels every method
  with collision-aware placement and a library legend; the report prints
  logical CPUs, per-axis torch thread counts and the source commit, derives
  scaling prose and figure alt text from the CSVs (including partial failures
  and single-size runs), conditions the dirichletcal memory comparison on
  successful rows, states the GPU temperature-scaling VRAM tradeoff, and
  sanitizes local paths in tracebacks. Tests cover the report edge cases, point
  labels and path cleanup.

## [0.8.1] - 2026-12-28

### Fixed

- **SegFormer Colab quickstart split**: replaced the 12-image random 6/3/3 split
  (which could leave semantic groups in only one split and let `MS` overfit the
  calibration class priors) with a class-coverage-stratified split over 48
  images, voxel-count reporting per group, and a guard that restricts
  `compare_calibrators` to argmax-preserving candidates if a split still misses a
  group (for example with the tiny fallback dataset).

## [0.8.0] - 2026-12-27

### Added

- **Segmentation evaluation toolkit** (`boundary_mask`, `boundary_aware_ece` /
  `ba_ece`, `segmentation_audit`, `SegmentationAudit`): pure-PyTorch 2D/3D
  morphological boundary extraction (`full` or `axial` connectivity, configurable
  `dilation`, strict valid-neighbor exclusion of masked/`ignore_index` voxels,
  and soft-target support), boundary-aware ECE (default `n_bins=15`,
  `boundary_source="targets" | "union"`, `reduction="voxel" | "case"`), and
  before/after DSC delta and flip-rate auditing with `.summary()` and
  JSON-serializable `.to_dict()`.
- **Per-case metric aggregation**: keyword-only `reduction="voxel" | "case"` on
  `expected_calibration_error`, `unweighted_calibration_error` /
  `average_calibration_error`, `negative_log_likelihood`, and `brier_score`.
- **Bounded 3D streaming sampling and fitting** (`collect_voxel_sample`,
  `VoxelSample`, `Calibrator.fit_loader`): streams batches from a `(model, loader)`
  under `torch.no_grad()` without changing `model.training`, retaining at most
  `max_voxels` valid voxels on CPU in `float32` via exact online
  priority-reservoir sampling (`"uniform"` or class-`"stratified"` water-filling).
  Renormalizes half-precision (`float16`/`bfloat16`) probabilities and soft
  targets on cast to `float32`, works cleanly inside `torch.inference_mode()`,
  and supports optional `val_loader` early stopping.
- **Turnkey calibrator selection** (`compare_calibrators`, `ComparisonResult`,
  `ComparisonRow`): fits a default or custom suite on a calibration split,
  evaluates `NLL`, `ECE`, `ACE`, `Brier`, `BA-ECE`, `Dice`, `ΔDice`, `flip_rate`,
  and `fit_seconds` on a held-out validation split, supports
  `require_argmax_preserving` / `require_order_preserving` filtering, and
  provides `.summary()`, `.to_dict()`, and optional `.plot()`.
- **Ecosystem guides, Colab notebook, and example**: added `docs/guides/nnunet.md`
  (nnU-Net v2 `--save_probabilities` workflow), `docs/guides/monai.md`
  (`ApplyFiducioCalibratord` transform + streaming `fit_loader`),
  `notebooks/quickstart_segformer_colab.ipynb` (pretrained SegFormer quickstart),
  and `examples/compare_and_audit.py`.

### Changed

- `TemperatureScaling` now defaults to `optimizer=None`, resolving to `"lbfgs"`
  (evaluated in `float64` with strict interior clamping inside
  `[-30, 85]` and overflow guarding) when early stopping is unset, and
  automatically resolving to `"adam"` when `patience` or `lr_patience` is passed
  without an explicit `optimizer`. Explicit `optimizer="lbfgs"` with early
  stopping continues to raise `ValueError`.
- `Calibrator.fit` and `Calibrator.fit_loader` validate hyperparameters on a
  deepcopy candidate so failed fits never mutate `self`.
- `MANIFEST.in` now includes `notebooks/*.ipynb` in the source distribution
  (excluded from the runtime wheel).

### Docs

- Refreshed `README.md`, `docs/index.md`, `docs/calibrators.md`,
  `docs/concepts.md`, `docs/multi_rater.md`, `docs/examples.md`,
  `docs/api/metrics.md`, `mkdocs.yml`, and `benchmarks/run.py` /
  `docs/benchmark.md` to document the v0.8.0 APIs, add the `diagnose()` hook and
  feature comparison table, add Colab/PyPI/TMLR badges, and align staleness
  notes for the recorded 0.4.0 benchmark timings.

### CI

- Added `examples/compare_and_audit.py` to the wheel-tests example loop in
  `.github/workflows/validate.yml`.

## [0.7.0] - 2026-12-27

### Changed

- `device=None` (the default) now resolves to CPU instead of auto-selecting
  CUDA, so CPU inputs stay on CPU and return CPU outputs even on a GPU host.
  Pass `device="cuda"` explicitly to run on a GPU.
- Temperature scaling (and the temperature stage of ensemble temperature
  scaling) now parameterises the temperature exponentially
  (`T = 1e-6 + exp(raw)`) with Adam betas `(0.9, 0.9)`, so extreme temperatures
  on noisy labels are reached within the default iteration budget while the
  documented `1e-6` floor is preserved.

### Fixed

- `min_delta` and `lr_factor` passed to a gradient-fitted calibrator's
  constructor are validated and kept even when `patience`/`lr_patience` are
  unset, and are included in `get_config()` / saved checkpoints.
- Hyperparameters mutated after construction are validated at the start of
  `fit`, `get_config` and `save_calibrator`; invalid values such as
  `max_iter=0`, `lr<0`, negative regularization or isotonic `n_bins=0` raise a
  clear `ValueError` without writing an unloadable checkpoint.

### Performance

- Class-conditional calibrators (`CMSAP`, `CMSOP`) cache competitor indices,
  use analytic affine/regularization terms with vectorized regularization, skip
  the regularizer entirely when `lambda_reg == mu_reg == 0`, and route rows in
  stable class groups without per-class GPU syncs. On an RTX A4500 at
  `C=150, N=10,000, max_iter=5`, `CMSAP` fit drops from 21.95 s to 0.44 s and
  `transform` from 995 ms to 20.5 ms; `CMSOP` fit drops from 2.58 s to 0.42 s
  and `transform` from 33.9 ms to 26.9 ms.

### CI

- Added a scheduled/manual CUDA workflow (`.github/workflows/cuda.yml`) for a
  self-hosted GPU runner, running the full test suite including CUDA tests,
  default-device checks, and CPU/GPU probability parity.

## [0.6.1] - 2026-12-15

### Fixed

- Corrupt or hand-edited calibrator checkpoints are rejected with clear errors: tampered affine `row_sum` values, missing state fields, nested non-finite plain values (including sets, complex values, mapping keys and nested tensors), and huge integers no longer crash or load silently.
- Invalid optimizer names assigned after construction are rejected before `fit()`/`save()`, and `minimize()` no longer silently falls back to Adam.
- `diagnose` reliability report bin edges use the fixed float32 grid under any global default dtype; boundary-bin documentation matches the actual bins.
- Numeric hyperparameter validation covers `lr`, `min_delta` and `lr_factor`, and temperatures reloaded from checkpoints respect the documented `1e-6` floor.
- `validate_predictions` rejects unhashable or unknown `input_type` values with `ValueError`.
- Benchmark report handles all-failed or empty scaling results without crashing or printing stale performance claims.
- Release scripts reject RECORD omissions, non-portable root-relative paper links, stale built assets, and non-string refs.

## [0.6.0] - 2026-12-14

### Added

- `save_calibrator` and `load_calibrator` accept `bytes` paths in addition to `str` and `Path`.
- Registered third-party calibrators can persist plain Python values (numbers, strings) in their saved state.
- `diagnose` accepts a model and a `DataLoader` (`diagnose(model, loader, ...)`) and
  accumulates per-image statistics, so the dataset is streamed instead of
  materialised. Batches are `(inputs, labels)` or `(inputs, labels, mask)`, run under
  `no_grad` with `model.training` unchanged and moved to `device`.
- `diagnose` accepts soft class-distribution targets (MHR). Top-1/routed/class ECE,
  NLL and Brier follow the existing soft-target metrics; hard-label Dice and failure
  statistics are reported as undefined (NaN).
- `ReliabilityReport.boundary` (`BoundaryStats`): mass, confidence-accuracy gap and
  exact ECE contribution of the first and last uniform confidence bins.
- Per-class 95% bootstrap intervals over images: `ClassStats.class_ece_ci`,
  `routed_ece_ci`, `dice_ci`, shown in `summary()` and `to_dict()`.
- Benchmark axes for downstream segmentation metrics (Fiducio only: per-class ECE,
  class volume bias, Dice and argmax change) and for robustness (saturated
  probabilities, tiny N, a class absent from calibration, float32 vs float64).
  The committed benchmark results are regenerated on Fiducio 0.4.0.
- `benchmarks/run.py scaling --device cuda` runs the torch adapters on the GPU,
  synchronises each timed call and records peak VRAM; the committed RTX 3090 run
  is published as a separate GPU table in `docs/benchmark.md`.

### Changed

- Saving an unregistered `Calibrator` subclass now raises a clear error instead of writing the parent's registry id and reloading silently as the parent class.
- Registering a class under a second calibrator id adds an alias; the first id remains canonical and is the one written to files.
- Inference (`transform`, `predict_proba`, `decision_function`) processes large inputs in chunks. Results agree to floating-point rounding rather than bit-for-bit; a single very large image is still mapped whole, and `BinaryIsotonicCalibration` always maps its input whole.
- `ReliabilityReport` gains a required `boundary` field after `saturated_fraction`; callers that build reports positionally must pass it.

### Fixed

- Calibrator parameters are created in float32 explicitly, so `torch.set_default_dtype(torch.float64)` no longer crashes matrix/class-conditional fits or makes vector scaling return float64 probabilities.
- `fit()` now works inside `torch.no_grad()` and `torch.inference_mode()` blocks, and is bit-identical to a normal fit.
- Loading a corrupt or truncated calibrator file always raises a clear `ValueError` instead of leaking `KeyError`, `struct.error` or `UnicodeDecodeError`.
- `save_calibrator`/`load_calibrator` report empty or directory paths clearly; trailing separators are normalized.
- NumPy arrays with negative strides (`np.flip`, reversed slices) are accepted by `fit`, `transform` and the metrics.
- `validate_predictions` no longer warns on tensors that require grad; a non-tensor `mask` raises a clear `TypeError`.
- Post-construction `optimizer="Adam"` honours `patience`/`lr_patience` like the constructor, and boolean `min_delta` values are rejected. Optimizer names are case-insensitive for both Adam and L-BFGS.
- `diagnose` rejects a non-integer or < 1 `n_bins` with a clear error.
- Routed per-class ECE intervals are NaN until at least two images carry the class; one image routed across several confidence bins used to produce a zero-width "95% CI".
- Empty `DataLoader` batches no longer decide whether targets are hard or soft.
- `ReliabilityReport` instances compare by value with `==`/`!=` instead of raising on their tensors.
- Reliability bin edges use a fixed float32 grid, so ECE/ACE and `diagnose` no longer change with `torch.set_default_dtype`.
- Third-party calibrators whose saved state is created during `fit` now reload, and plain `None` state values round-trip.
- Benchmark: `--sizes` values that are not multiples of 5,000 measure exactly that many voxels, and results record the measured count; figure titles use the actual seed/thread counts; macOS peak memory is converted correctly.
- Benchmark page: the vector-scaling bias is unregularised by default; rare-class volume-bias/Dice wording and robustness failure notes match the committed results.

### Performance

- Inference (`transform`/`predict_proba`/`decision_function`) is chunked: on a `(8, 19, 256, 256)` batch, peak memory drops by 28–51% and CPU time by 19–43%. The finite-output check costs one per-voxel reduction instead of a full boolean copy, and masked output is filled in place.
- `mean_human_response` peak memory drops from 289 MB to 75 MB (~3.9x) for 100 classes over 320k voxels.
- Calibration metrics with soft targets and a mask no longer copy the full `(B, C, *spatial)` distribution: about 300 MB less per 512×512×32 image with 8 classes (~5.4 GB at 512³ with 10 classes).
- `diagnose` soft-target class balance no longer builds a per-image `(N, C)` copy (measured 922 MB -> 815 MB on the stress case) and accumulates in float64.

### Docs

- Benchmark page states what is and is not measured, records versions with the results, names where Fiducio loses (slower fits than netcal, weaker temperature scaling under class bias, small rare-class Dice loss), and documents the competitor failure modes.
- Landing page gains a calibrator comparison table, install/quickstart and the reliability before/after figure.
- Guides and snippets re-verified against the current API; docstrings now state the 1e-6 temperature floor, the probability-vs-logit meaning of MSc invariance, and the 1e-12 `safe_log` floor.

## [0.4.0] - 2026-11-03

### Added

- `examples/tutorial_oxford_pets.py` and a tutorial page: train a small U-Net on the
  public Oxford-IIIT Pet dataset, calibrate on a held-out split and report metrics on
  a separate test split. `--smoke` runs offline on synthetic data and is covered in CI.
  The tutorial prints a `diagnose` report of the model on the calibration split first.
- `fiducio.diagnose` and `ReliabilityReport`: a pre-calibration reliability report on a
  calibration set (class balance, global calibration with bootstrap intervals over
  images, per-class and routed calibration as point estimates, Dice failures by image
  and class, factual warnings), with a text summary, a 2x2 figure and `to_dict()`.
- A benchmark page and harness (`benchmarks/`) comparing Fiducio with netcal,
  torch-uncertainty and dirichletcal on synthetic voxels: calibration metrics
  cross-checked against netcal and scikit-learn, fit time and peak memory, and
  committed results with generated figures.

### Fixed

- `diagnose` validates `n_boot`, `n_worst`, `min_images`, `min_class_fraction`
  and `min_class_voxels`, and warns when `background_class` leaves no class in
  the per-image Dice.
- `validate_predictions` accepts integer probability tensors instead of raising
  a raw `torch.finfo` `TypeError`; `integer_targets` rejects `uint64` labels
  beyond the `int64` range instead of wrapping them; `validate_targets` rejects
  fractional or non-finite hard labels when called directly.

### Documentation

- Explain that the PyTorch ≥ 2.10 floor is a security requirement (`torch.load`
  CVE fixes) rather than a compatibility limit.

## [0.3.1] - 2026-10-27

### Fixed

- Saving a calibrator now preserves `patience` / `lr_patience` assigned after
  construction, even when no subsequent `fit` has refreshed the stopping rule.
  `get_config` validates and normalizes the current stopping settings, as `fit`
  does, before serializing them.

### Documentation

- Add held-out reliability-diagram images and examples for top-1 confidence and
  class-specific MHR calibration, with a guide to reading the diagrams.
- Clarify input layouts, masks, calibrator guarantees and validation-based
  isotonic bin selection throughout the quickstart and guides.

## [0.3.0] - 2026-10-27

### Added

- Soft class-distribution targets, including mean human responses (MHR), for all
  nine parametric calibrators and their held-out validation paths.
- `mean_human_response` returns class proportions and an annotated-voxel mask,
  excluding missing votes without a one-hot tensor per rater.
- `BinaryIsotonicCalibration`: binary equal-mass binning, weighted PAVA, linear
  interpolation, exact 0/1 outputs and validated persistence in format 1.
- Soft-target NLL/Brier/reliability and optional `class_index` on reliability,
  ECE/ACE (including the existing alias) and plots.
- Multi-rater guide and synthetic example, with TwinTrack MIDL 2026 attribution
  and separate MHR-ECE and mean-rater-ECE conventions.

### Fixed

- Numerical overflow in calibrated logits now raises an explicit error at valid
  voxels instead of silently returning NaN probabilities.
- Brier accumulates direct squared residuals in float64 to retain errors near
  perfect predictions without cancellation.
- Metrics no longer suggest `input_type='logits'` when probabilities fall outside
  `[0, 1]`: the argument does not exist on metrics, which always take
  probabilities. The message now points at `torch.softmax(logits, dim=1)`.
- `patience` / `lr_patience` assigned after construction (rather than passed to
  the constructor) are now honoured by `fit`, instead of being silently ignored.
- `lr=True` is rejected as a hyperparameter instead of being read as `1.0`;
  `patience` / `lr_patience` now accept numpy integers, like `max_iter`.
- `load_calibrator` raises a clear `ValueError` for a directory instead of a raw
  `IsADirectoryError`.

### Documentation

- `installation.md` documents the CPU-only two-step install and the ~5 GB that a
  bare `pip install fiducio` pulls in when PyTorch is absent.
- `examples.md` states that the example scripts ship with the repository, not the
  wheel.
- The `ETS` decision-preservation entry is qualified: exact in arithmetic, subject
  to float32 rounding when the mixture collapses towards uniform.

### Notes

- Binary isotonic calibration may change the segmentation at threshold 0.5;
  it does not preserve the original class decision.
- ECE against mean human responses is not the mean per-rater ECE. Keep the
  individual annotations when reporting the latter.

## [0.2.0] - 2026-10-04

### Added

- `unweighted_calibration_error`, the precise name of `average_calibration_error`
  (kept as an alias): the unweighted mean over non-empty uniform bins, not the
  adaptive ACE of other work.
- `validate_predictions` takes an optional `mask=`.
- Python 3.13 and 3.14 are declared and tested in CI, and the wheel is also
  tested on macOS and Windows.

### Changed

- With a `mask`, prediction values are only validated at valid positions:
  masked-out padding may hold anything (including NaN) and `transform` outputs 0
  there (`apply_mask_to_probabilities` fills rather than multiplies). Positions
  excluded only through `ignore_index` are still validated.
- The sum-to-1 tolerance for probabilities is widened to twice the machine
  epsilon for float16/bfloat16 inputs, so half-precision softmax outputs are
  accepted. Validation runs on the input dtype and calibrators still compute in
  float32; float64 predictions beyond the float32 range are rejected.
- Metrics no longer downcast float64 inputs to float32, and NLL and Brier
  accumulate in float64; values can differ from 0.1.1 by about 1e-6.
- Metrics and validation reduce over the class axis before selecting valid
  voxels. On large volumes, peak extra memory drops by about 2–3× without a mask
  (NLL 1.9×, ECE 2.4×, Brier 3.2× in our measurements) and by 1.1–2.5× with one.

### Fixed

- ETS stage 2 starts next to the temperature-scaled distribution
  (`w = [0.998, 0.001, 0.001]`). The 0.1.1 start (`softmax([1, 0, 0])`) could
  return a map worse than the uncalibrated model after short fits; a one-hot
  start would freeze the weights, since their gradient scales with the weights.
  Stage 2 runs in float64 on the true-class probabilities only, so L-BFGS does
  not stall on some platforms and the stage needs C times less memory. The
  objective is unchanged and, at default budgets, so are the fitted weights.
  The start is within −log(0.998) ≈ 2e-3 nats of the stage-1 fit, so short fits
  are no longer materially worse than the uncalibrated model (≤1e-4 nats in our
  tests); this is not a guarantee. When the optimum is far from temperature
  scaling, very short fits (`max_iter` ≲ 20) converge more slowly than in 0.1.1.
- `load_calibrator`:
  - casts parameters saved in float64 to float32 instead of failing at
    transform time;
  - raises `ValueError` for unreadable/corrupt files, unknown calibrator ids and
    sparse saved tensors;
  - raises `TypeError` for a `map_location` that is not a device, and a clear
    `RuntimeError` for a CUDA `map_location` when CUDA is unavailable.
- `save_calibrator` writes to a unique temporary file, syncs it and replaces the
  target, so a failed save leaves an existing file intact and concurrent saves
  to the same path do not collide.
- `max_iter=200.0` is rejected with "max_iter must be an integer".
- `n_bins` and `max_iter` accept numpy integers.
- Order-preserving matrix scaling sorts stably, so tied classes are ranked the
  same way on every device.
- The examples' synthetic data is now actually over-confident (it was
  under-confident, so temperature scaling sharpened it).

## [0.1.1] - 2026-09-21

Patch release. The public API (classes, functions and signatures) is unchanged.
Some invalid inputs that 0.1.0 accepted silently now raise `ValueError`.

### Changed

- **Minimum PyTorch is now 2.10** (was 2.0). Python support is unchanged (3.10–3.12).
- `ReliabilityCurve` statistics are float64 and `bin_counts` is int64, all on
  the predictions' device (previously float32 on CPU). ECE/ACE are still Python floats,
  the bin convention is unchanged, and metrics without valid voxels still return NaN.

### Fixed

- Adam fitting now records each loss against the state it was computed on, and
  treats the initial state as a candidate. It restores the true best state. `min_delta`
  now only drives the early-stopping patience counter.
- ECE/ACE accumulate in float64 with int64 counts, so they no longer drift on large
  voxel populations. Labels and masks are moved to the predictions' device.
- Stricter validation:
  - masks in `transform` and in the metrics must have the exact expected shape
    (no implicit broadcasting);
  - label layouts must be exact;
  - labels must be finite integers (integral floats are still accepted);
  - probabilities must be finite, within [0, 1] and sum to 1 (tolerance 1e-3).
- `fit` detaches model outputs from autograd and is transactional: a failed refit
  leaves the previously fitted state untouched.
- The inverse softplus used to initialise TS, ETS and class-conditional parameters
  is now numerically stable. Non-finite or out-of-range hyperparameters are rejected.
  Fits that produce a non-finite loss or non-finite parameters raise instead of
  returning a broken calibrator.

### Security

- `load_calibrator` always uses `torch.load(..., weights_only=True)` and never falls
  back to unrestricted unpickling. It validates the format version, calibrator id,
  configuration, class count, parameter shapes and finiteness, and rejects unknown
  versions and inconsistent files. Files written by the published 0.1.0 wheel
  (fitted and unfitted), and legacy full-matrix MSc checkpoints, still load; the
  tests check this against real 0.1.0 files.
- The PyTorch floor excludes versions affected by CVE-2025-32434 and CVE-2026-24747.
- Release hardening:
  - publishing requires a `vX.Y.Z` tag that matches the package version and
    points to a commit on `main`;
  - the tested wheel/sdist pair is the one uploaded, via Trusted Publishing with attestations;
  - workflow actions are pinned by commit SHA;
  - OIDC permissions are limited to the deploy jobs.

### Documentation and packaging

- Project page at <https://fiducio-ai.github.io/Fiducio/paper/>, linked from the
  README, the documentation and the PyPI metadata ("Project page"). Its assets and
  font licenses ship in the sdist, not in the wheel.
- The quickstart and the reliability-diagram example evaluate on data held out
  from fitting.
- CI runs:
  - the full suite and the examples against the installed wheel, including one
    run with PyTorch 2.10;
  - a rebuild of the documentation and the wheel from the sdist.
- Release procedure and required repository settings: `docs/releasing.md`.

## [0.1.0] - 2026-09-21

First public beta release. It accompanies the paper *Rethinking Post-Hoc
Calibration in Semantic Segmentation* (Transactions on Machine Learning Research).

### Added

- Model-agnostic `Calibrator` API with a consistent
  `fit` / `transform` / `predict_proba` / `fit_transform` / `decision_function` /
  `save` interface and a top-level `load_calibrator` loader. `transform` and
  `decision_function` run under `torch.no_grad()`.
- Support for 2D `(B, C, H, W)`, 3D `(B, C, D, H, W)` and general
  `(B, C, *spatial)` inputs, with logits **or** probabilities, masks and
  `ignore_index`.
- Calibrators, with the paper's shorthand as aliases:
  - `TemperatureScaling` (`TS`), `EnsembleTemperatureScaling` (`ETS`),
    `VectorScaling` (`VS`), `MatrixScaling` (`MS`), `DirichletCalibration` (`DC`);
  - `TranslationInvariantMatrixScaling` (`MSc`): optimizes `C-1` free columns and
    a common row sum, reconstructs the last column and regularizes the
    reconstructed matrix;
  - `ClassConditionalMatrixScaling` (`CMS`, `CDC`), `ArgmaxPreservingMatrixScaling`
    (`CMSAP`, `CMSap`) and `OrderPreservingMatrixScaling` (`CMSOP`, `CMSop`):
    one affine map per uncalibrated top class. All experts are optimized
    **jointly** by default (one optimizer, one cross-entropy loss over every
    voxel, regularization averaged across experts in the common logit space, as
    in the paper); `independent_experts=True` fits each expert in its own loop.
- Configurable optimizer on every calibrator: `optimizer="adam"` (default) or
  `optimizer="lbfgs"`, with per-optimizer `lr` / `max_iter` defaults; a
  non-positive `max_iter` is rejected.
- Validation-based early stopping (`patience`, `min_delta`, `lr_patience`,
  `lr_factor`; Adam only) with `fit(..., val_predictions=, val_targets=,
  val_mask=)`: the iterate with the best validation NLL is kept, and the
  learning rate can decay on plateaus.
- Calibration metrics: negative log-likelihood, expected calibration error
  (ECE), average calibration error (ACE, unweighted over non-empty bins),
  multiclass Brier score and `reliability_curve` / `ReliabilityCurve`.
- Optional plotting: `fiducio.plots.reliability_diagram` (matplotlib,
  lazy-imported, `[plots]` extra; `metric="ece"|"ace"|None`).
- Helpers: `two_channel_from_binary` (single-channel sigmoid → two channels) and
  `get_calibrator_class` (build a calibrator from its registered id).
- Registry-backed persistence (`save` / `load_calibrator`) that loads on CPU by
  default, accepts `map_location`, avoids importing arbitrary module paths, and
  warns on a major-version mismatch.
- Synthetic numerical references for MS, MSc, CDC, CMSap and CMSop against the
  research implementation, an ensemble-pooling example and a paper
  implementation guide (`reproducibility/`).
- Documentation (MkDocs Material), runnable CPU examples, a README with a
  reliability figure (`examples/readme_figure.py`), locked uv development
  environments and a CI matrix for Python 3.10, 3.11 and 3.12.

[Unreleased]: https://github.com/fiducio-ai/Fiducio/compare/v0.8.1...HEAD
[0.8.1]: https://github.com/fiducio-ai/Fiducio/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/fiducio-ai/Fiducio/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.4.0...v0.6.0
[0.4.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/fiducio-ai/Fiducio/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/fiducio-ai/Fiducio/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/fiducio-ai/Fiducio/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/fiducio-ai/Fiducio/releases/tag/v0.1.0
