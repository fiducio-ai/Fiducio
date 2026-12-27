"""Fiducio: model-agnostic post-hoc calibration for 2D/3D semantic segmentation.

Fiducio provides a consistent ``fit`` / ``transform`` API for post-hoc
calibrators that operate on the logits or probabilities of any segmentation
model. See https://fiducio-ai.github.io/Fiducio/ for documentation.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from . import plots
from .base import Calibrator, NotFittedError
from .calibrators import (
    CDC,
    CMS,
    CMSAP,
    CMSOP,
    DC,
    ETS,
    MS,
    TS,
    VS,
    ArgmaxPreservingMatrixScaling,
    BinaryIsotonicCalibration,
    ClassConditionalMatrixScaling,
    CMSap,
    CMSop,
    DirichletCalibration,
    EnsembleTemperatureScaling,
    MatrixScaling,
    MSc,
    OrderPreservingMatrixScaling,
    TemperatureScaling,
    TranslationInvariantMatrixScaling,
    VectorScaling,
)
from .diagnostics import BoundaryStats, ClassStats, FailureStats, ReliabilityReport, diagnose
from .metrics import (
    ReliabilityCurve,
    SegmentationAudit,
    average_calibration_error,
    ba_ece,
    boundary_aware_ece,
    boundary_mask,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    reliability_curve,
    segmentation_audit,
    unweighted_calibration_error,
)
from .persistence import load_calibrator, save_calibrator
from .registry import get_calibrator_class, registered_ids
from .sampling import VoxelSample, collect_voxel_sample
from .selection import ComparisonResult, ComparisonRow, compare_calibrators
from .utils import mean_human_response, two_channel_from_binary

try:
    __version__ = version("fiducio")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    # core
    "Calibrator",
    "NotFittedError",
    # calibrators
    "TemperatureScaling",
    "BinaryIsotonicCalibration",
    "EnsembleTemperatureScaling",
    "VectorScaling",
    "MatrixScaling",
    "TranslationInvariantMatrixScaling",
    "DirichletCalibration",
    "ClassConditionalMatrixScaling",
    "ArgmaxPreservingMatrixScaling",
    "OrderPreservingMatrixScaling",
    # aliases
    "TS",
    "ETS",
    "VS",
    "MS",
    "MSc",
    "DC",
    "CMS",
    "CMSAP",
    "CMSOP",
    # paper-shorthand aliases
    "CDC",
    "CMSap",
    "CMSop",
    # persistence & registry
    "save_calibrator",
    "load_calibrator",
    "registered_ids",
    "get_calibrator_class",
    # metrics
    "negative_log_likelihood",
    "expected_calibration_error",
    "unweighted_calibration_error",
    "average_calibration_error",
    "brier_score",
    "reliability_curve",
    "ReliabilityCurve",
    "boundary_mask",
    "boundary_aware_ece",
    "ba_ece",
    "segmentation_audit",
    "SegmentationAudit",
    # sampling & selection
    "collect_voxel_sample",
    "VoxelSample",
    "compare_calibrators",
    "ComparisonResult",
    "ComparisonRow",
    # diagnostics
    "diagnose",
    "ReliabilityReport",
    "BoundaryStats",
    "ClassStats",
    "FailureStats",
    # helpers
    "two_channel_from_binary",
    "mean_human_response",
    # plotting (optional, requires fiducio[plots])
    "plots",
]
