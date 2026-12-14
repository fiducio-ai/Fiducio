"""Matrix scaling calibrators (full and translation-invariant)."""

from __future__ import annotations

from ..registry import register_calibrator
from ._affine import _AffineCalibrator


@register_calibrator("matrix_scaling")
class MatrixScaling(_AffineCalibrator):
    """Matrix scaling: ``softmax(W z + b)`` with a full ``C x C`` matrix.

    Optional off-diagonal / bias L2 regularisation (ODIR) penalizes class mixing
    and bias. Diagonal entries are not directly penalized.

    Parameters
    ----------
    optimizer:
        ``"adam"`` (default) or ``"lbfgs"``.
    lr:
        Learning rate. Defaults to ``0.1`` (Adam) or ``1.0`` (L-BFGS).
    max_iter:
        Maximum optimizer iterations. Defaults to ``200`` (Adam) or ``100``
        (L-BFGS).
    lambda_reg:
        L2 penalty on the off-diagonal entries of ``W`` (ODIR).
    mu_reg:
        L2 penalty on the bias vector (ODIR).
    patience, min_delta, lr_patience, lr_factor:
        Optional validation-based early stopping (Adam only), see
        :class:`fiducio.Calibrator`. ``fit`` then requires ``val_predictions``
        and ``val_targets``.
    input_type, ignore_index, device:
        See :class:`fiducio.Calibrator`.

    References
    ----------
    Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML;
    Kull et al. (2019) for off-diagonal/intercept regularisation.
    """

    _mode = "matrix"
    _input_space = "logits"


@register_calibrator("translation_invariant_matrix_scaling")
class TranslationInvariantMatrixScaling(_AffineCalibrator):
    """Constrained matrix scaling that is invariant to logit translations.

    The matrix ``W`` is constrained so that every row has the same learned sum. Because
    ``softmax`` ignores constant shifts of its input, this makes the calibrated
    probabilities invariant to adding the same constant to every input logit
    (``g(z + c·1) = g(z)``); ``decision_function`` logits move by a common
    per-voxel constant. The learned common row sum only produces that constant
    shift, so it does not change the probabilities. The first ``C-1`` columns and
    the common row sum are optimized, with the final column reconstructed.
    Initialization is the identity and regularization uses the reconstructed
    matrix, matching the research MSc parameterization.

    Parameters are identical to :class:`MatrixScaling`.
    """

    _mode = "matrix_ti"
    _input_space = "logits"
