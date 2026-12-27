# API: Metrics & helpers

The metrics take probabilities of shape `(B, C, *spatial)` and integer labels of
shape `(B, *spatial)`, or floating class distributions with the same shape as
the probabilities. `mask` selects valid voxels for either target kind;
`ignore_index` applies to hard labels. See [multi-rater calibration](../multi_rater.md).

::: fiducio.negative_log_likelihood

::: fiducio.expected_calibration_error

::: fiducio.unweighted_calibration_error

!!! note "Alias"
    `average_calibration_error` is a backwards-compatible alias of
    `unweighted_calibration_error` — the same function, not a separate
    estimator.

::: fiducio.brier_score

::: fiducio.reliability_curve

::: fiducio.ReliabilityCurve

## Segmentation evaluation

Boundary-aware calibration and before/after segmentation auditing for 2D
`(B, C, H, W)` and 3D `(B, C, D, H, W)` predictions.

::: fiducio.boundary_mask

::: fiducio.boundary_aware_ece

!!! note "Alias"
    `ba_ece` is an alias of `boundary_aware_ece` — the same function.

::: fiducio.segmentation_audit

::: fiducio.SegmentationAudit

## Calibrator selection

::: fiducio.compare_calibrators

::: fiducio.ComparisonResult

::: fiducio.ComparisonRow

## Streaming sampling

::: fiducio.collect_voxel_sample

::: fiducio.VoxelSample

## Diagnostics

See [reliability diagnostics](../diagnostics.md).

::: fiducio.diagnose

::: fiducio.ReliabilityReport

## Helpers

::: fiducio.mean_human_response

::: fiducio.two_channel_from_binary
