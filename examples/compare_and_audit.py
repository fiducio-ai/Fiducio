"""Compare calibrators and audit a segmentation model's calibration.

This example runs the v0.8.0 workflow on a tiny CPU-only 2D segmenter and
synthetic data, with no downloads:

1. stream a reliability report from the calibration loader with :func:`diagnose`;
2. fit :class:`TemperatureScaling` with ``fit_loader`` and check its default
   L-BFGS optimizer;
3. compare a suite of calibrators on disjoint calibration and validation
   loaders with :func:`compare_calibrators`;
4. audit the selected calibrator on a disjoint test loader with
   :func:`segmentation_audit` (Dice, ECE, BA-ECE and argmax flip rate);
5. report case-averaged BA-ECE and ECE on the test split.

Run with::

    python examples/compare_and_audit.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from fiducio import (
    CMSap,
    CMSop,
    MatrixScaling,
    MSc,
    TemperatureScaling,
    VectorScaling,
    boundary_aware_ece,
    compare_calibrators,
    diagnose,
    expected_calibration_error,
    segmentation_audit,
)

CLASS_NAMES = ["background", "fg", "edge"]


class TinySegmenter(nn.Module):
    """A minimal 2D segmentation network with over-confident logits."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, num_classes, kernel_size=1),
        )
        self.logit_scale = 4.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) * self.logit_scale  # (B, C, H, W) logits


def make_loader(n: int, *, seed: int) -> DataLoader:
    """Return a disjoint synthetic loader with background, foreground and edge labels."""
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(n, 1, 16, 16, generator=g)
    smooth = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)
    labels = (smooth[:, 0] > 0.0).long()
    gradient = (smooth[:, 0, :, 1:] - smooth[:, 0, :, :-1]).abs()
    edge = torch.zeros_like(labels, dtype=torch.bool)
    edge[:, :, 1:] = gradient > 0.25
    labels[edge] = 2
    return DataLoader(TensorDataset(images, labels), batch_size=8)


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack model logits ``(B, C, H, W)`` and labels ``(B, H, W)`` over a loader."""
    model.eval()
    logit_batches, label_batches = [], []
    for images, labels in loader:
        logit_batches.append(model(images))
        label_batches.append(labels)
    return torch.cat(logit_batches), torch.cat(label_batches)


def main() -> None:
    torch.manual_seed(0)
    model = TinySegmenter(num_classes=3).eval()

    # Separate seeds create strictly disjoint calibration, validation and test sets.
    cal_loader = make_loader(24, seed=1)
    val_loader = make_loader(24, seed=2)
    test_loader = make_loader(24, seed=3)

    report = diagnose(model, cal_loader, class_names=CLASS_NAMES, background_class=0)
    print(report)

    ts = TemperatureScaling().fit_loader(
        model,
        cal_loader,
        max_voxels=8000,
        strategy="stratified",
        seed=0,
    )
    assert ts.optimizer == "lbfgs"
    print(f"\nTemperatureScaling: optimizer={ts.optimizer!r}, T={ts.temperature:.4f}")

    cal_logits, cal_labels = collect_logits(model, cal_loader)
    val_logits, val_labels = collect_logits(model, val_loader)
    test_logits, test_labels = collect_logits(model, test_loader)

    # Keep the class-conditional fits short so the example stays under a few seconds.
    candidates = {
        "TS": TemperatureScaling(),
        "VS": VectorScaling(),
        "MS": MatrixScaling(lambda_reg=1e-2),
        "MSc": MSc(lambda_reg=1e-2),
        "CMSap": CMSap(max_iter=100, patience=10, lr_patience=5),
        "CMSop": CMSop(max_iter=100, patience=10, lr_patience=5),
    }
    comparison = compare_calibrators(
        cal_logits,
        cal_labels,
        val_predictions=val_logits,
        val_targets=val_labels,
        calibrators=candidates,
        background_class=0,
    )
    print("\n" + comparison.summary())

    raw_test_probs = F.softmax(test_logits, dim=1)
    cal_test_probs = comparison.best.transform(test_logits)
    audit = segmentation_audit(
        raw_test_probs,
        cal_test_probs,
        test_labels,
        background_class=0,
        class_names=CLASS_NAMES,
    )
    print("\n" + audit.summary())
    print(f"Selected on validation: {comparison.best_name}; test flip rate: {audit.flip_rate:.2%}")

    ba_ece = boundary_aware_ece(cal_test_probs, test_labels, reduction="case")
    ece = expected_calibration_error(cal_test_probs, test_labels, reduction="case")
    print(f"Case-averaged test metrics: BA-ECE={ba_ece:.4f}, ECE={ece:.4f}")


if __name__ == "__main__":
    main()
