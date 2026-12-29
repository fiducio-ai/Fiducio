"""Shared inputs for the CodSpeed benchmarks.

Inputs are synthetic, seeded 3D segmentation volumes: labels are drawn from
``softmax(z)`` and the model sees over-confident, biased logits ``2.5 * z + bias``,
the case every calibrator is designed for. Sizes are small enough for CPU
simulation and large enough that the tensor work, not Python overhead, dominates.
"""

from __future__ import annotations

import pytest
import torch

# One intra-op thread keeps the measured work identical from run to run.
torch.set_num_threads(1)

NUM_CLASSES = 4


def make_volume(
    shape: tuple[int, ...], num_classes: int = NUM_CLASSES, *, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(logits (B, C, *spatial), labels (B, *spatial))``."""
    g = torch.Generator().manual_seed(seed)
    batch, *spatial = shape
    z = torch.randn(batch, num_classes, *spatial, generator=g) * 1.5
    flat = z.movedim(1, -1).reshape(-1, num_classes)
    labels = torch.multinomial(flat.softmax(1), 1, generator=g).reshape(batch, *spatial)
    bias = torch.linspace(-0.5, 1.0, num_classes).view(1, num_classes, *([1] * len(spatial)))
    return 2.5 * z + bias, labels


@pytest.fixture(scope="session")
def fit_split() -> tuple[torch.Tensor, torch.Tensor]:
    """Calibration split: 2 cases of 8x16x16 voxels (4096 voxels), 4 classes."""
    return make_volume((2, 8, 16, 16), seed=0)


@pytest.fixture(scope="session")
def fit_split_binary() -> tuple[torch.Tensor, torch.Tensor]:
    """Binary calibration split with the same voxel count as ``fit_split``."""
    return make_volume((2, 8, 16, 16), num_classes=2, seed=0)


@pytest.fixture(scope="session")
def eval_volume() -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluation volume: 2 cases of 16x32x32 voxels (32768 voxels), 4 classes."""
    return make_volume((2, 16, 32, 32), seed=1)


@pytest.fixture(scope="session")
def eval_probs(eval_volume: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return eval_volume[0].softmax(1)
