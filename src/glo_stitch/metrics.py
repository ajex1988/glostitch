from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity


def basic_stitch_metrics(image1: np.ndarray, image2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray) -> dict[str, float]:
    """Compute simple no-reference metrics used for optimization and ablation."""
    union = np.logical_or(mask1 > 0, mask2 > 0)
    overlap = np.logical_and(mask1 > 0, mask2 > 0)

    if not np.any(union):
        return {
            "union_area": 0.0,
            "overlap_area": 0.0,
            "hole_ratio": 1.0,
            "overlap_ratio": 0.0,
            "balance": 1.0,
            "seam_cost": 1.0,
        }

    ys, xs = np.where(union)
    bbox_area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    union_area = float(np.count_nonzero(union))
    overlap_area = float(np.count_nonzero(overlap))
    mask1_area = float(np.count_nonzero(mask1))
    mask2_area = float(np.count_nonzero(mask2))

    hole_ratio = max(0.0, 1.0 - union_area / max(1.0, bbox_area))
    overlap_ratio = overlap_area / max(1.0, union_area)
    balance = abs(mask1_area - mask2_area) / max(1.0, union_area)

    if overlap_area > 0:
        diff = np.abs(image1.astype(np.float32) - image2.astype(np.float32))
        seam_cost = float(diff[overlap].mean())
    else:
        seam_cost = 1.0

    return {
        "union_area": union_area,
        "overlap_area": overlap_area,
        "hole_ratio": float(hole_ratio),
        "overlap_ratio": float(overlap_ratio),
        "balance": float(balance),
        "seam_cost": float(seam_cost),
    }


def psnr(reference: np.ndarray, target: np.ndarray) -> float:
    """PSNR for RGB images in [0, 1]."""
    mse = float(np.mean((np.asarray(reference, dtype=np.float32) - np.asarray(target, dtype=np.float32)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def ssim(reference: np.ndarray, target: np.ndarray) -> float:
    """Average RGB SSIM for images in [0, 1]."""
    return float(
        structural_similarity(
            np.asarray(reference, dtype=np.float32),
            np.asarray(target, dtype=np.float32),
            channel_axis=2,
            data_range=1.0,
        )
    )
