from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import sobel

from .io_utils import mask_to_uint8, tight_bbox


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    gray = np.mean(image.astype(np.float32), axis=2)
    gx = sobel(gray, axis=1, mode="nearest")
    gy = sobel(gray, axis=0, mode="nearest")
    return np.sqrt(gx * gx + gy * gy)


def seam_cost_map(image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
    color = np.mean(np.abs(image1.astype(np.float32) - image2.astype(np.float32)), axis=2)
    grad = np.abs(_gradient_magnitude(image1) - _gradient_magnitude(image2))
    return color + 0.25 * grad


def feather_blend(image1: np.ndarray, image2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray, sigma: float = 21.0) -> np.ndarray:
    """Simple feathered alpha blend with blurred support masks."""
    w1 = (mask1 > 0).astype(np.float32)
    w2 = (mask2 > 0).astype(np.float32)

    if sigma > 0:
        w1 = cv2.GaussianBlur(w1, (0, 0), sigmaX=sigma, sigmaY=sigma)
        w2 = cv2.GaussianBlur(w2, (0, 0), sigmaX=sigma, sigmaY=sigma)

    denom = np.maximum(1e-6, w1 + w2)[..., None]
    out = (image1 * w1[..., None] + image2 * w2[..., None]) / denom
    return np.clip(out, 0.0, 1.0)


def _orientation_from_overlap(mask_overlap: np.ndarray, center1: np.ndarray | None = None, center2: np.ndarray | None = None) -> str:
    bbox = tight_bbox(mask_to_uint8(mask_overlap))
    if bbox is None:
        return "none"
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    if width < height:
        return "vertical"
    return "horizontal"


def _dynamic_program_vertical(cost: np.ndarray) -> np.ndarray:
    h, w = cost.shape
    dp = np.full((h, w), np.inf, dtype=np.float64)
    parent = np.full((h, w), -1, dtype=np.int32)
    dp[0] = cost[0]
    for y in range(1, h):
        for x in range(w):
            left = max(0, x - 1)
            right = min(w, x + 2)
            prev = dp[y - 1, left:right]
            idx = int(np.argmin(prev))
            dp[y, x] = cost[y, x] + prev[idx]
            parent[y, x] = left + idx
    seam = np.zeros(h, dtype=np.int32)
    seam[-1] = int(np.argmin(dp[-1]))
    for y in range(h - 2, -1, -1):
        seam[y] = parent[y + 1, seam[y + 1]]
        if seam[y] < 0:
            seam[y] = seam[y + 1]
    return seam


def _dynamic_program_horizontal(cost: np.ndarray) -> np.ndarray:
    seam_t = _dynamic_program_vertical(cost.T)
    return seam_t


def _can_run_dp(overlap: np.ndarray, orientation: str, bbox: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = bbox
    sub = overlap[y0:y1, x0:x1]
    if sub.size == 0:
        return False
    if orientation == "vertical":
        return bool(np.all(sub.any(axis=1)))
    if orientation == "horizontal":
        return bool(np.all(sub.any(axis=0)))
    return False


def seam_blend(image1: np.ndarray, image2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray, sigma: float = 21.0) -> np.ndarray:
    """Seam-based composition with a feather-blend fallback."""
    only1 = np.logical_and(mask1 > 0, mask2 == 0)
    only2 = np.logical_and(mask2 > 0, mask1 == 0)
    overlap = np.logical_and(mask1 > 0, mask2 > 0)

    if not np.any(overlap):
        out = np.zeros_like(image1)
        out[only1] = image1[only1]
        out[only2] = image2[only2]
        return out

    bbox = tight_bbox(mask_to_uint8(overlap))
    if bbox is None:
        return feather_blend(image1, image2, mask1, mask2, sigma=sigma)

    orientation = _orientation_from_overlap(overlap)
    if not _can_run_dp(overlap, orientation, bbox):
        return feather_blend(image1, image2, mask1, mask2, sigma=sigma)

    x0, y0, x1, y1 = bbox
    cost = seam_cost_map(image1[y0:y1, x0:x1], image2[y0:y1, x0:x1])
    valid = overlap[y0:y1, x0:x1]
    cost = np.where(valid, cost, 1e6)

    selector = np.zeros(mask1.shape[:2], dtype=bool)
    if orientation == "vertical":
        seam = _dynamic_program_vertical(cost)
        # Decide which image predominantly occupies the left side.
        c1 = np.mean(np.column_stack(np.where(mask1 > 0))[:, ::-1], axis=0) if np.any(mask1 > 0) else np.array([0.0, 0.0])
        c2 = np.mean(np.column_stack(np.where(mask2 > 0))[:, ::-1], axis=0) if np.any(mask2 > 0) else np.array([0.0, 0.0])
        img1_is_left = c1[0] <= c2[0]
        for row_offset, seam_x in enumerate(seam):
            y = y0 + row_offset
            x_cut = x0 + int(seam_x)
            if img1_is_left:
                selector[y, x0:x_cut + 1] = True
            else:
                selector[y, x_cut + 1:x1] = True
    else:
        seam = _dynamic_program_horizontal(cost)
        c1 = np.mean(np.column_stack(np.where(mask1 > 0))[:, ::-1], axis=0) if np.any(mask1 > 0) else np.array([0.0, 0.0])
        c2 = np.mean(np.column_stack(np.where(mask2 > 0))[:, ::-1], axis=0) if np.any(mask2 > 0) else np.array([0.0, 0.0])
        img1_is_top = c1[1] <= c2[1]
        for col_offset, seam_y in enumerate(seam):
            x = x0 + col_offset
            y_cut = y0 + int(seam_y)
            if img1_is_top:
                selector[y0:y_cut + 1, x] = True
            else:
                selector[y_cut + 1:y1, x] = True

    selector[only1] = True
    selector[np.logical_and(overlap, ~selector)] = False

    out = np.zeros_like(image1)
    use1 = np.logical_or(only1, np.logical_and(overlap, selector))
    use2 = np.logical_or(only2, np.logical_and(overlap, ~selector))
    out[use1] = image1[use1]
    out[use2] = image2[use2]

    # Feather a narrow band to hide hard edges near the seam.
    blended = feather_blend(image1, image2, mask1, mask2, sigma=max(3.0, sigma / 3.0))
    seam_band = cv2.dilate(use1.astype(np.uint8) ^ cv2.erode(use1.astype(np.uint8), np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8)) > 0
    out[seam_band] = blended[seam_band]
    return np.clip(out, 0.0, 1.0)
