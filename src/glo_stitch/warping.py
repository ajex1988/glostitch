from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.linalg import fractional_matrix_power

from .io_utils import mask_to_uint8, tight_bbox
from .types import WarpResult


def normalize_homography(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("Homography must have shape (3, 3).")
    if np.linalg.det(H) < 0:
        H = -H
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    det = np.linalg.det(H)
    if abs(det) > 1e-12:
        H = H / np.cbrt(det)
    return H


def homography_power(H: np.ndarray, power: float) -> np.ndarray:
    """Fractional matrix power for a homography with conservative sanitization."""
    if abs(power) < 1e-12:
        return np.eye(3, dtype=np.float64)
    Hn = normalize_homography(H)
    try:
        Hp = fractional_matrix_power(Hn, power)
        Hp = np.real_if_close(Hp, tol=1000)
        Hp = np.asarray(Hp, dtype=np.float64)
        if not np.isfinite(Hp).all():
            raise ValueError("Non-finite homography power.")
        if abs(Hp[2, 2]) > 1e-12:
            Hp = Hp / Hp[2, 2]
        return Hp
    except Exception:
        # Fallback: linear interpolation in matrix space near identity.
        return np.eye(3, dtype=np.float64) + power * (Hn - np.eye(3, dtype=np.float64))


def symmetric_latent_warps(H21: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return warps from image1 and image2 into a latent view.

    H21 maps image2 -> image1.
    alpha=0.0 -> image1 anchor
    alpha=1.0 -> image2 anchor
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    H12 = np.linalg.inv(H21)
    W1 = homography_power(H12, alpha)
    W2 = homography_power(H21, 1.0 - alpha)
    return W1, W2


def _transform_corners(shape: tuple[int, int], H: np.ndarray) -> np.ndarray:
    h, w = shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners.astype(np.float32), H.astype(np.float64)).reshape(-1, 2)
    return warped


def warp_pair_to_canvas(image1: np.ndarray, image2: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> WarpResult:
    """Warp both images into a shared canvas determined by transformed corners."""
    corners1 = _transform_corners(image1.shape[:2], W1)
    corners2 = _transform_corners(image2.shape[:2], W2)
    corners = np.vstack([corners1, corners2])

    min_xy = np.floor(corners.min(axis=0)).astype(int)
    max_xy = np.ceil(corners.max(axis=0)).astype(int)

    tx = -min_xy[0]
    ty = -min_xy[1]
    canvas_transform = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    out_w = int(max(1, max_xy[0] - min_xy[0]))
    out_h = int(max(1, max_xy[1] - min_xy[1]))

    M1 = canvas_transform @ W1
    M2 = canvas_transform @ W2

    warped1 = cv2.warpPerspective(
        image1.astype(np.float32),
        M1,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped2 = cv2.warpPerspective(
        image2.astype(np.float32),
        M2,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask1 = cv2.warpPerspective(
        np.ones(image1.shape[:2], dtype=np.uint8) * 255,
        M1,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask2 = cv2.warpPerspective(
        np.ones(image2.shape[:2], dtype=np.uint8) * 255,
        M2,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    union = np.logical_or(mask1 > 0, mask2 > 0)
    bbox = tight_bbox(mask_to_uint8(union)) or (0, 0, out_w, out_h)

    return WarpResult(
        image1=warped1,
        image2=warped2,
        mask1=mask1,
        mask2=mask2,
        transform1=M1,
        transform2=M2,
        canvas_transform=canvas_transform,
        bbox=bbox,
    )
