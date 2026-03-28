from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as RGB float32 in [0, 1]."""
    path = Path(path)
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb.astype(np.float32) / 255.0


def write_image(path: str | Path, image_rgb: np.ndarray) -> Path:
    """Write an RGB float or uint8 image to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    image = np.asarray(image_rgb)
    if image.dtype != np.uint8:
        image = np.clip(image, 0.0, 1.0)
        image = (255.0 * image).round().astype(np.uint8)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), image_bgr)
    if not ok:
        raise IOError(f"Failed to write image to: {path}")
    return path


def ensure_uint8_gray(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB float image to grayscale uint8 for feature detection."""
    image = np.asarray(image_rgb)
    if image.dtype != np.uint8:
        image = np.clip(image, 0.0, 1.0)
        image = (255.0 * image).round().astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return gray


def resize_if_needed(image_rgb: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Resize image so max(H, W) <= max_dim. Returns image and scale factor."""
    h, w = image_rgb.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        resized = cv2.resize(image_rgb, new_size, interpolation=cv2.INTER_AREA)
        return resized, scale
    return image_rgb, scale


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    """Convert a boolean-like mask to 0/255 uint8."""
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


def tight_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Compute tight bounding box around mask>0 as (x0, y0, x1, y1)."""
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def crop_to_bbox(image: np.ndarray, bbox: tuple[int, int, int, int], padding: int = 0) -> np.ndarray:
    """Crop image to bbox with optional padding."""
    x0, y0, x1, y1 = bbox
    h, w = image.shape[:2]
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(w, x1 + padding)
    y1 = min(h, y1 + padding)
    return image[y0:y1, x0:x1]
