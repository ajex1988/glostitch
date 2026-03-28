from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


Array = np.ndarray


@dataclass
class MatchResult:
    """Matched 2D correspondences between two images."""

    points1: Array
    points2: Array
    method: str
    raw_match_count: int
    inlier_mask: Array | None = None

    @property
    def inlier_points1(self) -> Array:
        if self.inlier_mask is None:
            return self.points1
        return self.points1[self.inlier_mask.astype(bool).ravel()]

    @property
    def inlier_points2(self) -> Array:
        if self.inlier_mask is None:
            return self.points2
        return self.points2[self.inlier_mask.astype(bool).ravel()]

    @property
    def inlier_count(self) -> int:
        if self.inlier_mask is None:
            return int(len(self.points1))
        return int(np.count_nonzero(self.inlier_mask))


@dataclass
class CameraPose:
    """World-to-camera pose.

    The convention is x_cam = R @ X_world + t.
    """

    R: Array
    t: Array
    K: Array
    name: str = "camera"

    @property
    def center(self) -> Array:
        return -self.R.T @ self.t.reshape(3)

    @property
    def projection_matrix(self) -> Array:
        return self.K @ np.hstack([self.R, self.t.reshape(3, 1)])


@dataclass
class SparseProxy:
    """Sparse two-view proxy geometry built from triangulated feature matches."""

    points3d: Array
    colors: Array
    confidences: Array
    pose1: CameraPose
    pose2: CameraPose

    @property
    def is_valid(self) -> bool:
        return self.points3d.size > 0 and len(self.points3d) >= 8


@dataclass
class WarpResult:
    """Warped pair on a shared canvas."""

    image1: Array
    image2: Array
    mask1: Array
    mask2: Array
    transform1: Array
    transform2: Array
    canvas_transform: Array
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1

    @property
    def union_mask(self) -> Array:
        return np.logical_or(self.mask1 > 0, self.mask2 > 0)

    @property
    def overlap_mask(self) -> Array:
        return np.logical_and(self.mask1 > 0, self.mask2 > 0)


@dataclass
class CandidateScore:
    """Metrics and score for one latent-view candidate."""

    alpha: float
    score: float
    metrics: dict[str, float]
    warp: WarpResult | None = None


@dataclass
class StitchResult:
    """Top-level result returned by the stitching pipeline."""

    final_image: Array
    best_alpha: float
    best_score: float
    best_metrics: dict[str, float]
    proxy: SparseProxy | None
    candidate_scores: list[CandidateScore] = field(default_factory=list)
    baseline_images: dict[str, Array] = field(default_factory=dict)
    output_paths: dict[str, Path] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
