from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .types import CameraPose, MatchResult, SparseProxy


def guess_intrinsics(image_shape: tuple[int, int, int] | tuple[int, int]) -> np.ndarray:
    """Guess a reasonable pinhole camera intrinsic matrix from image size."""
    h, w = image_shape[:2]
    focal = 1.2 * float(max(h, w))
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)
    return np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def estimate_homography(points1: np.ndarray, points2: np.ndarray, ransac_reproj_threshold: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Estimate H_21 mapping image2 coordinates into image1 coordinates."""
    if len(points1) < 4 or len(points2) < 4:
        raise RuntimeError("At least four correspondences are required to estimate a homography.")
    H21, mask = cv2.findHomography(points2, points1, cv2.RANSAC, ransac_reproj_threshold)
    if H21 is None or mask is None:
        raise RuntimeError("Homography estimation failed.")
    return H21.astype(np.float64), mask.astype(np.uint8)


def _sanitize_points(points1: np.ndarray, points2: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        return points1.astype(np.float64), points2.astype(np.float64)
    mask_bool = mask.astype(bool).ravel()
    return points1[mask_bool].astype(np.float64), points2[mask_bool].astype(np.float64)


def estimate_sparse_proxy(
    image1: np.ndarray,
    image2: np.ndarray,
    matches: MatchResult,
) -> SparseProxy | None:
    """Estimate sparse relative pose and triangulated points from matched features.

    Returns None if pose recovery fails robustly.
    """
    pts1, pts2 = _sanitize_points(matches.points1, matches.points2, matches.inlier_mask)
    if len(pts1) < 8:
        return None

    K = guess_intrinsics(image1.shape)
    try:
        E, emask = cv2.findEssentialMat(
            pts1,
            pts2,
            K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.5,
        )
        if E is None or emask is None:
            return None
        _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K)
        if R is None or t is None or pose_mask is None:
            return None
    except cv2.error:
        return None

    pts1_pose, pts2_pose = _sanitize_points(pts1, pts2, pose_mask)
    if len(pts1_pose) < 8:
        return None

    pose1 = CameraPose(R=np.eye(3), t=np.zeros(3), K=K, name="image1")
    pose2 = CameraPose(R=R.astype(np.float64), t=t.reshape(3).astype(np.float64), K=K, name="image2")

    P1 = pose1.projection_matrix
    P2 = pose2.projection_matrix
    pts4d = cv2.triangulatePoints(P1, P2, pts1_pose.T, pts2_pose.T)
    pts3d = (pts4d[:3] / np.maximum(1e-8, pts4d[3:4])).T

    valid = np.isfinite(pts3d).all(axis=1)
    pts3d = pts3d[valid]
    pts1_pose = pts1_pose[valid]

    if len(pts3d) == 0:
        return None

    h1, w1 = image1.shape[:2]
    sample_xy = np.round(pts1_pose).astype(int)
    sample_xy[:, 0] = np.clip(sample_xy[:, 0], 0, w1 - 1)
    sample_xy[:, 1] = np.clip(sample_xy[:, 1], 0, h1 - 1)
    colors = image1[sample_xy[:, 1], sample_xy[:, 0]]
    confidences = np.ones(len(pts3d), dtype=np.float64)

    # Filter points behind one of the cameras.
    z1 = (pose1.R @ pts3d.T + pose1.t.reshape(3, 1))[2]
    z2 = (pose2.R @ pts3d.T + pose2.t.reshape(3, 1))[2]

    # Homogeneous triangulation is sign-ambiguous. If both views see most points
    # with negative depth, flip the global sign once before filtering.
    if np.median(z1) < 0 and np.median(z2) < 0:
        pts3d = -pts3d
        z1 = -z1
        z2 = -z2

    keep = np.logical_and(z1 > 1e-4, z2 > 1e-4)
    pts3d = pts3d[keep]
    colors = colors[keep]
    confidences = confidences[keep]

    if len(pts3d) < 8:
        return None

    return SparseProxy(
        points3d=pts3d.astype(np.float64),
        colors=colors.astype(np.float32),
        confidences=confidences.astype(np.float64),
        pose1=pose1,
        pose2=pose2,
    )


def interpolate_pose(pose1: CameraPose, pose2: CameraPose, alpha: float, name: str = "latent") -> CameraPose:
    """Interpolate camera pose between two world-to-camera poses."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    rotations = Rotation.from_matrix(np.stack([pose1.R, pose2.R], axis=0))
    slerp = Slerp([0.0, 1.0], rotations)
    R_interp = slerp([alpha]).as_matrix()[0]

    c1 = pose1.center
    c2 = pose2.center
    c_interp = (1.0 - alpha) * c1 + alpha * c2
    t_interp = -R_interp @ c_interp

    K_interp = (1.0 - alpha) * pose1.K + alpha * pose2.K
    return CameraPose(R=R_interp, t=t_interp, K=K_interp, name=name)


def project_points(points3d: np.ndarray, pose: CameraPose, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points. Returns (uv, valid_mask)."""
    if points3d.size == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)

    X_cam = (pose.R @ points3d.T) + pose.t.reshape(3, 1)
    z = X_cam[2]
    valid = z > 1e-6
    uv = np.zeros((len(points3d), 2), dtype=np.float64)
    if np.any(valid):
        x = X_cam[0, valid] / z[valid]
        y = X_cam[1, valid] / z[valid]
        fx = pose.K[0, 0]
        fy = pose.K[1, 1]
        cx = pose.K[0, 2]
        cy = pose.K[1, 2]
        uv_valid = np.column_stack([fx * x + cx, fy * y + cy])
        uv[valid] = uv_valid

    h, w = image_size
    in_bounds = np.logical_and.reduce(
        [
            valid,
            uv[:, 0] >= 0,
            uv[:, 0] < w,
            uv[:, 1] >= 0,
            uv[:, 1] < h,
        ]
    )
    return uv, in_bounds


def sparse_proxy_support(proxy: SparseProxy | None, alpha: float, image_size: tuple[int, int]) -> float:
    """Heuristic support score from sparse 3D points in the interpolated camera."""
    if proxy is None or not proxy.is_valid:
        return 0.0
    pose = interpolate_pose(proxy.pose1, proxy.pose2, alpha)
    _, visible = project_points(proxy.points3d, pose, image_size=image_size)
    if len(visible) == 0:
        return 0.0
    return float(np.count_nonzero(visible)) / float(len(visible))


def frustum_points(pose: CameraPose, scale: float = 0.25) -> np.ndarray:
    """Return 5 points (camera center + 4 image-plane corners) for a camera frustum."""
    c = pose.center
    fx = pose.K[0, 0]
    fy = pose.K[1, 1]
    cx = pose.K[0, 2]
    cy = pose.K[1, 2]
    # Canonical image corners in camera coordinates.
    corners = np.array(
        [
            [(0.0 - cx) / fx, (0.0 - cy) / fy, 1.0],
            [(2.0 * cx - cx) / fx, (0.0 - cy) / fy, 1.0],
            [(2.0 * cx - cx) / fx, (2.0 * cy - cy) / fy, 1.0],
            [(0.0 - cx) / fx, (2.0 * cy - cy) / fy, 1.0],
        ],
        dtype=np.float64,
    )
    corners = corners / np.linalg.norm(corners, axis=1, keepdims=True)
    corners = corners * float(scale)
    # Convert camera coordinates to world coordinates: X_w = R.T (X_c - t)
    corners_w = (pose.R.T @ (corners.T - pose.t.reshape(3, 1))).T
    return np.vstack([c.reshape(1, 3), corners_w])


def reprojection_error_homography(H21: np.ndarray, points1: np.ndarray, points2: np.ndarray) -> float:
    """Average symmetric reprojection error for diagnostics."""
    if len(points1) == 0:
        return float("inf")
    p2 = cv2.perspectiveTransform(points2.reshape(-1, 1, 2).astype(np.float32), H21.astype(np.float64)).reshape(-1, 2)
    H12 = np.linalg.inv(H21)
    p1 = cv2.perspectiveTransform(points1.reshape(-1, 1, 2).astype(np.float32), H12.astype(np.float64)).reshape(-1, 2)
    err1 = np.linalg.norm(p2 - points1, axis=1)
    err2 = np.linalg.norm(p1 - points2, axis=1)
    return float(np.mean(0.5 * (err1 + err2)))
