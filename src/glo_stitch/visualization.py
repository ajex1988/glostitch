from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .geometry import frustum_points, interpolate_pose
from .types import CandidateScore, MatchResult, SparseProxy


def save_alpha_curve(candidate_scores: list[CandidateScore], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    alphas = [c.alpha for c in sorted(candidate_scores, key=lambda c: c.alpha)]
    scores = [c.score for c in sorted(candidate_scores, key=lambda c: c.alpha)]
    plt.figure(figsize=(5.5, 3.5))
    plt.plot(alphas, scores, marker="o")
    plt.xlabel("latent alpha")
    plt.ylabel("objective")
    plt.title("Latent-view score curve")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path


def save_3d_scene(proxy: SparseProxy | None, best_alpha: float, output_path: str | Path) -> Path | None:
    """Save a 3D plot of the sparse proxy and the three cameras."""
    if proxy is None or not proxy.is_valid:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latent_pose = interpolate_pose(proxy.pose1, proxy.pose2, best_alpha, name="latent")
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    pts = proxy.points3d
    colors = np.clip(proxy.colors, 0.0, 1.0)
    if len(pts) > 2000:
        step = max(1, len(pts) // 2000)
        pts = pts[::step]
        colors = colors[::step]
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=4, c=colors, alpha=0.8)

    for pose, label in [(proxy.pose1, "image1"), (proxy.pose2, "image2"), (latent_pose, "latent")]:
        fr = frustum_points(pose, scale=0.15)
        c = fr[0]
        ax.scatter([c[0]], [c[1]], [c[2]], s=60)
        for idx in range(1, 5):
            p = fr[idx]
            ax.plot([c[0], p[0]], [c[1], p[1]], [c[2], p[2]], linewidth=1.3)
        loop = np.vstack([fr[1:], fr[1:2]])
        ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], linewidth=1.0)
        ax.text(c[0], c[1], c[2], label)

    ax.set_title("Sparse proxy and camera positions")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    _set_equal_axes(ax, proxy.points3d, proxy.pose1.center, proxy.pose2.center, latent_pose.center)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _set_equal_axes(ax, points: np.ndarray, *centers: np.ndarray) -> None:
    stacked = [points]
    for c in centers:
        stacked.append(np.asarray(c).reshape(1, 3))
    xyz = np.vstack(stacked)
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-6)
    radius = 0.6 * float(spans.max())
    center = 0.5 * (mins + maxs)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def save_match_plot(
    image1: np.ndarray,
    image2: np.ndarray,
    matches: MatchResult,
    output_path: str | Path,
    max_matches: int = 80,
) -> Path:
    """Save a quick visualization of inlier correspondences."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pts1 = matches.inlier_points1
    pts2 = matches.inlier_points2
    if len(pts1) > max_matches:
        idx = np.linspace(0, len(pts1) - 1, max_matches).astype(int)
        pts1 = pts1[idx]
        pts2 = pts2[idx]

    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.float32)
    canvas[:h1, :w1] = image1
    canvas[:h2, w1:w1 + w2] = image2

    plt.figure(figsize=(10, 4))
    plt.imshow(canvas)
    for p1, p2 in zip(pts1, pts2):
        x1, y1 = p1
        x2, y2 = p2
        plt.plot([x1, x2 + w1], [y1, y2], linewidth=0.6)
        plt.scatter([x1, x2 + w1], [y1, y2], s=5)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path
