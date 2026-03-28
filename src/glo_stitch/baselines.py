from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GloStitchConfig
from .seam import feather_blend, seam_blend
from .types import CandidateScore
from .warping import symmetric_latent_warps, warp_pair_to_canvas


def render_candidate(
    image1: np.ndarray,
    image2: np.ndarray,
    H21: np.ndarray,
    alpha: float,
    use_seam: bool = True,
    sigma: float = 21.0,
) -> tuple[np.ndarray, CandidateScore]:
    """Render a panorama for a fixed alpha."""
    W1, W2 = symmetric_latent_warps(H21, alpha)
    warp = warp_pair_to_canvas(image1, image2, W1, W2)
    if use_seam:
        pano = seam_blend(warp.image1, warp.image2, warp.mask1, warp.mask2, sigma=sigma)
    else:
        pano = feather_blend(warp.image1, warp.image2, warp.mask1, warp.mask2, sigma=sigma)
    score = CandidateScore(alpha=alpha, score=0.0, metrics={}, warp=warp)
    return pano, score


def make_baseline_images(
    image1: np.ndarray,
    image2: np.ndarray,
    H21: np.ndarray,
    config: GloStitchConfig,
) -> dict[str, np.ndarray]:
    """Generate standard baseline outputs for convenience."""
    out = {}
    out["anchor_image1"] = render_candidate(
        image1, image2, H21, alpha=0.0, use_seam=config.seam_use_dynamic_programming, sigma=config.seam_blend_sigma
    )[0]
    out["midpoint"] = render_candidate(
        image1, image2, H21, alpha=0.5, use_seam=config.seam_use_dynamic_programming, sigma=config.seam_blend_sigma
    )[0]
    out["anchor_image2"] = render_candidate(
        image1, image2, H21, alpha=1.0, use_seam=config.seam_use_dynamic_programming, sigma=config.seam_blend_sigma
    )[0]
    return out
