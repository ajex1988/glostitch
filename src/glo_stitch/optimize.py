from __future__ import annotations

import copy

import numpy as np

from .config import GloStitchConfig
from .geometry import sparse_proxy_support
from .metrics import basic_stitch_metrics
from .types import CandidateScore, SparseProxy
from .warping import symmetric_latent_warps, warp_pair_to_canvas


def score_candidate(
    image1: np.ndarray,
    image2: np.ndarray,
    H21: np.ndarray,
    alpha: float,
    config: GloStitchConfig,
    proxy: SparseProxy | None = None,
) -> CandidateScore:
    """Evaluate a single latent-view alpha."""
    W1, W2 = symmetric_latent_warps(H21, alpha)
    warp = warp_pair_to_canvas(image1, image2, W1, W2)
    metrics = basic_stitch_metrics(warp.image1, warp.image2, warp.mask1, warp.mask2)
    proxy_support = sparse_proxy_support(proxy, alpha, image_size=(config.proxy_canvas_size, config.proxy_canvas_size))
    metrics["proxy_support"] = proxy_support

    w = config.weights
    score = (
        w.hole * metrics["hole_ratio"]
        + w.seam * metrics["seam_cost"]
        + w.balance * metrics["balance"]
        - w.overlap_reward * metrics["overlap_ratio"]
        - w.proxy_support_reward * metrics["proxy_support"]
    )
    metrics["score"] = float(score)

    return CandidateScore(alpha=float(alpha), score=float(score), metrics=metrics, warp=warp)


def search_best_alpha(
    image1: np.ndarray,
    image2: np.ndarray,
    H21: np.ndarray,
    config: GloStitchConfig,
    proxy: SparseProxy | None = None,
) -> list[CandidateScore]:
    """Grid search over alpha values."""
    candidates: list[CandidateScore] = []
    for alpha in config.alpha_grid():
        candidate = score_candidate(image1, image2, H21, alpha, config=config, proxy=proxy)
        candidates.append(candidate)
    candidates.sort(key=lambda c: c.score)
    return candidates


def make_ablation_configs(base_config: GloStitchConfig) -> dict[str, GloStitchConfig]:
    """Create simple ablation variants from a base configuration."""
    variants: dict[str, GloStitchConfig] = {}

    variants["full"] = copy.deepcopy(base_config)
    no_balance = copy.deepcopy(base_config)
    no_balance.weights.balance = 0.0
    variants["no_balance"] = no_balance

    no_seam = copy.deepcopy(base_config)
    no_seam.weights.seam = 0.0
    no_seam.seam_use_dynamic_programming = False
    variants["no_seam"] = no_seam

    no_proxy = copy.deepcopy(base_config)
    no_proxy.weights.proxy_support_reward = 0.0
    variants["no_proxy"] = no_proxy

    midpoint = copy.deepcopy(base_config)
    midpoint.alpha_samples = 1
    midpoint.alpha_min = 0.5
    midpoint.alpha_max = 0.5
    variants["midpoint_fixed"] = midpoint

    anchor1 = copy.deepcopy(base_config)
    anchor1.alpha_samples = 1
    anchor1.alpha_min = 0.0
    anchor1.alpha_max = 0.0
    variants["anchor_image1"] = anchor1

    anchor2 = copy.deepcopy(base_config)
    anchor2.alpha_samples = 1
    anchor2.alpha_min = 1.0
    anchor2.alpha_max = 1.0
    variants["anchor_image2"] = anchor2

    return variants
