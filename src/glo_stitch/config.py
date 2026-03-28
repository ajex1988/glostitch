from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ScoreWeights:
    hole: float = 2.0
    seam: float = 1.0
    balance: float = 0.35
    overlap_reward: float = 0.45
    proxy_support_reward: float = 0.25
    crop: float = 0.0  # reserved for future zoom search


@dataclass
class GloStitchConfig:
    """Configuration for the lightweight GLO-Stitch prototype."""

    max_image_size: int = 1200
    detector: str = "sift"
    min_matches: int = 20
    ratio_test: float = 0.75
    ransac_reproj_threshold: float = 4.0
    alpha_samples: int = 21
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    seam_blend_sigma: float = 21.0
    seam_use_dynamic_programming: bool = True
    crop_padding: int = 8
    proxy_canvas_size: int = 900
    save_debug_images: bool = True
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    def alpha_grid(self) -> list[float]:
        if self.alpha_samples <= 1:
            return [0.5 * (self.alpha_min + self.alpha_max)]
        step = (self.alpha_max - self.alpha_min) / (self.alpha_samples - 1)
        return [self.alpha_min + i * step for i in range(self.alpha_samples)]
