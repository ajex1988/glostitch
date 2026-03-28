"""GLO-Stitch: a lightweight research prototype for latent-view image stitching.

This package implements a practical prototype of the "optimize the target view"
idea discussed in the manuscript. The current code uses:
- sparse two-view geometry (essential matrix + triangulation) as a proxy,
- symmetric homography interpolation for panorama rendering,
- candidate search over a 1D latent camera parameter alpha,
- seam-based or feathered compositing,
- baseline and ablation runners.

It is intentionally modular so a stronger proxy (for example, DUSt3R or a
Gaussian scene representation) can replace the sparse proxy later.
"""

from .config import GloStitchConfig
from .pipeline import run_demo_pipeline, stitch_pair

__all__ = [
    "GloStitchConfig",
    "run_demo_pipeline",
    "stitch_pair",
]

__version__ = "0.1.0"
