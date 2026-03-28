from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import GloStitchConfig
from ..pipeline import run_demo_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the GLO-Stitch demo on two input images.")
    parser.add_argument("image1", type=str, help="Path to the first input image.")
    parser.add_argument("image2", type=str, help="Path to the second input image.")
    parser.add_argument("output", type=str, help="Path to the stitched output image.")
    parser.add_argument("--max-image-size", type=int, default=1200, help="Resize images so max dimension does not exceed this value.")
    parser.add_argument("--alpha-samples", type=int, default=21, help="Number of latent alpha candidates.")
    parser.add_argument("--min-matches", type=int, default=20, help="Minimum inlier matches after RANSAC.")
    parser.add_argument("--detector", type=str, default="sift", choices=["sift", "orb"], help="Feature detector.")
    parser.add_argument("--save-baselines", action="store_true", help="Save anchor/midpoint baselines.")
    parser.add_argument("--no-debug", action="store_true", help="Do not save alpha curve and match plot.")
    parser.add_argument("--no-3d", action="store_true", help="Do not save 3D proxy visualization.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = GloStitchConfig(
        max_image_size=args.max_image_size,
        alpha_samples=args.alpha_samples,
        min_matches=args.min_matches,
        detector=args.detector,
    )

    result = run_demo_pipeline(
        args.image1,
        args.image2,
        args.output,
        config=config,
        save_baselines=args.save_baselines,
        save_debug=not args.no_debug,
        visualize_3d=not args.no_3d,
    )
    summary = {
        "output": str(Path(args.output)),
        "best_alpha": result.best_alpha,
        "best_score": result.best_score,
        "metrics": result.best_metrics,
        "artifacts": {k: str(v) for k, v in result.output_paths.items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
