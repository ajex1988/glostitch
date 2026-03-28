from __future__ import annotations

import argparse

from ..config import GloStitchConfig
from ..io_utils import read_image, resize_if_needed
from ..features import detect_and_match
from ..geometry import estimate_homography, estimate_sparse_proxy
from ..visualization import save_3d_scene


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize the sparse proxy and camera positions in 3D.")
    parser.add_argument("image1", type=str, help="Path to the first input image.")
    parser.add_argument("image2", type=str, help="Path to the second input image.")
    parser.add_argument("output", type=str, help="Path to the output visualization image.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Latent alpha to visualize.")
    parser.add_argument("--max-image-size", type=int, default=1200)
    parser.add_argument("--detector", type=str, default="sift", choices=["sift", "orb"])
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = GloStitchConfig(max_image_size=args.max_image_size, detector=args.detector)

    image1 = read_image(args.image1)
    image2 = read_image(args.image2)
    image1, _ = resize_if_needed(image1, config.max_image_size)
    image2, _ = resize_if_needed(image2, config.max_image_size)

    matches = detect_and_match(image1, image2, detector_name=config.detector, ratio_test=config.ratio_test)
    proxy = estimate_sparse_proxy(image1, image2, matches)
    H21, inlier_mask = estimate_homography(matches.points1, matches.points2, config.ransac_reproj_threshold)
    matches.inlier_mask = inlier_mask
    path = save_3d_scene(proxy, best_alpha=args.alpha, output_path=args.output)
    if path is None:
        raise RuntimeError("Could not estimate a valid sparse 3D proxy for visualization.")
    print(str(path))


if __name__ == "__main__":
    main()
