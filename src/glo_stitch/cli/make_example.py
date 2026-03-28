from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from ..io_utils import write_image
from ..pipeline import run_demo_pipeline


def generate_planar_example_pair(output_dir: str | Path) -> tuple[Path, Path]:
    """Generate a synthetic pair from one image using two planar warps."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = data.astronaut().astype(np.float32) / 255.0
    h, w = image.shape[:2]

    canvas = np.zeros((h + 120, w + 160, 3), dtype=np.float32)
    canvas[40:40 + h, 60:60 + w] = image

    H1 = np.array([[1.0, 0.02, -20.0], [0.01, 1.0, 15.0], [0.00006, -0.00003, 1.0]], dtype=np.float32)
    H2 = np.array([[1.0, -0.015, 30.0], [-0.008, 1.0, -10.0], [-0.00005, 0.00004, 1.0]], dtype=np.float32)

    left = cv2.warpPerspective(canvas, H1, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
    right = cv2.warpPerspective(canvas, H2, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)

    left = left[20:20 + h, 30:30 + w]
    right = right[10:10 + h, 70:70 + w]

    path1 = write_image(output_dir / "image1.png", left)
    path2 = write_image(output_dir / "image2.png", right)
    return path1, path2


def generate_stereo_example_pair(output_dir: str | Path) -> tuple[Path, Path]:
    """Generate a true stereo pair from skimage's built-in stereo_motorcycle sample."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    left, right, _ = data.stereo_motorcycle()
    left = left.astype(np.float32) / 255.0
    right = right.astype(np.float32) / 255.0

    path1 = write_image(output_dir / "image1.png", left)
    path2 = write_image(output_dir / "image2.png", right)
    return path1, path2


def generate_example_pair(output_dir: str | Path, mode: str = "planar") -> tuple[Path, Path]:
    mode = mode.lower()
    if mode == "planar":
        return generate_planar_example_pair(output_dir)
    if mode == "stereo":
        return generate_stereo_example_pair(output_dir)
    raise ValueError(f"Unsupported example mode: {mode}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate example image pairs and optionally run the demo pipeline.")
    parser.add_argument("output_dir", type=str, help="Directory where the example will be written.")
    parser.add_argument("--mode", type=str, default="planar", choices=["planar", "stereo"], help="Which example pair to generate.")
    parser.add_argument("--run-demo", action="store_true", help="Also run the full demo pipeline on the generated pair.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    img1, img2 = generate_example_pair(out_dir, mode=args.mode)
    print(f"Generated {args.mode} example images:\n- {img1}\n- {img2}")
    if args.run_demo:
        out_path = out_dir / "optimized.png"
        run_demo_pipeline(img1, img2, out_path, save_baselines=True, save_debug=True, visualize_3d=True)
        print(f"Demo output: {out_path}")


if __name__ == "__main__":
    main()
