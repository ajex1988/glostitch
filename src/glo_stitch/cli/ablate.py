from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..config import GloStitchConfig
from ..features import detect_and_match
from ..geometry import estimate_homography, estimate_sparse_proxy
from ..io_utils import crop_to_bbox, read_image, resize_if_needed, tight_bbox, write_image
from ..metrics import psnr, ssim
from ..optimize import make_ablation_configs, search_best_alpha
from ..seam import feather_blend, seam_blend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ablations for the GLO-Stitch research prototype.")
    parser.add_argument("image1", type=str, help="Path to the first input image.")
    parser.add_argument("image2", type=str, help="Path to the second input image.")
    parser.add_argument("output_dir", type=str, help="Directory where ablation outputs will be written.")
    parser.add_argument("--ground-truth", type=str, default=None, help="Optional ground-truth panorama for rough PSNR/SSIM.")
    parser.add_argument("--max-image-size", type=int, default=1200)
    parser.add_argument("--alpha-samples", type=int, default=21)
    parser.add_argument("--detector", type=str, default="sift", choices=["sift", "orb"])
    return parser


def _resize_to_ref(image, ref):
    import cv2
    h, w = ref.shape[:2]
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_config = GloStitchConfig(
        max_image_size=args.max_image_size,
        alpha_samples=args.alpha_samples,
        detector=args.detector,
    )

    image1 = read_image(args.image1)
    image2 = read_image(args.image2)
    image1, _ = resize_if_needed(image1, base_config.max_image_size)
    image2, _ = resize_if_needed(image2, base_config.max_image_size)

    matches = detect_and_match(image1, image2, detector_name=base_config.detector, ratio_test=base_config.ratio_test)
    proxy = estimate_sparse_proxy(image1, image2, matches)
    H21, inlier_mask = estimate_homography(matches.points1, matches.points2, base_config.ransac_reproj_threshold)
    matches.inlier_mask = inlier_mask

    gt = read_image(args.ground_truth) if args.ground_truth else None
    variants = make_ablation_configs(base_config)

    rows = []
    for name, config in variants.items():
        candidates = search_best_alpha(image1, image2, H21, config=config, proxy=proxy)
        best = candidates[0]
        assert best.warp is not None

        if config.seam_use_dynamic_programming:
            pano = seam_blend(best.warp.image1, best.warp.image2, best.warp.mask1, best.warp.mask2, sigma=config.seam_blend_sigma)
        else:
            pano = feather_blend(best.warp.image1, best.warp.image2, best.warp.mask1, best.warp.mask2, sigma=config.seam_blend_sigma)

        bbox = tight_bbox(best.warp.union_mask.astype("uint8") * 255) or best.warp.bbox
        pano = crop_to_bbox(pano, bbox, padding=config.crop_padding)
        image_path = out_dir / f"{name}.png"
        write_image(image_path, pano)

        row = {
            "variant": name,
            "alpha": best.alpha,
            "score": best.score,
            **best.metrics,
            "image_path": str(image_path),
        }
        if gt is not None:
            gt_eval = gt
            pred_eval = pano
            if gt_eval.shape != pred_eval.shape:
                pred_eval = _resize_to_ref(pred_eval, gt_eval)
            row["psnr"] = psnr(gt_eval, pred_eval)
            row["ssim"] = ssim(gt_eval, pred_eval)
        rows.append(row)

    rows = sorted(rows, key=lambda r: r["score"])

    csv_path = out_dir / "ablation_metrics.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path = out_dir / "ablation_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "best_variant": rows[0]["variant"]}, indent=2))


if __name__ == "__main__":
    main()
