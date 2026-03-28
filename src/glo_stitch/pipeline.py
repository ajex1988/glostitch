from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import make_baseline_images
from .config import GloStitchConfig
from .features import detect_and_match
from .geometry import estimate_homography, estimate_sparse_proxy, reprojection_error_homography
from .io_utils import crop_to_bbox, read_image, resize_if_needed, tight_bbox, write_image
from .optimize import search_best_alpha
from .seam import feather_blend, seam_blend
from .types import StitchResult
from .visualization import save_3d_scene, save_alpha_curve, save_match_plot


def stitch_pair(
    image1: np.ndarray,
    image2: np.ndarray,
    config: GloStitchConfig | None = None,
) -> tuple[StitchResult, object, np.ndarray]:
    """Run the core stitching pipeline on two already-loaded RGB images.

    Returns:
        result: high-level stitch result
        matches: MatchResult for diagnostics
        H21: homography mapping image2 into image1
    """
    config = config or GloStitchConfig()

    image1, scale1 = resize_if_needed(image1, config.max_image_size)
    image2, scale2 = resize_if_needed(image2, config.max_image_size)

    matches = detect_and_match(image1, image2, detector_name=config.detector, ratio_test=config.ratio_test)
    proxy = estimate_sparse_proxy(image1, image2, matches)
    H21, inlier_mask = estimate_homography(matches.points1, matches.points2, config.ransac_reproj_threshold)
    matches.inlier_mask = inlier_mask

    if matches.inlier_count < config.min_matches:
        raise RuntimeError(
            f"Not enough inlier matches after RANSAC: {matches.inlier_count} < {config.min_matches}. "
            "Try images with more overlap or reduce the threshold."
        )


    candidate_scores = search_best_alpha(image1, image2, H21, config=config, proxy=proxy)
    best = candidate_scores[0]
    assert best.warp is not None

    if config.seam_use_dynamic_programming:
        final_image = seam_blend(
            best.warp.image1, best.warp.image2, best.warp.mask1, best.warp.mask2, sigma=config.seam_blend_sigma
        )
    else:
        final_image = feather_blend(
            best.warp.image1, best.warp.image2, best.warp.mask1, best.warp.mask2, sigma=config.seam_blend_sigma
        )

    union_bbox = tight_bbox(best.warp.union_mask.astype(np.uint8) * 255) or best.warp.bbox
    final_image = crop_to_bbox(final_image, union_bbox, padding=config.crop_padding)

    baseline_images = {}
    for name, pano in make_baseline_images(image1, image2, H21, config).items():
        mask = np.any(pano > 0, axis=2).astype(np.uint8) * 255
        bbox = tight_bbox(mask)
        baseline_images[name] = crop_to_bbox(pano, bbox, padding=config.crop_padding) if bbox is not None else pano

    diagnostics = {
        "feature_method": matches.method,
        "raw_matches": matches.raw_match_count,
        "inlier_matches": matches.inlier_count,
        "homography_reprojection_error": reprojection_error_homography(H21, matches.inlier_points1, matches.inlier_points2),
        "image1_scale": scale1,
        "image2_scale": scale2,
        "proxy_points": 0 if proxy is None else int(len(proxy.points3d)),
    }

    result = StitchResult(
        final_image=final_image,
        best_alpha=best.alpha,
        best_score=best.score,
        best_metrics=best.metrics,
        proxy=proxy,
        candidate_scores=candidate_scores,
        baseline_images=baseline_images,
        output_paths={},
        diagnostics=diagnostics,
    )
    return result, matches, H21


def _metrics_payload(result: StitchResult) -> dict:
    payload = {
        "best_alpha": result.best_alpha,
        "best_score": result.best_score,
        "best_metrics": result.best_metrics,
        "diagnostics": result.diagnostics,
        "candidate_scores": [
            {
                "alpha": c.alpha,
                "score": c.score,
                **c.metrics,
            }
            for c in sorted(result.candidate_scores, key=lambda c: c.alpha)
        ],
    }
    return payload


def run_demo_pipeline(
    image1_path: str | Path,
    image2_path: str | Path,
    output_path: str | Path,
    config: GloStitchConfig | None = None,
    save_baselines: bool = True,
    save_debug: bool = True,
    visualize_3d: bool = True,
) -> StitchResult:
    """Main entry point used by the demo CLI.

    The output_path is the final panorama path. Sidecar artifacts are written next
    to it under <stem>_artifacts/.
    """
    config = config or GloStitchConfig()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_path.parent / f"{output_path.stem}_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    image1 = read_image(image1_path)
    image2 = read_image(image2_path)

    result, matches, H21 = stitch_pair(image1=image1, image2=image2, config=config)
    result.output_paths["final"] = write_image(output_path, result.final_image)

    if save_baselines:
        for name, pano in result.baseline_images.items():
            result.output_paths[name] = write_image(artifact_dir / f"{name}.png", pano)

    metrics_path = artifact_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(_metrics_payload(result), f, indent=2)
    result.output_paths["metrics_json"] = metrics_path

    if save_debug:
        result.output_paths["alpha_curve"] = save_alpha_curve(result.candidate_scores, artifact_dir / "alpha_curve.png")
        result.output_paths["matches"] = save_match_plot(image1, image2, matches, artifact_dir / "matches.png")

    if visualize_3d:
        scene_path = save_3d_scene(result.proxy, result.best_alpha, artifact_dir / "scene_3d.png")
        if scene_path is not None:
            result.output_paths["scene_3d"] = scene_path

    return result
