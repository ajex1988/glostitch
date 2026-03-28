from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from glo_stitch.cli.make_example import generate_example_pair
from glo_stitch.config import GloStitchConfig
from glo_stitch.io_utils import read_image
from glo_stitch.pipeline import run_demo_pipeline, stitch_pair
from glo_stitch.visualization import save_3d_scene


def test_pipeline_runs_on_synthetic_pair(tmp_path: Path) -> None:
    image1_path, image2_path = generate_example_pair(tmp_path / "pair")
    output_path = tmp_path / "stitched.png"

    result = run_demo_pipeline(
        image1_path,
        image2_path,
        output_path,
        config=GloStitchConfig(alpha_samples=9, max_image_size=900),
        save_baselines=True,
        save_debug=True,
        visualize_3d=True,
    )

    assert output_path.exists()
    assert result.final_image.size > 0
    assert 0.0 <= result.best_alpha <= 1.0
    assert np.isfinite(result.best_score)
    assert "metrics_json" in result.output_paths
    with open(result.output_paths["metrics_json"], "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert "candidate_scores" in payload
    assert len(payload["candidate_scores"]) == 9


def test_core_stitch_pair_and_scene_plot(tmp_path: Path) -> None:
    image1_path, image2_path = generate_example_pair(tmp_path / "pair2")
    image1 = read_image(image1_path)
    image2 = read_image(image2_path)

    result, matches, H21 = stitch_pair(image1, image2, config=GloStitchConfig(alpha_samples=7))
    assert matches.inlier_count >= 20
    assert H21.shape == (3, 3)
    if result.proxy is not None:
        scene_path = save_3d_scene(result.proxy, result.best_alpha, tmp_path / "scene.png")
        assert scene_path is not None
        assert scene_path.exists()


def test_ablation_cli(tmp_path: Path) -> None:
    image1_path, image2_path = generate_example_pair(tmp_path / "pair3")
    out_dir = tmp_path / "ablations"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    cmd = [
        sys.executable,
        "-m",
        "glo_stitch.cli.ablate",
        str(image1_path),
        str(image2_path),
        str(out_dir),
        "--alpha-samples",
        "7",
        "--max-image-size",
        "900",
    ]
    subprocess.run(cmd, check=True, env=env)
    assert (out_dir / "ablation_metrics.csv").exists()
    assert (out_dir / "full.png").exists()
