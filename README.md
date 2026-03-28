# GLO-Stitch

A lightweight, runnable research prototype for **anchor-free latent-view image stitching**.

This repository implements the core idea from the manuscript discussion:

> **Do not force image 2 into the viewpoint of image 1.  
> Search for a latent target view that both images can support well.**

## What this code is

This codebase is a **practical prototype**, designed to be easy to run, debug, and extend.

It currently uses:

- **Sparse two-view geometry** from matched features and an essential matrix for camera/proxy estimation.
- **Symmetric homography interpolation** to render both images into a shared latent view.
- **Grid search over a latent camera parameter `alpha`** between the two input views.
- **Seam-based compositing** with a feathering fallback.
- **Baselines, ablations, diagnostics, and a 3D camera/point-cloud visualizer**.

## What this code is not

This is **not** a full production implementation of DUSt3R + Gaussian Splatting + learned seam selection.  
That full version would require heavier dependencies, learned models, trained weights, and more infrastructure.

Instead, this repository gives you:

- a clean project structure,
- a working end-to-end demo,
- ablation hooks,
- a clear place to swap in a stronger 3D proxy later.

If you later want to upgrade the proxy, the natural replacement point is `estimate_sparse_proxy(...)` in `src/glo_stitch/geometry.py` and the proxy support term in `src/glo_stitch/optimize.py`.

---

## Repository layout

```text
glo_stitch_project/
├── pyproject.toml
├── requirements.txt
├── README.md
├── examples/
│   ├── synthetic_pair/
│   └── stereo_pair/
├── src/
│   └── glo_stitch/
│       ├── __init__.py
│       ├── baselines.py
│       ├── config.py
│       ├── features.py
│       ├── geometry.py
│       ├── io_utils.py
│       ├── metrics.py
│       ├── optimize.py
│       ├── pipeline.py
│       ├── seam.py
│       ├── types.py
│       ├── visualization.py
│       ├── warping.py
│       └── cli/
│           ├── demo.py
│           ├── ablate.py
│           ├── visualize_scene.py
│           └── make_example.py
└── tests/
    └── test_pipeline.py
```

---

## Installation

### Option 1: editable install

```bash
pip install -e .
```

### Option 2: plain requirements

```bash
pip install -r requirements.txt
export PYTHONPATH=src
```

---

## Quick start

### 1) Generate an example pair

Planar panorama-like toy example:

```bash
python -m glo_stitch.cli.make_example examples/synthetic_pair --mode planar
```

True stereo example (better for the 3D camera visualization):

```bash
python -m glo_stitch.cli.make_example examples/stereo_pair --mode stereo
```

### 2) Run the demo

```bash
python -m glo_stitch.cli.demo \
    examples/synthetic_pair/image1.png \
    examples/synthetic_pair/image2.png \
    examples/synthetic_pair/optimized.png \
    --save-baselines
```

This writes:

- the final panorama,
- a sidecar artifact directory,
- baseline outputs,
- a score-vs-alpha plot,
- a match visualization,
- optionally a 3D proxy/camera visualization.

### 3) Run ablations

```bash
python -m glo_stitch.cli.ablate \
    examples/synthetic_pair/image1.png \
    examples/synthetic_pair/image2.png \
    examples/synthetic_pair/ablations
```

This writes one panorama per variant and a CSV/JSON summary.

### 4) Visualize the camera configuration in 3D

```bash
python -m glo_stitch.cli.visualize_scene \
    examples/stereo_pair/image1.png \
    examples/stereo_pair/image2.png \
    examples/stereo_pair/scene.png \
    --alpha 0.5
```

---

## Main demo API

The project is centered around a simple demo entry point:

```bash
python -m glo_stitch.cli.demo <image1> <image2> <output>
```

Example:

```bash
python -m glo_stitch.cli.demo left.jpg right.jpg output/panorama.png --save-baselines
```

### Demo outputs

If the output path is:

```text
output/panorama.png
```

then the code also creates:

```text
output/panorama_artifacts/
```

with files such as:

- `anchor_image1.png`
- `midpoint.png`
- `anchor_image2.png`
- `alpha_curve.png`
- `matches.png`
- `metrics.json`
- `scene_3d.png` (when sparse proxy recovery succeeds)

---

## Implemented method

The pipeline in this repository is:

1. **Load and resize** the two images.
2. **Detect and match features** using SIFT, with ORB fallback.
3. **Estimate a homography** from image 2 into image 1.
4. **Estimate a sparse 3D proxy** from the raw matches using an essential matrix and triangulation.
5. **Search over latent-view parameter `alpha`**:
   - `alpha = 0.0` means anchor on image 1
   - `alpha = 0.5` means midpoint / symmetric view
   - `alpha = 1.0` means anchor on image 2
6. For each candidate:
   - compute symmetric warps,
   - warp both images to a common canvas,
   - score the candidate using:
     - hole ratio,
     - seam cost,
     - overlap reward,
     - source balance,
     - sparse proxy support.
7. **Select the best candidate**.
8. **Blend with a seam** (or feather blend fallback).
9. **Crop to the valid output region**.
10. Save images and diagnostics.

---

## Baselines included

The demo can automatically save the following baselines:

- `anchor_image1`: classical anchor-view result
- `midpoint`: fixed symmetric midpoint view
- `anchor_image2`: reverse anchor-view result
- `optimized`: latent-view search result

This is useful because the core research question is exactly whether the optimized latent view beats the fixed anchor and midpoint choices.

---

## Ablations included

The ablation runner currently includes:

- `full`
- `no_balance`
- `no_seam`
- `no_proxy`
- `midpoint_fixed`
- `anchor_image1`
- `anchor_image2`

The output table reports per-variant metrics such as:

- `score`
- `alpha`
- `hole_ratio`
- `overlap_ratio`
- `balance`
- `seam_cost`
- `proxy_support`

Optional rough `PSNR` / `SSIM` are also supported if you provide a ground-truth panorama.

---

## Example commands

### Synthetic panorama-like example

```bash
python -m glo_stitch.cli.make_example examples/synthetic_pair --mode planar --run-demo
```

### Stereo example with 3D visualization

```bash
python -m glo_stitch.cli.make_example examples/stereo_pair --mode stereo --run-demo
python -m glo_stitch.cli.visualize_scene \
    examples/stereo_pair/image1.png \
    examples/stereo_pair/image2.png \
    examples/stereo_pair/custom_scene.png \
    --alpha 0.35
```

### Your own images

```bash
python -m glo_stitch.cli.demo img_a.jpg img_b.jpg results/final.png --save-baselines
python -m glo_stitch.cli.ablate img_a.jpg img_b.jpg results/ablations
```

---

## Configuration

The main config lives in:

```text
src/glo_stitch/config.py
```

Important fields:

- `max_image_size`
- `detector`
- `min_matches`
- `ratio_test`
- `ransac_reproj_threshold`
- `alpha_samples`
- `seam_blend_sigma`
- `crop_padding`
- score weights:
  - `hole`
  - `seam`
  - `balance`
  - `overlap_reward`
  - `proxy_support_reward`

---

## Programmatic usage

```python
from glo_stitch.config import GloStitchConfig
from glo_stitch.io_utils import read_image
from glo_stitch.pipeline import stitch_pair

image1 = read_image("left.png")
image2 = read_image("right.png")

config = GloStitchConfig(alpha_samples=21, max_image_size=1200)
result, matches, H21 = stitch_pair(image1, image2, config=config)

print(result.best_alpha)
print(result.best_metrics)
```

---

## Visualization

The repository includes two visualization modes:

### 1) Match plot

Saved as `matches.png`.  
Shows a subset of inlier correspondences.

### 2) 3D scene plot

Saved as `scene_3d.png` when sparse proxy reconstruction succeeds.  
Shows:

- triangulated sparse points,
- camera 1,
- camera 2,
- latent camera at the selected alpha.

This is especially useful for debugging the camera interpolation idea.

---

## Testing

The repository includes automated tests in `tests/test_pipeline.py`.

Run:

```bash
pytest -vv
```

The tests cover:

- end-to-end demo on a synthetic pair,
- direct pipeline invocation,
- ablation CLI execution.

The code in this package was exercised locally in the sandbox used to build it.

---

## Notes on limitations

This prototype intentionally prioritizes **clarity and reproducibility** over raw performance.

Known limitations:

- The renderer is currently **symmetric homography warping**, not full Gaussian splatting.
- The 3D proxy is **sparse** and mainly used for diagnostics and scoring, not dense rendering.
- The method works best when there is enough overlap and enough feature structure.
- Very large parallax, reflections, severe occlusion, and dynamic scenes remain hard.

---

## Upgrade path toward the full paper idea

If you want to move this prototype closer to the full manuscript idea, the most natural roadmap is:

1. Replace the sparse proxy with a **learned pairwise geometry estimator**.
2. Replace the homography renderer with a **surface-aware proxy renderer**.
3. Upgrade the latent camera search from `alpha` only to:
   - translation interpolation,
   - rotation interpolation,
   - optional zoom / crop.
4. Replace heuristic scoring with:
   - visibility-aware hole loss,
   - disocclusion loss,
   - support balance,
   - seam energy,
   - learned camera scoring.

The current repository is structured so those upgrades can be slotted in with minimal disruption.

---

## Suggested citation text

If you use this code as the starting point for the manuscript implementation, describe it honestly as:

> a lightweight research prototype of anchor-free latent-view image stitching using sparse two-view geometry and symmetric warping.

---

## Troubleshooting

### “Not enough inlier matches”
Use images with more overlap, richer texture, or reduce the image size.

### No `scene_3d.png` was produced
Sparse proxy recovery did not succeed for that pair.  
Try the stereo example or a pair with stronger geometric parallax.

### Output contains black borders
This is expected before cropping. The final image is cropped automatically, but baseline outputs may still show different canvas extents.

---

## License

No license file is included by default in this generated prototype. Add the license you need before public release.
