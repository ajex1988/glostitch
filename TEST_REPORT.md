# Test report

This repository was exercised in the build sandbox after generation.

## Automated tests run

The following pytest targets were run successfully:

```bash
pytest -q tests/test_pipeline.py::test_pipeline_runs_on_synthetic_pair
pytest -q tests/test_pipeline.py::test_core_stitch_pair_and_scene_plot
pytest -q tests/test_pipeline.py::test_ablation_cli -s
```

Observed results:

- `test_pipeline_runs_on_synthetic_pair` passed
- `test_core_stitch_pair_and_scene_plot` passed
- `test_ablation_cli` passed

## Manual CLI checks run

### Demo CLI

```bash
PYTHONPATH=src python -m glo_stitch.cli.demo \
    examples/synthetic_pair/image1.png \
    examples/synthetic_pair/image2.png \
    /tmp/glo_demo.png \
    --save-baselines --no-3d
```

This produced:

- final panorama
- baseline images
- alpha curve
- match visualization
- metrics JSON

### Ablation CLI

```bash
PYTHONPATH=src python -m glo_stitch.cli.ablate \
    examples/stereo_pair/image1.png \
    examples/stereo_pair/image2.png \
    examples/stereo_pair/ablations
```

This produced:

- per-variant panoramas
- `ablation_metrics.csv`
- `ablation_metrics.json`

### 3D visualization CLI

```bash
PYTHONPATH=src python -m glo_stitch.cli.visualize_scene \
    examples/stereo_pair/image1.png \
    examples/stereo_pair/image2.png \
    /tmp/stereo_scene.png \
    --alpha 0.35
```

This produced a valid `scene_3d` image.

## Notes

The codebase is a lightweight research prototype rather than a production system.
The tests are intentionally pragmatic: they verify end-to-end execution, output generation,
and the main CLI tools on synthetic/built-in example pairs.
