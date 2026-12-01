# STARLINC: Satellite Trail Artifact Removal using Inter-Frame Correlation (ECCV 2026)

Official implementation of **STARLINC: Satellite Trail Artifact Removal using
Inter-Frame Correlation**, accepted at ECCV 2026.

STARLINC segments satellite trails without requiring pixel-level annotations from
real astronomical images. It combines aligned inter-frame SSIM difference maps, a
trail-presence classifier and its Grad-CAM localization cue, and a three-channel
U-Net segmenter.

Pretrained classifier and U-Net weights are included under
[`checkpoints/`](checkpoints/). A redistributable astronomical sample sequence is
not included.

## Installation

Python 3.10 or newer is required. PyTorch users with a specific CUDA version should
install the matching PyTorch build first.

```bash
git clone https://github.com/starioKim/STARLINC.git
cd STARLINC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For FITS input support:

```bash
pip install astropy
```

## Inference

Place one temporally ordered sequence in a directory and run one command. PNG,
TIFF, JPEG, and (with Astropy installed) FITS files are supported. A 30-frame
sequence supplies all 29 comparison maps consumed by the released classifier;
shorter sequences are zero-padded.

```bash
starlinc infer \
  --input-dir data/my_sequence \
  --classifier-checkpoint checkpoints/starlinc_resnet34.pth \
  --segmenter-checkpoint checkpoints/starlinc_unet.pth \
  --output-dir outputs/my_sequence
```

Use `--device cpu`, `--device cuda`, or `--device auto` (default). The default mask
threshold is `0.5`. Run `starlinc infer --help` for all options.

Outputs are written as:

```text
outputs/my_sequence/
├── masks/          # binary trail masks
├── probabilities/  # per-pixel probabilities (8-bit visualization)
├── overlays/       # predicted pixels shown in red
├── gradcam/         # classifier localization maps
├── ssim_average/    # averaged inter-frame difference maps
├── predictions.csv
└── run.json
```

STARLINC processes independent, non-overlapping groups of up to 30 frames. If a
directory contains multiple observation sequences, run the command once per
sequence rather than mixing filters or pointings.

## Training

Place clean, temporally ordered astronomical images in one directory. The `train`
command then generates synthetic trails, computes inter-frame cues, trains the
classifier, generates Grad-CAM cues, and trains the U-Net in sequence:

```bash
starlinc train \
  --input-dir data/clean_sequence \
  --work-dir runs/my_training \
  --device auto
```

All intermediate data and both trained checkpoints are kept under the work
directory:

```text
runs/my_training/
├── synthetic/
├── cues/
│   ├── pairwise/
│   └── average/
├── gradcam/
├── checkpoints/
│   ├── starlinc_resnet34.pth
│   └── starlinc_unet.pth
└── training_run.json
```

Use `starlinc train --help` to change the backbone, epochs, batch size, learning
rate, synthetic-trail ratio, seed, or worker count. Individual stages remain
available through `starlinc synthesize`, `prepare-cues`, `train-classifier`,
`prepare-gradcam`, and `train-segmenter` for custom workflows.

## Python API

```python
from pathlib import Path
from starlinc import STARLINCPipeline

pipeline = STARLINCPipeline.from_checkpoints(
    classifier_checkpoint="checkpoints/starlinc_resnet34.pth",
    segmenter_checkpoint="checkpoints/starlinc_unet.pth",
    device="auto",
)
pipeline.predict_directory(Path("data/my_sequence"), Path("outputs/my_sequence"))
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Notes and limitations

- Inputs from a sequence should share shape, filter, pointing, and photometric
  scaling.
- Registration currently estimates translation with OpenCV ECC. Frames with large
  rotation, scale changes, or severe pointing drift should be registered upstream.
- FITS arrays are normalized independently for inference. Use consistent image
  scaling when comparing outputs across datasets.
- This code produces masks; applying masks to downstream photometry is left to the
  survey pipeline.

## Citation

STARLINC was accepted at ECCV 2026. BibTeX metadata will be added when the
proceedings entry becomes available.

## License

Released under the [MIT License](LICENSE).
