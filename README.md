# Unmasking the Sky

This project reconstructs pixels hidden by satellite trails in ZTF astronomy images. STARLINC supplies the trail mask, stars supply the alignment, per-donor photometry matches brightness, and sigma-clipped inverse-variance fusion fills the hole with a confidence map. The synthetic pipeline validates against known truth; the real pipeline checks fields 382 and 590.

## Running the project

### Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e STARLINC
```

Run every command from the repository root.

### Synthetic pipeline

The complete run, including download, masking, reconstruction, and evaluation:

```bash
python -m scripts.run_synthetic --targets 20 --donors 30 --device cpu --download --rebuild-synthetic
```

Omit `--download` when the frames are already present. Omit `--rebuild-synthetic` to reuse the generated sequence and STARLINC masks.

The individual stages:

1. Download and normalize the 142 frames.

```bash
python -m scripts.download_ztf --out data/ztf_20190529 --cutout-arcsec 600 --source irsa
python normalize_shapes.py --frames-dir data/ztf_20190529/frames
```

2. Inject trails and write the synthetic sequence, targets, truth masks, and manifest.

```bash
python -m scripts.make_synthetic --frames-dir data/ztf_20190529/frames --out-dir data/ztf_20190529/synthetic --targets 20 --donors 30 --seed 11
```

3. Run STARLINC on the complete synthetic sequence.

```bash
python -m scripts.make_masks --frames-dir data/ztf_20190529/synthetic/sequence --out-dir data/ztf_20190529/synthetic/sequence_masks_raw --backend starlinc --starlinc-dir STARLINC --group-size 30 --device cpu
```

4. Validate the target masks and split the overlays.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_20190529/synthetic/sequence --masks-dir data/ztf_20190529/synthetic/sequence_masks_raw --out-dir data/ztf_20190529/synthetic/masks_final --target-manifest data/ztf_20190529/synthetic/manifest.json --fallback none --truth-dir data/ztf_20190529/synthetic/truth_masks --min-truth-recall 0.70 --failures-dir outputs/final/synthetic/failures --success-dir outputs/final/synthetic/success --manifest-out outputs/final/synthetic/mask_validation.json
```

5. Reconstruct every accepted target and write the metrics and plots.

```bash
python -m scripts.run_synthetic --targets 20 --donors 30 --device cpu
```

### Real pipeline

The complete run for fields 382 and 590, including download, masking, reconstruction, and evaluation:

```bash
python -m scripts.run_real --field all --device cpu --download
```

Omit `--download` when the frames are already present.

Field settings:

| field | CCD | QID | filter | date | target | donors | RA | Dec |
|---|---:|---:|---|---|---|---:|---:|---:|
| 382 | 10 | 3 | zr | 2021-02-06 | `ztf_20210206553611.fits` | 4 | 266.750232 | -8.990257 |
| 590 | 5 | 2 | zr | 2020-06-20 | `ztf_20200620441331.fits` | 30 | 291.302847 | 18.443268 |

The individual stages for field 382. Change all eight variables for field 590.

1. Download and normalize the frames.

```bash
FIELD=382
TARGET=ztf_20210206553611.fits
CCD=10
QID=3
DATE=2021-02-06
RA=266.750232
DEC=-8.990257
DONORS=4
python -m scripts.download_ztf --out data/ztf_trail_${FIELD} --field ${FIELD} --ccd ${CCD} --qid ${QID} --filter zr --date ${DATE} --ra ${RA} --dec ${DEC} --cutout-arcsec 900 --source irsa
python normalize_shapes.py --frames-dir data/ztf_trail_${FIELD}/frames
```

2. Generate donor masks and the nearby five-frame target mask.

```bash
python -m scripts.make_masks --frames-dir data/ztf_trail_${FIELD}/frames --out-dir data/ztf_trail_${FIELD}/masks_raw_s0.25 --backend starlinc --starlinc-dir STARLINC --group-size 30 --scale 0.25 --device cpu
python -m scripts.make_target_mask --frames-dir data/ztf_trail_${FIELD}/frames --target data/ztf_trail_${FIELD}/frames/${TARGET} --out-dir data/ztf_trail_${FIELD}/masks_raw_s0.25 --scale 0.25 --threshold 0.5 --neighbors 4 --starlinc-dir STARLINC --device cpu
```

3. Validate the target mask and enable the Hough fallback.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_trail_${FIELD}/frames --masks-dir data/ztf_trail_${FIELD}/masks_raw_s0.25 --out-dir data/ztf_trail_${FIELD}/masks_final --target ${TARGET} --fallback hough --failures-dir outputs/final/real/field_${FIELD}/failures --manifest-out outputs/final/real/field_${FIELD}/mask_validation.json
```

4. Reconstruct the target.

```bash
python -m scripts.reconstruct --frames-dir data/ztf_trail_${FIELD}/frames --masks-dir data/ztf_trail_${FIELD}/masks_final --target data/ztf_trail_${FIELD}/frames/${TARGET} --out-dir outputs/final/real/field_${FIELD}/reconstruct --max-donors ${DONORS} --target-dilate 6
```

5. Write the real metrics and plots for every processed field.

```bash
python -m scripts.evaluate_real --root outputs/final/real --out-dir outputs/final/real
```

Synthetic outputs are under `outputs/final/synthetic`: `success/`, `failures/`, `plots/`, `targets/`, `metrics.csv`, `metrics.md`, `summary.json`, `summary_chart.png`, and `mask_validation.json`. Real outputs are under `outputs/final/real`: `field_382/`, `field_590/`, `metrics.csv`, `metrics.md`, `summary.json`, and `manifest.json` from the combined run.

## Codebase

```text
unmasking/
  config.py       pipeline and mask-validation defaults
  fits_io.py      FITS/mask I/O and robust background estimates
  stars.py        star detection, centroids, aperture photometry
  align.py        triangle descriptors, similarity RANSAC, warping
  photometry.py   per-donor brightness matching
  masks.py        dilation, Hough fallback, single-line mask validation
  fuse.py         donor rejection, sigma clipping, weighted fusion
  metrics.py      PSNR, SSIM, mean/std intensity error, star delta magnitudes
  pipeline.py     mask discovery, donor selection, and mask completeness checks
  synthetic.py    STARLINC trail injection and metadata
  plots.py        feature, match, fusion, comparison, and summary figures
  report.py       JSON/CSV/Markdown tables and donor overlay helpers
scripts/
  download_ztf.py       ZTF downloader by date
  make_synthetic.py     inject STARLINC trails and write the dataset manifest
  make_masks.py         STARLINC or Hough mask generation with downsampling
  make_target_mask.py   nearby five-frame STARLINC target mask
  validate_masks.py     single-line validation, fallback, and overlays
  reconstruct.py        one-target reconstruction and diagnostics
  evaluate_synthetic.py metrics, tables, and plots for every accepted target
  evaluate_real.py      field tables and plots
  plot_diagnostics.py   donor feature, match, and fusion panels
  run_synthetic.py      full synthetic pipeline orchestration
  run_real.py           full real pipeline orchestration
normalize_shapes.py     pad a sequence to one shape with median sky
STARLINC/               vendored STARLINC model, checkpoints, and CLI
tests/                  unit and integration tests
requirements.txt
requirements-dev.txt
pytest.ini
```

## References and data

- Kim et al., *STARLINC: Satellite Trail Artifact Removal using Inter-Frame Correlation*, ECCV 2026. Code: <https://github.com/starioKim/STARLINC>. Checkpoints are vendored under `STARLINC/checkpoints`.
- Masci et al., *The Zwicky Transient Facility: Data Processing, Products, and Archive*, PASP 131 (2018).
- Duda and Hart, *Use of the Hough transformation to detect lines and curves in pictures*, Communications of the ACM 15 (1972).
- Fischler and Bolles, *Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography*, Communications of the ACM 24 (1981).
- ZTF and IRSA: <https://irsa.ipac.caltech.edu/>. Data used: field 535, CCD 11, quadrant 3, `zr`, 2019-05-29, 142 exposures; field 382, CCD 10, quadrant 3, `zr`, 2021-02-06; field 590, CCD 5, quadrant 2, `zr`, 2020-06-20.
