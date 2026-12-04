# Unmasking the Sky

This project reconstructs the pixels hidden by satellite trails in ZTF astronomy images.
STARLINC supplies the trail mask, stars supply the alignment, clean stars supply the per-donor brightness scale, and a sigma-clipped inverse-variance mean fills the hole with a per-pixel confidence map.
The synthetic pipeline injects STARLINC-style trails into a subset of 142 real frames and measures PSNR, SSIM, mean/std intensity error, recovered flux, and star brightness.
The real pipeline runs the same method on fields 382 and 590 as a visual generalization check.

## Running the project

### Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e STARLINC
```

Run every command from the repository root. Scripts are invoked as modules so imports resolve without a package install.

### Synthetic pipeline

The sequence is ZTF field 535, CCD 11, quadrant 3, filter `zr`, 2019-05-29. It has 142 consecutive exposures.

1. Download and normalize the frames.

```bash
python -m scripts.download_ztf --out data/ztf_20190529 --cutout-arcsec 600 --source irsa
python normalize_shapes.py --frames-dir data/ztf_20190529/frames
```

2. Generate STARLINC trails on a subset and record the clean image, damaged image, truth mask, and nearby donors.

```bash
python -m scripts.make_synthetic --frames-dir data/ztf_20190529/frames --out-dir data/ztf_20190529/synthetic --targets 20 --donors 30 --seed 11
```

3. Run STARLINC on the complete temporally ordered synthetic sequence. The sequence contains the damaged targets at their original time positions and clean neighbours everywhere else.

```bash
python -m scripts.make_masks --frames-dir data/ztf_20190529/synthetic/sequence --out-dir data/ztf_20190529/synthetic/sequence_masks_raw --backend starlinc --starlinc-dir STARLINC --group-size 30 --device cpu
```

4. Validate the target masks, store STARLINC overlays for passing targets under `success` and rejected ones under `failures`, and reject targets whose final mask covers less than 70% of the known trail.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_20190529/synthetic/sequence --masks-dir data/ztf_20190529/synthetic/sequence_masks_raw --out-dir data/ztf_20190529/synthetic/masks_final --target-manifest data/ztf_20190529/synthetic/manifest.json --fallback none --truth-dir data/ztf_20190529/synthetic/truth_masks --min-truth-recall 0.70 --failures-dir outputs/final/synthetic/failures --success-dir outputs/final/synthetic/success --manifest-out outputs/final/synthetic/mask_validation.json
```

Step 4 also saves the raw STARLINC and final mask for every target under `data/ztf_20190529/synthetic/masks_final/target_masks`, including rejected targets.

5. Reconstruct every accepted target and write the metrics table, summary chart, and plots for every accepted target.

```bash
python -m scripts.run_synthetic --targets 20 --donors 30 --device cpu
```

To run the entire synthetic pipeline from download through report in one command:

```bash
python -m scripts.run_synthetic --targets 20 --donors 30 --device cpu --download --rebuild-synthetic
```

The runner validates the masks, reconstructs every accepted target under `outputs/final/synthetic/targets`, and writes plots for every accepted target under `outputs/final/synthetic/plots`. To inspect one target manually, use an accepted stem such as `ztf_20190529355775`:

```bash
python -m scripts.reconstruct --frames-dir data/ztf_20190529/frames --masks-dir data/ztf_20190529/synthetic/masks_final --target data/ztf_20190529/synthetic/damaged/ztf_20190529355775.fits --target-mask data/ztf_20190529/synthetic/masks_final/ztf_20190529355775.fits --exclude-stem ztf_20190529355775 --out-dir outputs/final/synthetic/targets/ztf_20190529355775 --max-donors 30 --target-dilate 2
```

### Real pipeline

The real targets are field 382 (2021-02-06, `ztf_20210206553611`) and field 590 (2020-06-20, `ztf_20200620441331`).

| field | CCD | QID | filter | date | target exposure |
|---|---:|---:|---|---|---|
| 382 | 10 | 3 | zr | 2021-02-06 | `ztf_20210206553611` |
| 590 | 5 | 2 | zr | 2020-06-20 | `ztf_20200620441331` |

Field 382 exposures are about 4.5 minutes apart; the downloader keeps the five-exposure group with a 600-second sequence gap.

1. Download and normalize one field.

```bash
python -m scripts.download_ztf --out data/ztf_trail_382 --field 382 --ccd 10 --qid 3 --filter zr --date 2021-02-06 --ra 266.750232 --dec -8.990257 --cutout-arcsec 900 --source irsa
python normalize_shapes.py --frames-dir data/ztf_trail_382/frames
```

Use the field settings in `scripts/run_real.py` for the other field.

2. Run STARLINC on the field for donor masks, then build a nearby 5-frame target mask at the field scale.

```bash
python -m scripts.make_masks --frames-dir data/ztf_trail_382/frames --out-dir data/ztf_trail_382/masks_raw_s0.25 --backend starlinc --starlinc-dir STARLINC --group-size 30 --scale 0.25 --device cpu
python -m scripts.make_target_mask --frames-dir data/ztf_trail_382/frames --target data/ztf_trail_382/frames/ztf_20210206553611.fits --out-dir data/ztf_trail_382/masks_raw_s0.25 --scale 0.25 --threshold 0.5 --neighbors 4 --starlinc-dir STARLINC --device cpu
```

3. Validate the target mask, write failure overlays, and fall back to Hough only when STARLINC fails. The validated target masks are also saved under `masks_final/target_masks`.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_trail_382/frames --masks-dir data/ztf_trail_382/masks_raw_s0.25 --out-dir data/ztf_trail_382/masks_final --target ztf_20210206553611.fits --fallback hough --failures-dir outputs/final/real/field_382/failures --manifest-out outputs/final/real/field_382/mask_validation.json
```

4. Reconstruct the target.

```bash
python -m scripts.reconstruct --frames-dir data/ztf_trail_382/frames --masks-dir data/ztf_trail_382/masks_final --target data/ztf_trail_382/frames/ztf_20210206553611.fits --out-dir outputs/final/real/field_382/reconstruct --max-donors 4 --target-dilate 6
```

5. Write the real tables and the four required plots under `outputs/final/real/field_###/plots` for both fields.

```bash
python -m scripts.evaluate_real --root outputs/final/real --out-dir outputs/final/real
```

The whole two-field real pipeline can be run in one command:

```bash
python -m scripts.run_real --field all --download --device cpu
```

Outputs are under `outputs/final/synthetic` and `outputs/final/real`. Passing STARLINC mask overlays are under `outputs/final/synthetic/success`; rejected targets are under `outputs/final/synthetic/failures`. Plots for every accepted target are under `outputs/final/synthetic/plots`, while reconstruction data stays under `outputs/final/synthetic/targets`. Real plots are under `outputs/final/real/field_###/plots`. Fusion plots draw four half-alpha donor crops around the edges, each cropped to overlap 33% of the reference. The center is an equal-weight blend of only the donor crops covering each pixel, so all four contribute only in the central overlap. The donor outlines are labeled D1 to D4 and drawn over the complete composite. The synthetic comparison puts the clean original, STARLINC-masked image, and reconstruction in the top row, with the two difference maps below. The real comparison shows the original field, STARLINC-masked image, and reconstruction. The current runs use STARLINC masks from nearby temporal windows and per-field downsampling; the Hough fallback remains available but is not used by the two current real targets. Bright real trails still leave a dark band because the satellite scattered-light halo is absent from the clean donors.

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
  pipeline.py     sequence loading, target lookup, donor selection
  synthetic.py    STARLINC trail injection and metadata
  plots.py        mask, feature, match, fusion, comparison, and summary figures
  report.py       JSON/CSV/Markdown tables and donor overlay helpers
scripts/
  download_ztf.py       ZTF downloader by date or explicit exposure list
  make_synthetic.py     inject STARLINC trails and write the dataset manifest
  make_masks.py         STARLINC or Hough mask generation with optional downsampling
  make_target_mask.py   nearby 5-frame STARLINC target mask and line completion
  validate_masks.py     single-line validation, fallback, failure overlays
  reconstruct.py        one-target reconstruction and diagnostics
  evaluate_synthetic.py metrics, tables, and plots for every accepted target
  evaluate_real.py      two-field tables and plots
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

- Kim et al., *STARLINC: Satellite Trail Artifact Removal using Inter-Frame Correlation*, ECCV 2026. Code: <https://github.com/starioKim/STARLINC>. Checkpoints used here are vendored under `STARLINC/checkpoints`.
- ZTF and IRSA: <https://irsa.ipac.caltech.edu/>. Data used: field 535, CCD 11, quadrant 3, `zr`, 2019-05-29, 142 exposures; field 382, CCD 10, quadrant 3, `zr`, 2021-02-06; field 590, CCD 5, quadrant 2, `zr`, 2020-06-20.
- Beroiz, Cabral, Sanchez, *Astroalign: A Python module for astronomical image registration*, Astronomy and Computing 32 (2020).
- Graham et al., *The Zwicky Transient Facility: Science Objectives*, PASP 131 (2019).
- Mróz et al., *Impact of the SpaceX Starlink Satellites on the Zwicky Transient Facility Survey Observations*, ApJL 924 (2022).
