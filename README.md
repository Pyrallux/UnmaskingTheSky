# Unmasking the Sky

This project reconstructs the pixels hidden by satellite trails in ZTF astronomy images.
STARLINC supplies the trail mask, stars supply the alignment, clean stars supply the per-donor brightness scale, and a sigma-clipped inverse-variance mean fills the hole with a per-pixel confidence map.
The synthetic pipeline injects STARLINC-style trails into a subset of 142 real frames and measures PSNR, SSIM, mean/std intensity error, recovered flux, and star brightness.
The real pipeline runs the same method on fields 382, 834, 590, and 420 as a visual generalization check.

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
python -m scripts.download_ztf --out data/ztf_20190529 --cutout-arcsec 600 --source skyvision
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

4. Validate the target masks, store STARLINC failures with overlays, fall back to Hough, and reject targets whose final mask covers less than 70% of the known trail.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_20190529/synthetic/sequence --masks-dir data/ztf_20190529/synthetic/sequence_masks_raw --out-dir data/ztf_20190529/synthetic/masks_final --target-manifest data/ztf_20190529/synthetic/manifest.json --fallback hough --truth-dir data/ztf_20190529/synthetic/truth_masks --min-truth-recall 0.70 --failures-dir outputs/final/synthetic/failures --manifest-out outputs/final/synthetic/mask_validation.json
```

5. Reconstruct each accepted target. The donor masks come from the same sequence run, and the clean original with the same stem is excluded from the donor pool.

```bash
python -m scripts.reconstruct --frames-dir data/ztf_20190529/frames --masks-dir data/ztf_20190529/synthetic/masks_final --target data/ztf_20190529/synthetic/damaged/ztf_20190529399456.fits --target-mask data/ztf_20190529/synthetic/masks_final/ztf_20190529399456.fits --exclude-stem ztf_20190529399456 --out-dir outputs/final/synthetic/targets/ztf_20190529399456 --max-donors 30 --target-dilate 2
```

Repeat the reconstruction for each accepted target in `outputs/final/synthetic/mask_validation.json`.

6. Write the metrics table, summary chart, and the three required example panels.

```bash
python -m scripts.evaluate_synthetic --manifest data/ztf_20190529/synthetic/manifest.json --reconstructions-dir outputs/final/synthetic/targets --out-dir outputs/final/synthetic --examples 3 --seed 11
```

The whole synthetic pipeline can be run in one command:

```bash
python -m scripts.run_synthetic --targets 20 --donors 30 --device cpu
```

### Real pipeline

The real targets are field 382 (2021-02-06, `ztf_20210206553611`), field 834 (2020-07-10, `ztf_20200710426285`), field 590 (2020-06-20, `ztf_20200620441331`), and field 420 (`ztf_20191214545683`).

| field | CCD | QID | filter | date | target exposure |
|---|---:|---:|---|---|---|
| 382 | 10 | 3 | zr | 2021-02-06 | `ztf_20210206553611` |
| 834 | 13 | 2 | zr | 2020-07-10 | `ztf_20200710426285` |
| 590 | 5 | 2 | zr | 2020-06-20 | `ztf_20200620441331` |
| 420 | 14 | 1 | zg | multi-night | `ztf_20191214545683` |

Field 420 uses 30 field-420 frames from different nights as its donor pool; `scripts/run_real.py` downloads them by explicit exposure name.

1. Download and normalize one field.

```bash
python -m scripts.download_ztf --out data/ztf_trail_382 --field 382 --ccd 10 --qid 3 --filter zr --date 2021-02-06 --ra 266.750232 --dec -8.990257 --cutout-arcsec 900 --source irsa
python normalize_shapes.py --frames-dir data/ztf_trail_382/frames
```

Use the field settings in `scripts/run_real.py` for the other three fields.

2. Run STARLINC on the field.

```bash
python -m scripts.make_masks --frames-dir data/ztf_trail_382/frames --out-dir data/ztf_trail_382/masks_raw --backend starlinc --starlinc-dir STARLINC --group-size 30 --device cpu
```

3. Validate the target mask, write failure overlays, and fall back to Hough only when STARLINC fails.

```bash
python -m scripts.validate_masks --frames-dir data/ztf_trail_382/frames --masks-dir data/ztf_trail_382/masks_raw --out-dir data/ztf_trail_382/masks_final --target ztf_20210206553611.fits --fallback hough --failures-dir outputs/final/real/field_382/failures --manifest-out outputs/final/real/field_382/mask_validation.json
```

4. Reconstruct the target.

```bash
python -m scripts.reconstruct --frames-dir data/ztf_trail_382/frames --masks-dir data/ztf_trail_382/masks_final --target data/ztf_trail_382/frames/ztf_20210206553611.fits --out-dir outputs/final/real/field_382/reconstruct --max-donors 4 --target-dilate 6
```

5. Write the real tables and the four required panels for all four fields.

```bash
python -m scripts.evaluate_real --root outputs/final/real --out-dir outputs/final/real
```

The whole four-field real pipeline can be run in one command:

```bash
python -m scripts.run_real --field all --download --device cpu
```

Outputs are under `outputs/final/synthetic` and `outputs/final/real`. Rejected masks and their overlays are under the `failures` directories. On the current runs the STARLINC masks fail the single-line checks, so the Hough fallback supplies the final masks; bright real trails also leave a dark band because the satellite scattered-light halo is absent from the clean donors.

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
  make_masks.py         STARLINC or Hough mask generation
  validate_masks.py     single-line validation, fallback, failure overlays
  reconstruct.py        one-target reconstruction and diagnostics
  evaluate_synthetic.py metrics, tables, and three example panels
  evaluate_real.py      four-field tables and panels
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
- ZTF and IRSA: <https://irsa.ipac.caltech.edu/>. Data used: field 535, CCD 11, quadrant 3, `zr`, 2019-05-29, 142 exposures; field 382, CCD 10, quadrant 3, `zr`, 2021-02-06; field 834, CCD 13, quadrant 2, `zr`, 2020-07-10; field 590, CCD 5, quadrant 2, `zr`, 2020-06-20; field 420, CCD 14, quadrant 1, `zg`, 30 field frames with target exposure 2019-12-14.
- Beroiz, Cabral, Sanchez, *Astroalign: A Python module for astronomical image registration*, Astronomy and Computing 32 (2020).
- Graham et al., *The Zwicky Transient Facility: Science Objectives*, PASP 131 (2019).
- Mróz et al., *Impact of the SpaceX Starlink Satellites on the Zwicky Transient Facility Survey Observations*, ApJL 924 (2022).
