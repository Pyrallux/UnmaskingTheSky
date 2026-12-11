# Unmasking the Sky

Reproduction instructions for **Unmasking the Sky: Recovering Lost Starlight
from Satellite Trails in Astronomy Images**.

The repository contains two independent experiments:

- **Synthetic:** 20 injected trails in a 142-frame ZTF field 535 sequence;
  11 targets pass mask validation; 30 donor frames per target from the original
  sequence.
- **Real:** ZTF field 382 with 4 donors and field 590 with 30 donors.

All commands are bash and must be run from the repository root. `data/` and
`outputs/` are gitignored; a clean checkout contains neither.

## 1. Requirements

- Python 3.10 or newer.
- About 3 GB for the FITS frames and generated outputs, plus space for PyTorch
  in the virtual environment.
- Internet access to IRSA for the downloads.
- CPU is sufficient. The recorded results use `--device cpu`; `--device cuda`
  is faster but may differ in the last decimal digits.

## 2. Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e STARLINC
```

`pip install -e STARLINC` installs the vendored STARLINC package and its
dependencies, including PyTorch. The pretrained checkpoints are already in
`STARLINC/checkpoints`; no checkpoint download is needed.

## 3. Reproduce all results

Run these two commands from a clean checkout. They download the data, run
STARLINC, reconstruct every accepted target, evaluate, and write the plots.

```bash
python -m scripts.run_synthetic \
  --data-dir data/ztf_20190529 \
  --out-dir outputs/final/synthetic \
  --targets 20 \
  --donors 30 \
  --seed 11 \
  --threshold 0.5 \
  --fallback none \
  --device cpu \
  --download \
  --rebuild-synthetic

python -m scripts.run_real \
  --field all \
  --device cpu \
  --download \
  --out-dir outputs/final/real
```

Notes:

- Omit `--download` if the FITS frames are already present.
- Omit `--rebuild-synthetic` to reuse an existing synthetic sequence and masks.
- `run_real` reads and writes `data/ztf_trail_382` and `data/ztf_trail_590`
  directly; those paths are not configurable.
- To rerun one real field only:

```bash
python -m scripts.run_real --field 382 --device cpu --download --out-dir outputs/final/real
python -m scripts.run_real --field 590 --device cpu --download --out-dir outputs/final/real
```

A single-field run overwrites the combined real `metrics.csv` and `summary.json`
with that field only; use `--field all` to regenerate both.

## 4. Expected results

After both commands finish, the paper's tables should be reproduced.

### Synthetic (Table 2)

| Quantity | Expected value |
|---|---|
| Accepted targets | 11 of 20 |
| MSD | +0.2689 ADU, sample SD 1.9508 |
| SSIM | 0.99047, sample SD 0.00336 |
| Mean in-hole confidence | 0.95089, sample SD 0.00835 |
| STARLINC-only baseline MSD | 69.3539 ADU, sample SD 4.8531 |
| STARLINC-only baseline SSIM | 0.41988, sample SD 0.03296 |

Rounded for the paper: `+0.27 ± 1.95`, `0.990 ± 0.003`, `0.951 ± 0.008`;
baseline `69.35 ± 4.85`, `0.420 ± 0.033`.

### Real (Table 3)

| Field | Hole pixels | Filled pixels | Mean confidence |
|---|---:|---:|---:|
| 382 | 19,479 | 19,479 | 0.59666 |
| 590 | 30,098 | 30,094 | 0.95796 |

## 5. Verify

Check the synthetic target validation counts:

```bash
python -c "import json; d=json.load(open('outputs/final/synthetic/mask_validation.json')); print(len(d['accepted_targets']), len(d['failed_targets']))"
# 11 9
```

Check the synthetic reconstruction metrics:

```bash
python - <<'PY'
import csv, os
import numpy as np
from astropy.io import fits

rows = list(csv.DictReader(open("outputs/final/synthetic/metrics.csv")))
msd = [float(r["difference_mean"]) for r in rows]
ssim = [float(r["ssim"]) for r in rows]
conf = []
for row in rows:
    target_dir = os.path.join("outputs/final/synthetic/targets", row["target"])
    hole = fits.getdata(os.path.join(target_dir, "hole.fits")) > 0.5
    conf.append(fits.getdata(os.path.join(target_dir, "confidence.fits"))[hole].mean())

print("targets", len(rows))
print("MSD", float(np.mean(msd)), float(np.std(msd, ddof=1)))
print("SSIM", float(np.mean(ssim)), float(np.std(ssim, ddof=1)))
print("Confidence", float(np.mean(conf)), float(np.std(conf, ddof=1)))
PY
```

Expected:

```text
targets 11
MSD 0.26887671784921124 1.9508254820150228
SSIM 0.9904729398814115 0.003363261412200828
Confidence 0.9508858 0.008348883
```

Check the real fields:

```bash
python -c "import json; s=json.load(open('outputs/final/real/summary.json')); print([(f['field'], f['hole_pixels'], f['filled_pixels'], round(f['mean_confidence'], 5)) for f in s['fields']])"
# [('382', 19479, 19479, 0.59666), ('590', 30098, 30094, 0.95796)]
```

### Baseline row (Table 2)

`evaluate_synthetic.py` emits the reconstruction rows, not the STARLINC-only
baseline. The baseline is the damaged image with the STARLINC mask set to zero,
evaluated on the same 2-pixel hole. This reproduces it:

```bash
python - <<'PY'
import json, os
import numpy as np
from astropy.io import fits
from unmasking.metrics import ssim_in_mask

def resolve(path):
    path = path.replace("\\", "/")
    marker = "/UnmaskingTheSky/"
    return path.split(marker, 1)[1] if marker in path else path

manifest = json.load(open("data/ztf_20190529/synthetic/manifest.json"))
validation = json.load(open("outputs/final/synthetic/mask_validation.json"))
msd, ssim = [], []
for target in manifest["targets"]:
    stem = target["stem"]
    if stem not in validation["accepted_targets"]:
        continue
    clean = fits.getdata(resolve(target["clean"]))
    damaged = fits.getdata(resolve(target["damaged"]))
    record = next(
        r for r in validation["records"]
        if r["target"] and r["frame"].replace("\\", "/").endswith(stem + ".fits")
    )
    mask = fits.getdata(resolve(record["starlinc_mask"])) > 0.5
    hole = fits.getdata(
        os.path.join("outputs/final/synthetic/targets", stem, "hole.fits")
    ) > 0.5
    masked = damaged.copy()
    masked[mask] = 0
    msd.append(float(np.mean(clean[hole] - masked[hole])))
    ssim.append(ssim_in_mask(clean, masked, hole))
print("baseline MSD", float(np.mean(msd)), float(np.std(msd, ddof=1)))
print("baseline SSIM", float(np.mean(ssim)), float(np.std(ssim, ddof=1)))
PY
```

Expected:

```text
baseline MSD 69.35386761752042 4.85305475543015
baseline SSIM 0.41987538066777313 0.03296357628647602
```

If a value does not match:

- Wrong accepted-target count: confirm `--seed 11`, `--threshold 0.5`,
  full-resolution synthetic masks, and `--device cpu`.
- Wrong real hole size: confirm `--scale 0.25`, `--target-dilate 6`, and the
  exact target filenames.
- Negative synthetic MSD: the outputs are from before the MSD sign fix; rerun
  the synthetic evaluation.

## 6. Exact protocol details

These settings are what produce the reported numbers. Changing them changes the
results.

### Synthetic experiment

- Field 535, CCD 11, quadrant 3, filter `zr`, 2019-05-29.
- 142 exposures, 600-arcsec cutouts, 30-second integrations, 594×594 pixels.
- 20 targets selected evenly across the 142 frames; `--seed 11` controls trail
  injection.
- 30 donors per target, chosen by temporal proximity.
- STARLINC masks on the full-resolution synthetic sequence, 30-frame groups,
  threshold 0.5.
- Target masks accepted only if they pass the single-line mask check and truth
  recall is at least 0.70.
- Reconstruction: `--min-donors 3`, `--target-dilate 2`, `--donor-dilate 2`,
  3-sigma clipping.
- **The synthetic reconstruction uses the original 142-frame sequence in
  `data/ztf_20190529/frames` as donors**, not the synthetically damaged frames.
  This is the recorded configuration. Changing the donor directory used by
  `scripts/run_synthetic.py` (currently `paths.frames`) to the synthetic
  sequence changes the donor set and metrics.

### Real experiment

| Field | CCD | QID | Filter | Date | Target | Donors |
|---|---:|---:|---|---|---|---:|
| 382 | 10 | 3 | `zr` | 2021-02-06 | `ztf_20210206553611.fits` | 4 |
| 590 | 5 | 2 | `zr` | 2020-06-20 | `ztf_20200620441331.fits` | 30 |

- 900-arcsec cutouts; field 382 has 5 frames (833×890), field 590 has 131
  frames (890×890).
- Donor masks: STARLINC at 0.25 scale, 30-frame groups, threshold 0.5.
- Target mask: STARLINC on the target plus four neighboring frames (5-frame
  group), 0.25 scale.
- Mask validation uses the Hough fallback; the recorded runs did not trigger it
  for these two fields.
- Reconstruction: `--min-donors 3`, `--target-dilate 6`, `--donor-dilate 2`,
  3-sigma clipping. The 6-pixel dilation is why the real holes are 19,479 and
  30,098 pixels.
- Donor counts are 4/4 for field 382 and 30/30 for field 590.

### Metric conventions

- MSD is `mean(clean − reconstructed)`; positive means the reconstruction is
  darker. This is the sign used by `unmasking/metrics.py` and `summary.json`.
- Table 2 reports **sample SD** (`ddof=1`); `summary.json` uses population SD.
  The verification script above prints sample SD.
- SSIM uses the 7×7 window and the robust 0.1st–99.9th percentile range of the
  clean reference.
- Synthetic target dilation is 2 pixels; real target dilation is 6 pixels.

## 7. Data

All data are public ZTF science images downloaded from IRSA. The exact queries
are recorded in:

- `data/ztf_20190529/manifest.json` (synthetic sequence)
- `data/ztf_trail_382/manifest.json`
- `data/ztf_trail_590/manifest.json`

The downloads use:

```text
Synthetic: field 535, CCD 11, Q3, zr, 2019-05-29, 600 arcsec cutout
Field 382: field 382, CCD 10, Q3, zr, 2021-02-06, 900 arcsec cutout
Field 590: field 590, CCD 5,  Q2, zr, 2020-06-20, 900 arcsec cutout
```

If the archive is unavailable, the manifests contain the exact FITS URLs.

## 8. Repository layout

```text
unmasking/          core alignment, photometry, fusion, metrics, plotting
scripts/            downloads, mask generation, reconstruction, evaluation
STARLINC/           vendored STARLINC model, checkpoints, and CLI
normalize_shapes.py pad a sequence to one shape with median sky
requirements.txt    runtime dependencies
data/               downloaded frames and intermediate masks (gitignored)
outputs/final/      synthetic and real results (gitignored)
```

Key output files:

```text
outputs/final/synthetic/mask_validation.json
outputs/final/synthetic/metrics.csv
outputs/final/synthetic/summary.json
outputs/final/synthetic/summary_chart.png
outputs/final/synthetic/targets/<stem>/
outputs/final/real/manifest.json
outputs/final/real/metrics.csv
outputs/final/real/summary.json
outputs/final/real/field_382/
outputs/final/real/field_590/
```

## 9. Citations

- Kim et al., *STARLINC: Satellite Trail Artifact Removal using Inter-Frame
  Correlation*, ECCV 2026. Code: <https://github.com/starioKim/STARLINC>.
- Masci et al., *The Zwicky Transient Facility: Data Processing, Products, and
  Archive*, PASP 131 (2018).
- ZTF/IRSA: <https://irsa.ipac.caltech.edu/>.
