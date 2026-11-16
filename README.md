# Unmasking the Sky

Recover the pixels a satellite trail destroyed, using the neighbouring exposures that
still contain them.

This repository implements the five-step pipeline from the project proposal:

1. **Align** each neighbour to the damaged frame with star features, triangle
   invariants, RANSAC, and a similarity transform.
2. **Match brightness** with a single multiplicative scale fitted on stars clean in
   both frames.
3. **Reject contaminated donors** with the dilated trail mask, saturation, and frame
   edges.
4. **Fill the hole** with a sigma-clipped, inverse-variance weighted mean of the
   surviving donor pixels.
5. **Report confidence** from the surviving donor count, their spread, and the local
   background.

The output is a repaired image plus per-pixel confidence, sigma, and donor-count maps.
The implementation uses the detect → describe → match → robust-fit structure from the
course feature-matching assignment, with star geometry replacing SIFT appearance, and
the same warp-and-stack idea as the panorama assignment.

The evaluation asks whether a star's **brightness** survives, not whether a predicted
mask overlaps a trail. A pixel-accurate hole that silently changes a star's magnitude
is a failure.

---

## Repository layout

```
unmasking/
  align.py        triangle invariants, similarity RANSAC, warping
  config.py       pipeline defaults and proposal thresholds
  fits_io.py      FITS/mask I/O and robust background estimates
  fuse.py         mask-aware donor rejection and sigma-clipped fusion
  masks.py        mask dilation, Hough fallback
  metrics.py      PSNR/SSIM in the hole, flux recovery, delta-mag, coverage
  photometry.py   per-donor brightness matching
  pipeline.py     sequence loading, held-out reference photometry
  stars.py        star detection, centroids, aperture photometry
  synthetic.py    injected trails and an offline demo sequence
scripts/
  download_ztf.py       IRSA ZTF downloader (cutouts or full quadrants)
  make_masks.py         STARLINC wrapper, Hough fallback, empty masks
  check_sequence.py     alignment residual, scale scatter, donor coverage
  make_stack.py         aligned median stack (diagnostic and baseline)
  fits_to_png.py        view FITS frames/masks with an astronomy stretch
  visualize_alignment.py star matches, red/green overlay, reconstruction path
  reconstruct.py        reconstruct one target from a frames directory
  evaluate_synthetic.py injected-trail pixel/photometric evaluation
  evaluate_real.py      held-out reference-pool star photometry
  make_demo_sequence.py offline FITS sequence for tests/demos
tests/
  test_core.py
pytest.ini
requirements.txt
```

Data and outputs are not committed; `.gitignore` excludes `data/` and `outputs/`. There
is no `pyproject.toml` and no editable install; `pytest.ini` is the only test path
configuration.

---

## Install

Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, use this once for the current
session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

There is no `pyproject.toml` and no editable install. Run the scripts from the repo
root; `pytest.ini` puts the repo root on `sys.path` for the tests.

`opencv-python-headless` is enough; no GUI is used.

---

## Viewing FITS frames

A `.fits` file is a container, not an 8-bit image format. In this project a science
frame is a 2D `float32` array of raw counts (ADU) in the primary HDU; a trail mask is
a 2D `uint8` array of 0/1 in the primary HDU. They are images, but a normal image
viewer usually renders them black because the display range is dominated by the
brightest star cores. You need a stretch.

The repo includes a converter:

```powershell
# one frame, default 0.5-99.5 percentile stretch
python scripts\fits_to_png.py data\ztf_20190529\frames\ztf_20190529405336.fits

# a whole directory, asinh stretch (better for bright star cores)
python scripts\fits_to_png.py data\ztf_20190529\frames --out outputs\fits_preview --stretch asinh

# damaged frame with the trail mask overlaid in colour
python scripts\fits_to_png.py frame.fits --mask frame_mask.fits --out outputs\fits_preview\frame_with_mask.png

# a 0/1 mask on its own
python scripts\fits_to_png.py frame_mask.fits --binary --out outputs\fits_preview\frame_mask.png
```

Options:

| option | meaning |
|---|---|
| `--stretch percentile` | 0.5–99.5 percentile by default; good general view |
| `--stretch zscale` | IRAF zscale; the usual astronomy default |
| `--stretch asinh` | compresses bright cores, keeps faint stars visible |
| `--stretch log` | log stretch |
| `--stretch linear` | raw linear range; usually mostly black |
| `--percentiles LOW HIGH` | change the percentile stretch |
| `--mask PATH` | overlay a binary mask in colour |
| `--binary` | render a 0/1 mask as black/white |
| `--hdu N` | read a different HDU (default 0) |

The pipeline already writes stretched previews: `reconstruct.py` writes
`preview.png`, and `evaluate_synthetic.py` writes one diagnostic PNG per trial.

For interactive astronomy viewing, use **SAOImage DS9** (`ds9 frame.fits`, then
`Scale > ZScale` and `Scale > Asinh`) or **fv**. `ds9` understands the FITS WCS and
lets you zoom into the 2–3 pixel star PSFs. ImageMagick/PIL do not read FITS without
a plugin, so convert to PNG first.

Minimal Python equivalent:

```python
import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

data = fits.getdata("frame.fits").astype(float)
lo, hi = np.percentile(data, [0.5, 99.5])
plt.imshow(data, cmap="gray", vmin=lo, vmax=hi, origin="lower")
plt.axis("off")
plt.savefig("frame.png", dpi=150, bbox_inches="tight")
```

---

## Quick start: offline demo (no network, no STARLINC)

The demo sequence has real star PSFs, sub-pixel drift, field rotation, transparency
variation, and noise, but synthetic stars. It is a smoke test, **not** a scientific
result.

```powershell
python scripts\make_demo_sequence.py --out data\demo --frames 24 --size 512
python scripts\evaluate_synthetic.py --frames-dir data\demo\frames --masks-dir data\demo\masks --out-dir outputs\demo_synthetic --trials 3
```

The script injects a trail of known peak brightness through a bright star, repairs it
with the other 23 frames as donors, and writes `summary.json`, per-trial JSON, and a
six-panel diagnostic PNG.

Expected behaviour on the demo: the hole is filled, the trail flux is recovered, and
the median `Δm` of crossed stars is a few thousandths of a magnitude. The exact
numbers depend on the random seed.

---

## Fast real-data subset (under 10 minutes)

This uses **real ZTF cutouts**, not the synthetic demo. It downloads the first 12
exposures of the verified night, makes fast fallback masks, checks alignment, and runs
a guaranteed injected-trail reconstruction on real pixels and real donors.

```powershell
$Data = "data\ztf_small"
$Out = "outputs\ztf_small"

# 12 x 600-arcsec cutouts, about 15 MB total.
# The default --source skyvision reads the nightly observation log, so it does
# not depend on IRSA's slow metadata-search endpoint.
python scripts\download_ztf.py --out $Data --cutout-arcsec 600 --limit 12 --source skyvision

# Fast masks without PyTorch. Replace with the STARLINC command below for a
# science-grade mask.
python scripts\make_masks.py --frames-dir "$Data\frames" --out-dir "$Data\masks" --backend hough
$Masks = "$Data\masks"

# Alignment, brightness-scale, and donor-coverage check
python scripts\check_sequence.py --frames-dir "$Data\frames" --masks-dir $Masks --reference-index 0 --out "$Out\sequence_check.json"

# A guaranteed visible result: real ZTF pixels and real donors, with a known trail
python scripts\visualize_alignment.py --frames-dir "$Data\frames" --masks-dir $Masks --inject-trail --donors 3 --out-dir "$Out\alignment"

# Exact synthetic tier: 3 injected trails, real noise and PSF
python scripts\evaluate_synthetic.py --frames-dir "$Data\frames" --masks-dir $Masks --out-dir "$Out\synthetic" --trials 3 --max-donors 11

# Only if one of the first 6 frames actually contains a real trail:
python scripts\evaluate_real.py --frames-dir "$Data\frames" --masks-dir $Masks --out-dir "$Out\real" --repair-end 6 --max-targets 1 --max-donors 5 --max-reference 6
```

What you get:

- `outputs\ztf_small\alignment\04_star_zoom.png` — a real ZTF star before/after repair
- `outputs\ztf_small\alignment\03_reconstruction_path.png` — the full path
- `outputs\ztf_small\synthetic\summary.json` — PSNR, recovered flux, `Δm`, confidence
- `outputs\ztf_small\sequence_check.json` — alignment residual, scale scatter, donor coverage

Approximate timing on a laptop:

| step | time |
|---|---|
| download 12 cutouts | 1–3 min (network-bound) |
| Hough masks | < 10 s |
| sequence check | < 20 s |
| alignment figure | ~15 s |
| 3 synthetic trials | 30–60 s |
| 1 real target | ~10–20 s |

That is roughly 3–5 minutes, leaving room for a slower IRSA connection.

The first 12 frames may contain no real satellite trail. If `evaluate_real.py`
reports that no repair-pool frame has a trail, that is expected: use the injected-trail
path above, or download more frames / the full 142-frame sequence.

A 12-frame, 300-arcsec test run of this exact path aligned 11 real ZTF donors at a
median residual of 0.029 px and 1.3% brightness-scale scatter. Three injected trails
gave PSNR 36.5 dB and SSIM 0.996 in the hole, recovered flux 1.000, median crossed-star
`Δm` 0.013 mag (95th percentile 0.022), and confidence coverage 0.71 at 1σ and 0.95 at
2σ. The Hough masks found no real trail in those 12 frames, which is why the
injected-trail path is the reliable quick result.

For a science-grade mask on the subset, install STARLINC and replace the mask step:

```powershell
python scripts\make_masks.py --frames-dir "$Data\frames" --out-dir "$Data\masks_starlinc" --backend starlinc --starlinc-dir ..\STARLINC --group-size 12 --device cpu
$Masks = "$Data\masks_starlinc"
```

STARLINC zero-pads shorter sequences; on CPU expect a few extra minutes, still within
the 10-minute target on a 12-frame subset.

---

## Real data: the verified ZTF sequence

The proposal's sequence is ZTF field **535**, CCD **11**, quadrant **3**, filter
**zr**, on **2019-05-29**: 142 consecutive 30 s exposures at ~39 s cadence, pointing
drift below 0.01°. IRSA serves the images and arbitrary cutouts over HTTP with no
login.

### 1. Download

```powershell
python scripts\download_ztf.py --out data\ztf_20190529 --cutout-arcsec 600 --source skyvision
```

Defaults match the verified sequence (`--ra 255.8535 --dec 12.0503 --field 535
--ccd 11 --qid 3 --filter zr --date 2019-05-29`). The default `--source skyvision`
reads the nightly ZTF queue log from `skyvision.caltech.edu` to get the exact
exposure names, then downloads each cutout from the IRSA data endpoint. This avoids
the IRSA metadata search, which is frequently slow or unreachable; use
`--source irsa` only if you specifically want the search API. A 600-arcsec cutout is
~593×593 px and ~1.2 MB, so the 142-frame sequence is ~170 MB instead of ~5.3 GB. Use
`--cutout-arcsec 0` for full 3072×3072 quadrants.

Outputs:

```
data\ztf_20190529\
  frames\ztf_20190529355775.fits ...
  manifest.csv
  manifest.json
```

IRSA returns cutouts gzipped whether or not you ask; the downloader checks the magic
bytes and writes a plain `.fits`.

### 2. Trail masks with STARLINC

The released STARLINC model is the proposal's detector. It is not vendored here
because it has its own PyTorch environment and checkpoints.

```powershell
git clone https://github.com/starioKim/STARLINC.git ..\STARLINC
Push-Location ..\STARLINC
python -m pip install -r requirements.txt
python -m pip install astropy
python -m pip install .
Pop-Location
```

`pip install .` is a normal wheel install, not an editable/egg install.

Then run it in 30-frame groups, matching its training assumption:

```powershell
python scripts\make_masks.py --frames-dir data\ztf_20190529\frames --out-dir data\ztf_20190529\masks --backend starlinc --starlinc-dir ..\STARLINC --group-size 30
```

The wrapper writes one `<frame_stem>.fits` boolean mask per frame. If the `starlinc`
executable is not on `PATH`, pass `--starlinc-cmd "python -m starlinc"` or an absolute
path. On Windows the wrapper hardlinks or copies frames into STARLINC's temporary input
directory, so it does not require Developer Mode or an administrator shell.

For a smoke test without PyTorch, `--backend hough` runs a conservative long-line
detector, and `--backend empty` writes clean masks. Neither is a substitute for
STARLINC in a scientific run.

### 3. Week-1 checks

```powershell
python scripts\check_sequence.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --reference-index 0 --out outputs\ztf_20190529\sequence_check.json
```

This reports the proposal's kill-switch numbers before any science:

- median star-centroid alignment residual (target: **< 0.2 px**);
- per-donor brightness-scale scatter (target: **< 3%**);
- fraction of hole pixels with at least 3 valid donors (target: **> 60%**).

The aligned median stack is the same warp-and-combine step as the panorama
assignment and is a useful visual check and baseline:

```powershell
python scripts\make_stack.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --reference-index 0 --out-dir outputs\ztf_20190529\stack
```

### 4. Reconstruct one frame

```powershell
python scripts\reconstruct.py --frames-dir data\ztf_20190529\frames --target data\ztf_20190529\frames\ztf_20190529355775.fits --masks-dir data\ztf_20190529\masks --out-dir outputs\ztf_20190529\frame_0000 --max-donors 30
```

Outputs in `--out-dir`:

| file | meaning |
|---|---|
| `repaired.fits` | target with filled hole; unfilled hole pixels keep their original value |
| `confidence.fits` | 0–1 confidence, 0 in unfilled hole pixels |
| `sigma.fits` | per-pixel uncertainty of the filled value |
| `n_donors.fits` | surviving donors after sigma clipping |
| `hole.fits` | dilated target mask that was repaired |
| `filled.fits` | pixels that received a reconstruction |
| `preview.png` | target / repaired / hole / confidence panel |
| `diagnostics.json` | donor acceptance, scales, residuals, coverage, config |

### 5. Synthetic-trail evaluation

Inject known trails into a real frame and repair them with other real frames. This is
the exact tier: the clean original is known.

```powershell
python scripts\evaluate_synthetic.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --out-dir outputs\ztf_20190529\synthetic --target-index 0 --trials 5 --max-donors 30
```

Writes PSNR/SSIM in the hole, recovered trail fraction, crossed-star `Δm`, confidence
coverage, per-trial JSON, and diagnostic PNGs.

### 6. Real-trail held-out photometry

Split the sequence into disjoint pools: frames `[0, repair-end)` repair, the rest are
reference. A target's donors are repair-pool frames only; its truth is measured in
reference-pool frames only. The pools are never mixed.

```powershell
python scripts\evaluate_real.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --out-dir outputs\ztf_20190529\real --repair-end 70 --max-targets 5 --max-donors 30 --max-reference 30
```

For every star crossed by the target trail it compares:

- `damaged`: aperture flux on the contaminated target;
- `mask_only`: aperture flux with masked pixels excluded and the surviving area
  corrected;
- `repaired`: aperture flux on the repaired image;

against the median reference-pool flux. It reports median and 95th-percentile `Δm`,
the fraction within 0.01 and 0.05 mag, the usable-frame yield, and the reference-pool
scatter floor. A frame is usable only if every crossed star passes the `Δm` cut and
the repaired hole no longer triggers the line detector
(`--max-residual-fraction`, default 2% of hole pixels).

### 7. Alignment and reconstruction figures

This produces the same kind of visual as the course SIFT/RANSAC example, but with
star features and a similarity transform instead of SIFT and a homography:

```powershell
python scripts\visualize_alignment.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --target data\ztf_20190529\frames\ztf_20190529355775.fits --donors 3 --out-dir outputs\ztf_20190529\alignment
```

Outputs:

| file | content |
|---|---|
| `01_star_matches.png` | target/donor star features and RANSAC inlier lines; title gives inliers, residual, scale |
| `02_alignment_overlay.png` | target in red, warped donor in green (yellow = aligned), and the in-hole difference |
| `03_reconstruction_path.png` | damaged → donor → warped donor → repaired → confidence → residual |
| `04_star_zoom.png` | a star under the trail: clean, damaged, mask-only, repaired, confidence |
| `visualization.json` | per-donor inliers/residual/scale and repair coverage |

Add `--sift` to also write `00_sift_matches.png`, the course-style
SIFT/FLANN/RANSAC comparison. The main pipeline does not use SIFT: star appearance
is nearly identical between exposures, so star geometry is the more discriminative
feature. The SIFT panel is there to show that comparison honestly.

For the offline demo, inject a trail so the figure is self-contained:

```powershell
python scripts\visualize_alignment.py --frames-dir data\demo\frames --masks-dir data\demo\masks --inject-trail --donors 3 --out-dir outputs\alignment_demo
```

The match lines are nearly horizontal because the only motion between these exposures
is a small sub-pixel shift. The overlay and the residual panel show whether that shift
was recovered correctly.

### 8. Ablations

The proposal's three ablations are command-line sweeps; no separate script is needed.

```powershell
# donor count
foreach ($n in 1, 2, 3, 5, 10, 30) {
    python scripts\evaluate_synthetic.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --out-dir "outputs\ztf_20190529\ablation_donors_$n" --max-donors $n --trials 20
}

# target-mask dilation (mask completeness)
foreach ($d in 0, 2, 4) {
    python scripts\evaluate_synthetic.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --out-dir "outputs\ztf_20190529\ablation_dilate_$d" --target-dilate $d --trials 20
}

# sigma-clipping threshold (donor rejection)
foreach ($s in 2, 3, 5) {
    python scripts\evaluate_synthetic.py --frames-dir data\ztf_20190529\frames --masks-dir data\ztf_20190529\masks --out-dir "outputs\ztf_20190529\ablation_clip_$s" --clip-sigma $s --trials 20
}
```

---

## Method details and defaults

### Alignment

Stars are detected as local maxima above `6σ` (MAD) in a lightly smoothed image, then
centroids are flux-weighted. Bright/saturated peaks and frame edges are excluded.

For matching, every triple of the 60 brightest stars becomes a triangle descriptor:
the two side ratios, which are invariant to translation, rotation, and scale. Vertices
are canonically ordered by the longest side and counter-clockwise orientation, so a
matched descriptor also gives the three point correspondences.

Each matched triangle is a minimal set for a similarity transform. The code tries up
to 1000 triangle matches, fits `dst = [a -b; b a] src + t` by least squares, keeps the
model with the most inlier star pairs, and refits on the inliers. This avoids the
degenerate scale-zero solution that point-level RANSAC finds when many triangle shapes
are similar.

Acceptance: at least 20 inlier point pairs and median residual below 0.2 px, the
proposal's pre-science gate. `check_sequence.py` reports the same number for every
donor before any reconstruction.

### Brightness matching

Each donor gets one multiplicative scale, fitted on stars whose aperture and annulus
are clean in both the target and the warped donor. The fit is a median ratio followed
by a sigma-clipped weighted least-squares fit through the origin. Acceptance: at least
20 stars and post-fit scatter below 3%. All measurements are in raw ADU; no per-frame
percentile stretch is applied.

### Donor rejection and fusion

The target mask and every donor mask are dilated by 2 px. A donor pixel is valid only
if it is outside its dilated mask, below saturation, finite, and inside the warped
frame. Pixels with fewer than 3 valid donors are left unchanged and marked
confidence 0.

Fusion is tiled in row strips (64 rows by default) so a 3000×3000 hole with 100+
donors does not need the whole stack in memory. At each pixel the survivors are
sigma-clipped around their median (`3σ`, with a noise floor from the sky), then
combined with inverse-variance weights.

Confidence uses the surviving count, the survivor spread relative to the local sky
noise, and the noise floor:

```
count_term  = 1 - exp(-n / 3)
spread_term = 1 / (1 + (spread / (3 * sky_sigma))^2)
confidence  = count_term * spread_term
sigma_pix   = sqrt(spread^2 / n + sky_sigma^2)
```

`sigma_pix` is the quantity to use for error bars; `confidence` is the normalized
diagnostic. The un-divided `sky_sigma^2` term is the target pixel's own noise, which
does not average down with donor count; keeping it makes the 1σ/2σ intervals
approximately calibrated on the synthetic tier.

### Metrics

| metric | definition |
|---|---|
| `Δm` of crossed stars | `m_image - m_reference` for stars whose aperture overlaps the mask; reference SNR ≥ 20, unblended, unsaturated |
| flux recovery | `1 - sum(repaired - clean) / sum(damaged - clean)` over the hole, for injected trails |
| PSNR / SSIM in the hole | computed only over the dilated hole against the clean original |
| confidence coverage | fraction of hole pixels with `abs(repaired - clean) <= 1σ` and `<= 2σ` |
| usable-frame yield | fraction of trailed frames where every measured crossed star has `abs(Δm) < 0.05` |
| donor coverage | fraction of hole pixels with at least 3 surviving donors |

---

## Tests

```powershell
python -m pytest -q
```

The tests cover similarity recovery on a shifted/rotated star field, injected-trail
reconstruction, flux recovery, and confidence coverage. They do not download data and
do not need STARLINC.

---

## Data notes

- **ZTF**: public, calibrated 30 s `zr` exposures; 1.01 arcsec/px; data in ADU; gain
  ~6.2 e-/ADU; saturation at 65535. The archive also serves cutouts.
- **The 142-exposure run is unusual**: most ZTF visits are 1–3 exposures. It is a
  staring/high-cadence sequence, which is exactly why it has enough donors.
- **STARLINC**: the released model is trained on synthetic 3-px trails and is known to
  produce thin masks (recall ~0.545 at the default threshold). That is why donor masks
  are dilated and why mask completeness is a reported ablation, not an assumption.
- **No human labels are used** in either evaluation tier. The synthetic tier knows the
  clean original; the real tier uses only held-out exposures.

---

## Limitations

- The pipeline is validated on one night, one filter, one CCD quadrant. It is not a
  cross-instrument claim.
- Saturated star cores cannot be recovered; the flux is clipped in every exposure.
- A star that is trailed in most exposures has too few clean donors. The confidence
  map is meant to make that visible, not to hide it.
- Non-variability is enforced only by the reference-pool SNR/scatter cut, not by an
  external variability catalog. Blends are rejected by a 12 px nearest-neighbour
  separation, not by a catalog.
- Diffuse, structured nebulosity is harder than a point-source field; the static-sky
  assumption is weakest there.
- The Hough mask backend is a fallback, not STARLINC. Use the released checkpoints for
  any reported result.
- The demo sequence is synthetic and exists only to make the pipeline runnable
  offline.

---

## References

- Kim et al., *STARLINC: Satellite Trail Artifact Removal using Inter-Frame
  Correlation*, ECCV 2026. Code: <https://github.com/starioKim/STARLINC>
- Beroiz, Cabral, Sanchez, *Astroalign: A Python module for astronomical image
  registration*, Astronomy and Computing 32 (2020).
- Graham et al., *The Zwicky Transient Facility: Science Objectives*, PASP 131
  (2019).
- Mróz et al., *Impact of the SpaceX Starlink Satellites on the Zwicky Transient
  Facility Survey Observations*, ApJL 924 (2022).
