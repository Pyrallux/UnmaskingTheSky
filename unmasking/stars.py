"""Star detection, centroiding, and aperture photometry.

Stars are point sources, so the feature is a local maximum plus a flux-weighted
centroid.  Aperture fluxes are measured in raw ADU; nothing here stretches the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from .config import Config
from .fits_io import background


@dataclass
class Stars:
    x: np.ndarray
    y: np.ndarray
    peak: np.ndarray
    flux: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y]).astype(np.float64)

    def head(self, n: int) -> Stars:
        return Stars(self.x[:n], self.y[:n], self.peak[:n], self.flux[:n])


@dataclass
class Flux:
    flux: float
    error: float
    n_pixels: int
    area_corrected: float


def sigma_clipped(
    values: np.ndarray, sigma: float = 3.0, iterations: int = 3
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return values
    for _ in range(iterations):
        med = np.median(values)
        mad = 1.4826 * np.median(np.abs(values - med))
        if not np.isfinite(mad) or mad <= 0:
            break
        keep = np.abs(values - med) <= sigma * mad
        if keep.all() or keep.sum() < 3:
            break
        values = values[keep]
    return values


def detect_stars(
    image: np.ndarray,
    cfg: Config,
    max_stars: int | None = None,
    exclude: np.ndarray | None = None,
) -> Stars:
    """Detect local maxima above a robust background threshold.

    ``exclude`` marks pixels that must not become features (a trail or a saturated
    region).  They are replaced by the local background before smoothing.
    """
    max_stars = cfg.star_max if max_stars is None else max_stars
    good = image if exclude is None else image[~exclude]
    bg, sigma = background(good)
    filled = np.nan_to_num(image, nan=bg, posinf=bg, neginf=bg)
    if exclude is not None and np.any(exclude):
        filled = filled.copy()
        filled[exclude] = bg
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    smooth = gaussian_filter(filled, cfg.star_smooth_sigma)
    peaks = (smooth == maximum_filter(smooth, size=5)) & (
        smooth > bg + cfg.star_threshold_sigma * sigma
    )

    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        empty = np.array([], dtype=np.float64)
        return Stars(empty, empty, empty, empty)

    margin = cfg.star_edge_margin
    keep = (
        (xs >= margin)
        & (xs < image.shape[1] - margin)
        & (ys >= margin)
        & (ys < image.shape[0] - margin)
        & (filled[ys, xs] < cfg.saturation)
    )
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        empty = np.array([], dtype=np.float64)
        return Stars(empty, empty, empty, empty)

    order = np.argsort(smooth[ys, xs])[::-1][:max_stars]
    ys, xs = ys[order], xs[order]

    # Flux-weighted centroid in a small box, with the local median as sky.
    half = 3
    cx = np.empty(len(xs), dtype=np.float64)
    cy = np.empty(len(xs), dtype=np.float64)
    flux = np.empty(len(xs), dtype=np.float64)
    for i, (y, x) in enumerate(zip(ys, xs)):
        y0, y1 = max(0, y - half), min(image.shape[0], y + half + 1)
        x0, x1 = max(0, x - half), min(image.shape[1], x + half + 1)
        patch = filled[y0:y1, x0:x1]
        local_sky = np.median(patch)
        weights = np.clip(patch - local_sky, 0.0, None)
        total = weights.sum()
        if total <= 0:
            cx[i], cy[i], flux[i] = x, y, 0.0
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cx[i] = float((weights * gx).sum() / total)
        cy[i] = float((weights * gy).sum() / total)
        flux[i] = float(total)

    return Stars(cx, cy, smooth[ys, xs].astype(np.float64), flux)


def aperture_flux(
    image: np.ndarray,
    x: float,
    y: float,
    cfg: Config,
    exclude: np.ndarray | None = None,
    area_correct: bool = False,
) -> Flux:
    """Local-sky-subtracted aperture flux.

    ``exclude`` is a boolean image of unusable pixels (trail or saturation).  With
    ``area_correct`` the sum over surviving pixels is scaled by the full aperture area,
    which is the fairest mask-only baseline but still cannot invent a missing core.
    """
    r_out = cfg.annulus_outer
    x0 = int(np.floor(x - r_out - 2))
    x1 = int(np.ceil(x + r_out + 3))
    y0 = int(np.floor(y - r_out - 2))
    y1 = int(np.ceil(y + r_out + 3))
    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
        return Flux(np.nan, np.nan, 0, np.nan)

    patch = image[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    radius = np.hypot(xx - x, yy - y)
    finite = np.isfinite(patch)

    annulus = (radius >= cfg.annulus_inner) & (radius <= cfg.annulus_outer) & finite
    if annulus.sum() < 10:
        return Flux(np.nan, np.nan, 0, np.nan)
    sky_values = sigma_clipped(patch[annulus])
    if sky_values.size < 10:
        return Flux(np.nan, np.nan, 0, np.nan)
    sky = float(np.median(sky_values))
    sky_sigma = float(1.4826 * np.median(np.abs(sky_values - sky)))
    if not np.isfinite(sky_sigma) or sky_sigma <= 0:
        sky_sigma = float(np.std(sky_values)) or 1.0

    aperture = radius <= cfg.aperture_radius
    good = aperture & finite
    if exclude is not None:
        good &= ~exclude[y0:y1, x0:x1]
    n_good = int(good.sum())
    n_total = int(aperture.sum())
    if n_good == 0:
        return Flux(np.nan, np.nan, 0, np.nan)

    flux = float(np.sum(patch[good] - sky))
    error = float(sky_sigma * np.sqrt(n_good))
    corrected = flux * (n_total / n_good) if area_correct else flux
    return Flux(flux, error, n_good, float(corrected))


def measure_fluxes(image: np.ndarray, stars: Stars, cfg: Config) -> np.ndarray:
    return np.array([aperture_flux(image, x, y, cfg).flux for x, y in stars.xy])


def aperture_touches(mask: np.ndarray, x: float, y: float, radius: float) -> bool:
    """True when the disk around (x, y) includes any masked pixel."""
    x0 = max(0, int(np.floor(x - radius)))
    x1 = min(mask.shape[1], int(np.ceil(x + radius + 1)))
    y0 = max(0, int(np.floor(y - radius)))
    y1 = min(mask.shape[0], int(np.ceil(y + radius + 1)))
    if x0 >= x1 or y0 >= y1:
        return True
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = np.hypot(xx - x, yy - y) <= radius
    return bool(np.any(mask[y0:y1, x0:x1] & disk))
