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

    def head(self, n: int) -> "Stars":
        return Stars(
            self.x[:n],
            self.y[:n],
            self.peak[:n],
            self.flux[:n],
        )


@dataclass
class Flux:
    flux: float
    error: float


def _empty_stars() -> Stars:
    empty = np.array([], dtype=np.float64)
    return Stars(empty, empty, empty, empty)


def sigma_clipped(
    values: np.ndarray,
    sigma: float = 3.0,
    iterations: int = 3,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return values
    for _ in range(iterations):
        median = np.median(values)
        mad = 1.4826 * np.median(np.abs(values - median))
        if not np.isfinite(mad) or mad <= 0:
            break
        keep = np.abs(values - median) <= sigma * mad
        if keep.all() or keep.sum() < 3:
            break
        values = values[keep]
    return values


def _detect_peaks(
    smooth: np.ndarray,
    sky: float,
    noise: float,
    image: np.ndarray,
    filled: np.ndarray,
    config: Config,
    max_stars: int,
) -> tuple[np.ndarray, np.ndarray]:
    peaks = (smooth == maximum_filter(smooth, size=5)) & (
        smooth > sky + config.star_threshold_sigma * noise
    )
    rows, cols = np.nonzero(peaks)
    if rows.size == 0:
        return rows, cols
    margin = config.star_edge_margin
    keep = (
        (cols >= margin)
        & (cols < image.shape[1] - margin)
        & (rows >= margin)
        & (rows < image.shape[0] - margin)
        & (filled[rows, cols] < config.saturation)
    )
    rows, cols = rows[keep], cols[keep]
    if rows.size == 0:
        return rows, cols
    order = np.argsort(smooth[rows, cols])[::-1][:max_stars]
    return rows[order], cols[order]


def _centroid_peaks(
    filled: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half = 3
    centroid_x = np.empty(len(cols), dtype=np.float64)
    centroid_y = np.empty(len(rows), dtype=np.float64)
    flux = np.empty(len(rows), dtype=np.float64)
    for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
        row_start = max(0, row - half)
        row_end = min(filled.shape[0], row + half + 1)
        col_start = max(0, col - half)
        col_end = min(filled.shape[1], col + half + 1)
        patch = filled[row_start:row_end, col_start:col_end]
        local_sky = np.median(patch)
        weights = np.clip(patch - local_sky, 0.0, None)
        total = weights.sum()
        if total <= 0:
            centroid_x[index] = col
            centroid_y[index] = row
            flux[index] = 0.0
            continue
        grid_y, grid_x = np.mgrid[row_start:row_end, col_start:col_end]
        centroid_x[index] = float((weights * grid_x).sum() / total)
        centroid_y[index] = float((weights * grid_y).sum() / total)
        flux[index] = float(total)
    return centroid_x, centroid_y, flux


def detect_stars(
    image: np.ndarray,
    config: Config,
    max_stars: int | None = None,
    exclude: np.ndarray | None = None,
) -> Stars:
    max_stars = config.star_max if max_stars is None else max_stars
    good = image if exclude is None else image[~exclude]
    sky, noise = background(good)
    filled = np.nan_to_num(image, nan=sky, posinf=sky, neginf=sky)
    if exclude is not None and np.any(exclude):
        filled = filled.copy()
        filled[exclude] = sky
    if not np.isfinite(noise) or noise <= 0:
        noise = 1.0
    smooth = gaussian_filter(filled, config.star_smooth_sigma)
    rows, cols = _detect_peaks(
        smooth,
        sky,
        noise,
        image,
        filled,
        config,
        max_stars,
    )
    if rows.size == 0:
        return _empty_stars()
    centroid_x, centroid_y, flux = _centroid_peaks(filled, rows, cols)
    return Stars(
        centroid_x,
        centroid_y,
        smooth[rows, cols].astype(np.float64),
        flux,
    )


def _aperture_slices(
    image: np.ndarray,
    x: float,
    y: float,
    radius: float,
) -> tuple[int, int, int, int] | None:
    x_start = int(np.floor(x - radius - 2))
    x_end = int(np.ceil(x + radius + 3))
    y_start = int(np.floor(y - radius - 2))
    y_end = int(np.ceil(y + radius + 3))
    if (
        x_start < 0
        or y_start < 0
        or x_end > image.shape[1]
        or y_end > image.shape[0]
    ):
        return None
    return x_start, x_end, y_start, y_end


def _sky_statistics(
    patch: np.ndarray,
    radius: np.ndarray,
    finite: np.ndarray,
    config: Config,
) -> tuple[float, float] | None:
    annulus = (
        (radius >= config.annulus_inner)
        & (radius <= config.annulus_outer)
        & finite
    )
    if annulus.sum() < 10:
        return None
    values = sigma_clipped(patch[annulus])
    if values.size < 10:
        return None
    sky = float(np.median(values))
    noise = float(1.4826 * np.median(np.abs(values - sky)))
    if not np.isfinite(noise) or noise <= 0:
        noise = float(np.std(values)) or 1.0
    return sky, noise


def aperture_flux(
    image: np.ndarray,
    x: float,
    y: float,
    config: Config,
) -> Flux:
    slices = _aperture_slices(image, x, y, config.annulus_outer)
    if slices is None:
        return Flux(np.nan, np.nan)
    x_start, x_end, y_start, y_end = slices
    patch = image[y_start:y_end, x_start:x_end]
    grid_y, grid_x = np.mgrid[y_start:y_end, x_start:x_end]
    radius = np.hypot(grid_x - x, grid_y - y)
    finite = np.isfinite(patch)
    sky_statistics = _sky_statistics(patch, radius, finite, config)
    if sky_statistics is None:
        return Flux(np.nan, np.nan)
    sky, noise = sky_statistics
    aperture = (radius <= config.aperture_radius) & finite
    good_pixel_count = int(aperture.sum())
    if good_pixel_count == 0:
        return Flux(np.nan, np.nan)
    flux = float(np.sum(patch[aperture] - sky))
    error = float(noise * np.sqrt(good_pixel_count))
    return Flux(flux, error)


def aperture_touches(
    mask: np.ndarray, x: float, y: float, radius: float
) -> bool:
    x_start = max(0, int(np.floor(x - radius)))
    x_end = min(mask.shape[1], int(np.ceil(x + radius + 1)))
    y_start = max(0, int(np.floor(y - radius)))
    y_end = min(mask.shape[0], int(np.ceil(y + radius + 1)))
    if x_start >= x_end or y_start >= y_end:
        return True
    grid_y, grid_x = np.mgrid[y_start:y_end, x_start:x_end]
    disk = np.hypot(grid_x - x, grid_y - y) <= radius
    return bool(np.any(mask[y_start:y_end, x_start:x_end] & disk))
