from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .stars import Stars, aperture_flux, aperture_touches


@dataclass
class ScaleResult:
    scale: float
    n_stars: int
    scatter: float
    ok: bool


def _clip_ratios(ratios: np.ndarray, min_stars: int) -> np.ndarray | None:
    keep = np.ones(len(ratios), dtype=bool)
    for _ in range(3):
        median = np.median(ratios[keep])
        mad = 1.4826 * np.median(np.abs(ratios[keep] - median))
        if not np.isfinite(mad) or mad <= 0:
            break
        keep = np.abs(ratios - median) <= 4.0 * mad
        if keep.sum() < min_stars:
            return None
    return keep


def _fit_from_fluxes(
    target_flux: np.ndarray,
    donor_flux: np.ndarray,
    target_error: np.ndarray,
    donor_error: np.ndarray,
    config: Config,
) -> ScaleResult:
    good = (
        np.isfinite(target_flux)
        & np.isfinite(donor_flux)
        & (target_flux > 0)
        & (donor_flux > 0)
    )
    target_values = target_flux[good]
    donor_values = donor_flux[good]
    target_errors = np.maximum(target_error[good], 1e-6)
    donor_errors = np.maximum(donor_error[good], 1e-6)
    if target_values.size < config.min_scale_stars:
        return ScaleResult(np.nan, int(target_values.size), np.nan, False)

    ratios = target_values / donor_values
    keep = _clip_ratios(ratios, config.min_scale_stars)
    if keep is None:
        return ScaleResult(np.nan, int(ratios.size), np.nan, False)

    scale = float(np.median(ratios[keep]))
    for _ in range(2):
        weights = 1.0 / (
            target_errors[keep] ** 2 + (scale * donor_errors[keep]) ** 2
        )
        scale = float(
            np.sum(weights * target_values[keep] * donor_values[keep])
            / np.sum(weights * donor_values[keep] ** 2)
        )
    if not np.isfinite(scale) or scale <= 0:
        return ScaleResult(np.nan, int(keep.sum()), np.nan, False)

    relative = (
        target_values[keep] - scale * donor_values[keep]
    ) / target_values[keep]
    scatter = float(1.4826 * np.median(np.abs(relative - np.median(relative))))
    if not np.isfinite(scatter):
        scatter = float(np.std(relative))
    ok = scatter <= config.max_scale_scatter
    return ScaleResult(scale, int(keep.sum()), scatter, bool(ok))


def _aperture_saturated(
    image: np.ndarray,
    x: float,
    y: float,
    config: Config,
) -> bool:
    x_start = max(0, int(np.floor(x - config.aperture_radius)))
    x_end = min(
        image.shape[1],
        int(np.ceil(x + config.aperture_radius + 1)),
    )
    y_start = max(0, int(np.floor(y - config.aperture_radius)))
    y_end = min(
        image.shape[0],
        int(np.ceil(y + config.aperture_radius + 1)),
    )
    if x_start >= x_end or y_start >= y_end:
        return True
    grid_y, grid_x = np.mgrid[y_start:y_end, x_start:x_end]
    disk = np.hypot(grid_x - x, grid_y - y) <= config.aperture_radius
    return bool(
        np.any(image[y_start:y_end, x_start:x_end][disk] >= config.saturation)
    )


def _is_clean_aperture(
    target: np.ndarray,
    warped_donor: np.ndarray,
    x: float,
    y: float,
    target_hole: np.ndarray,
    donor_invalid: np.ndarray,
    config: Config,
) -> bool:
    radius = config.annulus_outer
    if aperture_touches(target_hole, x, y, radius) or aperture_touches(
        donor_invalid,
        x,
        y,
        radius,
    ):
        return False
    if _aperture_saturated(target, x, y, config) or _aperture_saturated(
        warped_donor,
        x,
        y,
        config,
    ):
        return False
    return True


def _clean_star_flux(
    target: np.ndarray,
    warped_donor: np.ndarray,
    x: float,
    y: float,
    target_hole: np.ndarray,
    donor_invalid: np.ndarray,
    config: Config,
) -> tuple[float, float, float, float] | None:
    if not _is_clean_aperture(
        target,
        warped_donor,
        x,
        y,
        target_hole,
        donor_invalid,
        config,
    ):
        return None
    target_measure = aperture_flux(target, x, y, config)
    donor_measure = aperture_flux(warped_donor, x, y, config)
    if not (
        np.isfinite(target_measure.flux) and np.isfinite(donor_measure.flux)
    ):
        return None
    if target_measure.flux <= 0 or donor_measure.flux <= 0:
        return None
    if (
        target_measure.flux / max(target_measure.error, 1e-6)
        < config.min_star_snr
    ):
        return None
    return (
        target_measure.flux,
        donor_measure.flux,
        target_measure.error,
        donor_measure.error,
    )


def _collect_clean_fluxes(
    target: np.ndarray,
    warped_donor: np.ndarray,
    stars: Stars,
    target_hole: np.ndarray,
    donor_invalid: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target_flux = []
    donor_flux = []
    target_error = []
    donor_error = []
    for x, y in stars.xy:
        values = _clean_star_flux(
            target,
            warped_donor,
            x,
            y,
            target_hole,
            donor_invalid,
            config,
        )
        if values is None:
            continue
        target_value, donor_value, target_sigma, donor_sigma = values
        target_flux.append(target_value)
        donor_flux.append(donor_value)
        target_error.append(target_sigma)
        donor_error.append(donor_sigma)
    return (
        np.asarray(target_flux, dtype=np.float64),
        np.asarray(donor_flux, dtype=np.float64),
        np.asarray(target_error, dtype=np.float64),
        np.asarray(donor_error, dtype=np.float64),
    )


def fit_scale(
    target: np.ndarray,
    warped_donor: np.ndarray,
    stars: Stars,
    target_hole: np.ndarray,
    donor_invalid: np.ndarray,
    config: Config,
) -> ScaleResult:
    target_flux, donor_flux, target_error, donor_error = _collect_clean_fluxes(
        target,
        warped_donor,
        stars,
        target_hole,
        donor_invalid,
        config,
    )
    return _fit_from_fluxes(
        target_flux,
        donor_flux,
        target_error,
        donor_error,
        config,
    )
