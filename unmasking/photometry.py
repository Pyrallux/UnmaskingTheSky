"""Per-donor brightness matching from clean stars."""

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


def _fit_from_fluxes(
    target_flux: np.ndarray,
    donor_flux: np.ndarray,
    target_err: np.ndarray,
    donor_err: np.ndarray,
    cfg: Config,
) -> ScaleResult:
    good = (
        np.isfinite(target_flux)
        & np.isfinite(donor_flux)
        & (target_flux > 0)
        & (donor_flux > 0)
    )
    ft = target_flux[good]
    fd = donor_flux[good]
    et = np.maximum(target_err[good], 1e-6)
    ed = np.maximum(donor_err[good], 1e-6)
    if ft.size < cfg.min_scale_stars:
        return ScaleResult(np.nan, int(ft.size), np.nan, False)

    ratios = ft / fd
    keep = np.ones(len(ratios), dtype=bool)
    for _ in range(3):
        med = np.median(ratios[keep])
        mad = 1.4826 * np.median(np.abs(ratios[keep] - med))
        if not np.isfinite(mad) or mad <= 0:
            break
        keep = np.abs(ratios - med) <= 4.0 * mad
        if keep.sum() < cfg.min_scale_stars:
            return ScaleResult(np.nan, int(keep.sum()), np.nan, False)

    # Weighted least squares through the origin, refined once for the donor noise.
    scale = float(np.median(ratios[keep]))
    for _ in range(2):
        weights = 1.0 / (et[keep] ** 2 + (scale * ed[keep]) ** 2)
        scale = float(
            np.sum(weights * ft[keep] * fd[keep]) / np.sum(weights * fd[keep] ** 2)
        )
    if not np.isfinite(scale) or scale <= 0:
        return ScaleResult(np.nan, int(keep.sum()), np.nan, False)

    relative = (ft[keep] - scale * fd[keep]) / ft[keep]
    # MAD scatter; for a Gaussian the 68% interval is 1.4826*MAD.
    scatter = float(1.4826 * np.median(np.abs(relative - np.median(relative))))
    if not np.isfinite(scatter):
        scatter = float(np.std(relative))
    ok = scatter <= cfg.max_scale_scatter
    return ScaleResult(scale, int(keep.sum()), scatter, bool(ok))


def fit_scale(
    target: np.ndarray,
    warped_donor: np.ndarray,
    stars: Stars,
    target_hole: np.ndarray,
    donor_invalid: np.ndarray,
    cfg: Config,
) -> ScaleResult:
    """Fit ``target ~= scale * donor`` using stars clean in both frames."""
    target_flux, donor_flux, target_err, donor_err = [], [], [], []
    radius = cfg.annulus_outer
    for x, y in stars.xy:
        if aperture_touches(target_hole, x, y, radius):
            continue
        if aperture_touches(donor_invalid, x, y, radius):
            continue
        ft = aperture_flux(target, x, y, cfg)
        fd = aperture_flux(warped_donor, x, y, cfg)
        if not (np.isfinite(ft.flux) and np.isfinite(fd.flux)):
            continue
        if ft.flux <= 0 or fd.flux <= 0:
            continue
        if ft.flux / max(ft.error, 1e-6) < cfg.min_star_snr:
            continue
        target_flux.append(ft.flux)
        donor_flux.append(fd.flux)
        target_err.append(ft.error)
        donor_err.append(fd.error)

    return _fit_from_fluxes(
        np.asarray(target_flux, dtype=np.float64),
        np.asarray(donor_flux, dtype=np.float64),
        np.asarray(target_err, dtype=np.float64),
        np.asarray(donor_err, dtype=np.float64),
        cfg,
    )
