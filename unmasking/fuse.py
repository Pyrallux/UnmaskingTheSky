"""Mask-aware fusion of aligned donor exposures into the trail hole."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .align import align_to_target, warp_tile, warp_to_target
from .config import Config
from .fits_io import background
from .masks import dilate
from .photometry import fit_scale
from .stars import Stars, detect_stars


@dataclass
class DonorInfo:
    index: int
    accepted: bool
    reason: str = ""
    scale: float = np.nan
    scale_scatter: float = np.nan
    n_scale_stars: int = 0
    align_inliers: int = 0
    align_residual: float = np.nan


@dataclass
class Reconstruction:
    image: np.ndarray
    confidence: np.ndarray
    sigma: np.ndarray
    n_donors: np.ndarray
    hole: np.ndarray
    filled: np.ndarray
    donors: list[DonorInfo] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        if not self.hole.any():
            return 1.0
        return float(self.filled[self.hole].mean())


@dataclass
class _Accepted:
    donor: np.ndarray
    valid: np.ndarray
    affine: np.ndarray
    scale: float
    noise: float
    index: int


def _prepare_donor(
    target: np.ndarray,
    target_stars: Stars,
    target_hole: np.ndarray,
    donor: np.ndarray,
    donor_mask: np.ndarray,
    index: int,
    cfg: Config,
) -> tuple[_Accepted | None, DonorInfo]:
    info = DonorInfo(index=index, accepted=False)
    if donor.shape != target.shape:
        info.reason = "shape mismatch"
        return None, info

    alignment = align_to_target(target_stars, donor, cfg, donor_mask)
    info.align_inliers = alignment.n_inliers
    info.align_residual = alignment.residual
    if not alignment.ok:
        info.reason = f"alignment failed (inliers={alignment.n_inliers}, residual={alignment.residual:.3f})"
        return None, info

    valid_base = (
        ~dilate(donor_mask, cfg.donor_dilate)
        & np.isfinite(donor)
        & (donor < cfg.saturation)
    )
    warped = warp_to_target(donor, alignment.affine, target.shape)
    warped_valid = (
        warp_to_target(
            valid_base.astype(np.float32), alignment.affine, target.shape, nearest=True
        )
        > 0.5
    )

    scale = fit_scale(target, warped, target_stars, target_hole, ~warped_valid, cfg)
    info.scale = scale.scale
    info.scale_scatter = scale.scatter
    info.n_scale_stars = scale.n_stars
    if not scale.ok:
        info.reason = f"photometric scale failed (stars={scale.n_stars}, scatter={scale.scatter:.4f})"
        return None, info

    _, donor_sigma = background(donor)
    accepted = _Accepted(
        donor=np.asarray(donor, dtype=np.float32),
        valid=valid_base,
        affine=alignment.affine,
        scale=float(scale.scale),
        noise=float(donor_sigma * scale.scale),
        index=index,
    )
    info.accepted = True
    return accepted, info


def _limit_donors(donors: list[_Accepted], max_donors: int) -> list[_Accepted]:
    if max_donors <= 0 or len(donors) <= max_donors:
        return donors
    # Even spacing across the accepted list preserves temporal diversity.
    picks = np.linspace(0, len(donors) - 1, max_donors).round().astype(int)
    return [donors[i] for i in dict.fromkeys(picks.tolist())]


def reconstruct(
    target: np.ndarray,
    target_mask: np.ndarray,
    donors: list[np.ndarray],
    donor_masks: list[np.ndarray] | None = None,
    cfg: Config | None = None,
    target_stars: Stars | None = None,
) -> Reconstruction:
    """Fill the dilated target mask from aligned, photometrically matched donors.

    Returns the repaired image, a per-pixel confidence and sigma, the surviving donor
    count, and the hole/filled masks.  Pixels with fewer than ``cfg.min_donors``
    survivors keep their original value and confidence zero.
    """
    cfg = cfg or Config()
    target = np.asarray(target, dtype=np.float32)
    target_mask = np.asarray(target_mask, dtype=bool)
    if donor_masks is None:
        donor_masks = [np.zeros_like(target_mask) for _ in donors]
    if len(donor_masks) != len(donors):
        raise ValueError("donor_masks must match donors")

    hole = dilate(target_mask, cfg.target_dilate)
    _, sky_sigma = background(target)
    repaired = target.copy()
    confidence = np.where(hole, 0.0, 1.0).astype(np.float32)
    sigma = np.where(hole, np.nan, sky_sigma).astype(np.float32)
    n_donors = np.zeros(target.shape, dtype=np.int16)
    filled = np.zeros(target.shape, dtype=bool)

    result = Reconstruction(repaired, confidence, sigma, n_donors, hole, filled)
    if not hole.any() or len(donors) == 0:
        return result

    target_stars = (
        target_stars
        if target_stars is not None
        else detect_stars(target, cfg, exclude=hole)
    )
    if len(target_stars) < 3:
        return result

    accepted: list[_Accepted] = []
    for i, (donor, donor_mask) in enumerate(zip(donors, donor_masks)):
        prepared, info = _prepare_donor(
            target, target_stars, hole, donor, donor_mask, i, cfg
        )
        result.donors.append(info)
        if prepared is not None:
            accepted.append(prepared)
    accepted = _limit_donors(accepted, cfg.max_donors)
    if not accepted:
        return result

    noise_floor = max(sky_sigma, float(np.median([d.noise for d in accepted])))
    weights = np.array(
        [1.0 / max(d.noise, 1e-3) ** 2 for d in accepted], dtype=np.float64
    )
    weights /= np.median(weights)

    ys, xs = np.nonzero(hole)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    width = x1 - x0

    for by0 in range(y0, y1, cfg.tile_rows):
        by1 = min(y1, by0 + cfg.tile_rows)
        height = by1 - by0
        hole_tile = hole[by0:by1, x0:x1]
        ys_t, xs_t = np.nonzero(hole_tile)
        if ys_t.size == 0:
            continue

        stack = np.full((len(accepted), height, width), np.nan, dtype=np.float32)
        for i, donor in enumerate(accepted):
            tile = warp_tile(donor.donor, donor.affine, x0, by0, width, height)
            valid = (
                warp_tile(
                    donor.valid.astype(np.float32),
                    donor.affine,
                    x0,
                    by0,
                    width,
                    height,
                    nearest=True,
                )
                > 0.5
            )
            stack[i] = np.where(valid, tile * donor.scale, np.nan)

        values = stack[:, ys_t, xs_t]
        n_valid = np.sum(np.isfinite(values), axis=0)
        enough = n_valid >= cfg.min_donors
        if not enough.any():
            continue

        values = values[:, enough]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(values, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(values - median), axis=0)
            keep = np.abs(values - median) <= cfg.clip_sigma * np.maximum(
                mad, noise_floor
            )
            values = np.where(keep, values, np.nan)
            n_surv = np.sum(np.isfinite(values), axis=0)
            enough2 = n_surv >= cfg.min_donors
            if not enough2.any():
                continue
            values = values[:, enough2]
            n_surv = n_surv[enough2]
            w = np.broadcast_to(weights[:, None], values.shape)
            finite = np.isfinite(values)
            w = np.where(finite, w, 0.0)
            mean = np.nansum(w * values, axis=0) / np.sum(w, axis=0)
            spread = np.nanstd(values, axis=0)

        # The target pixel's own noise does not average down with donor count, so
        # keep it as an un-divided floor; this also calibrates the intervals.
        sigma_pix = np.sqrt(spread**2 / n_surv + noise_floor**2)
        conf = (1.0 - np.exp(-n_surv / 3.0)) / (
            1.0 + (spread / (3.0 * noise_floor)) ** 2
        )
        conf = np.clip(conf, 0.0, 1.0)

        target_y = ys_t[enough][enough2]
        target_x = xs_t[enough][enough2]
        repaired[by0 + target_y, x0 + target_x] = mean
        confidence[by0 + target_y, x0 + target_x] = conf
        sigma[by0 + target_y, x0 + target_x] = sigma_pix
        n_donors[by0 + target_y, x0 + target_x] = n_surv
        filled[by0 + target_y, x0 + target_x] = True

    return result
