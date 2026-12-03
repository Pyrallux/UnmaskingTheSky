from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .align import align_to_target, warp_tile, warp_to_target
from .config import Config
from .fits_io import background
from .masks import dilate
from .photometry import fit_scale
from .pipeline import evenly_spaced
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
    affine: np.ndarray | None = None
    used: bool = False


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
    config: Config,
) -> tuple[_Accepted | None, DonorInfo]:
    info = DonorInfo(index=index, accepted=False)
    if donor.shape != target.shape or donor_mask.shape != donor.shape:
        info.reason = "shape mismatch"
        return None, info

    alignment = align_to_target(target_stars, donor, config, donor_mask)
    info.align_inliers = alignment.n_inliers
    info.align_residual = alignment.residual
    info.affine = alignment.affine
    if not alignment.ok:
        info.reason = (
            f"alignment failed (inliers={alignment.n_inliers}, "
            f"residual={alignment.residual:.3f})"
        )
        return None, info

    valid_base = (
        ~dilate(donor_mask, config.donor_dilate)
        & np.isfinite(donor)
        & (donor < config.saturation)
    )
    warped = warp_to_target(donor, alignment.affine, target.shape)
    warped_valid = (
        warp_to_target(
            valid_base.astype(np.float32),
            alignment.affine,
            target.shape,
            nearest=True,
        )
        > 0.5
    )

    scale = fit_scale(
        target,
        warped,
        target_stars,
        target_hole,
        ~warped_valid,
        config,
    )
    info.scale = scale.scale
    info.scale_scatter = scale.scatter
    info.n_scale_stars = scale.n_stars
    if not scale.ok:
        info.reason = (
            f"photometric scale failed (stars={scale.n_stars}, "
            f"scatter={scale.scatter:.4f})"
        )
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


def _prepare_donors(
    target: np.ndarray,
    target_stars: Stars,
    target_hole: np.ndarray,
    donors: list[np.ndarray],
    donor_masks: list[np.ndarray],
    config: Config,
) -> tuple[list[_Accepted], list[DonorInfo]]:
    accepted = []
    records = []
    for index, (donor, donor_mask) in enumerate(
        zip(donors, donor_masks, strict=True)
    ):
        prepared, info = _prepare_donor(
            target,
            target_stars,
            target_hole,
            donor,
            donor_mask,
            index,
            config,
        )
        records.append(info)
        if prepared is not None:
            accepted.append(prepared)
    return accepted, records


def _hole_bounds(hole: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.nonzero(hole)
    return (
        int(rows.min()),
        int(rows.max()) + 1,
        int(cols.min()),
        int(cols.max()) + 1,
    )


def _fuse_tile(
    accepted: list[_Accepted],
    hole_tile: np.ndarray,
    x_start: int,
    y_start: int,
    width: int,
    height: int,
    weights: np.ndarray,
    noise_floor: float,
    config: Config,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    rows, cols = np.nonzero(hole_tile)
    if rows.size == 0:
        return None

    stack = np.full(
        (len(accepted), height, width),
        np.nan,
        dtype=np.float32,
    )
    for index, donor in enumerate(accepted):
        tile = warp_tile(
            donor.donor,
            donor.affine,
            x_start,
            y_start,
            width,
            height,
        )
        valid = (
            warp_tile(
                donor.valid.astype(np.float32),
                donor.affine,
                x_start,
                y_start,
                width,
                height,
                nearest=True,
            )
            > 0.5
        )
        stack[index] = np.where(valid, tile * donor.scale, np.nan)

    values = stack[:, rows, cols]
    n_valid = np.sum(np.isfinite(values), axis=0)
    enough = n_valid >= config.min_donors
    if not enough.any():
        return None

    values = values[:, enough]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(values, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(values - median), axis=0)
        keep = np.abs(values - median) <= config.clip_sigma * np.maximum(
            mad,
            noise_floor,
        )
        values = np.where(keep, values, np.nan)
        n_surviving = np.sum(np.isfinite(values), axis=0)
        enough_after_clip = n_surviving >= config.min_donors
        if not enough_after_clip.any():
            return None
        values = values[:, enough_after_clip]
        n_surviving = n_surviving[enough_after_clip]
        tile_weights = np.broadcast_to(weights[:, None], values.shape)
        finite = np.isfinite(values)
        tile_weights = np.where(finite, tile_weights, 0.0)
        mean = np.nansum(tile_weights * values, axis=0) / np.sum(
            tile_weights,
            axis=0,
        )
        spread = np.nanstd(values, axis=0)

    sigma = np.sqrt(
        spread**2 / n_surviving
        + noise_floor**2
        + (config.systematic_frac * mean) ** 2
    )
    confidence = (1.0 - np.exp(-n_surviving / 3.0)) / (
        1.0 + (spread / (3.0 * noise_floor)) ** 2
    )
    confidence = np.clip(confidence, 0.0, 1.0)
    return (
        rows[enough][enough_after_clip],
        cols[enough][enough_after_clip],
        mean,
        confidence,
        sigma,
        n_surviving,
    )


def _fuse_all_tiles(
    result: Reconstruction,
    accepted: list[_Accepted],
    hole: np.ndarray,
    noise_floor: float,
    weights: np.ndarray,
    config: Config,
) -> None:
    y_start, y_end, x_start, x_end = _hole_bounds(hole)
    width = x_end - x_start
    for tile_start in range(y_start, y_end, config.tile_rows):
        tile_end = min(y_end, tile_start + config.tile_rows)
        height = tile_end - tile_start
        hole_tile = hole[tile_start:tile_end, x_start:x_end]
        fused = _fuse_tile(
            accepted,
            hole_tile,
            x_start,
            tile_start,
            width,
            height,
            weights,
            noise_floor,
            config,
        )
        if fused is None:
            continue
        rows, cols, mean, tile_confidence, tile_sigma, counts = fused
        result.image[tile_start + rows, x_start + cols] = mean
        result.confidence[tile_start + rows, x_start + cols] = tile_confidence
        result.sigma[tile_start + rows, x_start + cols] = tile_sigma
        result.n_donors[tile_start + rows, x_start + cols] = counts
        result.filled[tile_start + rows, x_start + cols] = True


def _initialize_reconstruction(
    target: np.ndarray,
    target_mask: np.ndarray,
    config: Config,
) -> tuple[Reconstruction, float]:
    hole = dilate(target_mask, config.target_dilate)
    _, sky_sigma = background(target)
    repaired = target.copy()
    confidence = np.where(hole, 0.0, 1.0).astype(np.float32)
    sigma = np.where(hole, np.nan, sky_sigma).astype(np.float32)
    n_donors = np.zeros(target.shape, dtype=np.int16)
    filled = np.zeros(target.shape, dtype=bool)
    result = Reconstruction(
        repaired,
        confidence,
        sigma,
        n_donors,
        hole,
        filled,
    )
    return result, sky_sigma


def _prepare_accepted(
    target: np.ndarray,
    result: Reconstruction,
    donors: list[np.ndarray],
    donor_masks: list[np.ndarray],
    config: Config,
    target_stars: Stars,
) -> list[_Accepted]:
    accepted, records = _prepare_donors(
        target,
        target_stars,
        result.hole,
        donors,
        donor_masks,
        config,
    )
    result.donors.extend(records)
    accepted = evenly_spaced(accepted, config.max_donors)
    used_indices = {donor.index for donor in accepted}
    for record in records:
        record.used = record.index in used_indices
    return accepted


def _fusion_weights(
    accepted: list[_Accepted],
    sky_sigma: float,
) -> tuple[float, np.ndarray]:
    noise_floor = max(
        sky_sigma,
        float(np.median([donor.noise for donor in accepted])),
    )
    weights = np.array(
        [1.0 / max(donor.noise, 1e-3) ** 2 for donor in accepted],
        dtype=np.float64,
    )
    weights /= np.median(weights)
    return noise_floor, weights


def reconstruct(
    target: np.ndarray,
    target_mask: np.ndarray,
    donors: list[np.ndarray],
    donor_masks: list[np.ndarray] | None = None,
    config: Config | None = None,
    target_stars: Stars | None = None,
) -> Reconstruction:
    config = config or Config()
    target = np.asarray(target, dtype=np.float32)
    target_mask = np.asarray(target_mask, dtype=bool)
    if donor_masks is None:
        donor_masks = [np.zeros_like(target_mask) for _ in donors]
    if len(donor_masks) != len(donors):
        raise ValueError("donor_masks must match donors")

    result, sky_sigma = _initialize_reconstruction(
        target,
        target_mask,
        config,
    )
    if not result.hole.any() or len(donors) == 0:
        return result
    target_stars = (
        target_stars
        if target_stars is not None
        else detect_stars(target, config, exclude=result.hole)
    )
    if len(target_stars) < 3:
        return result
    accepted = _prepare_accepted(
        target,
        result,
        donors,
        donor_masks,
        config,
        target_stars,
    )
    if not accepted:
        return result
    noise_floor, weights = _fusion_weights(accepted, sky_sigma)
    _fuse_all_tiles(
        result,
        accepted,
        result.hole,
        noise_floor,
        weights,
        config,
    )
    return result
