"""Sequence loading and held-out reference photometry."""

from __future__ import annotations

import glob
import os

import numpy as np

from .align import align_to_target, estimate_similarity, warp_to_target
from .config import Config
from .fits_io import frame_stem, read_fits, read_mask
from .masks import dilate
from .photometry import fit_scale
from .stars import Stars, aperture_flux, aperture_touches, detect_stars


def find_mask(masks_dir: str | None, frame_path: str) -> str | None:
    if not masks_dir:
        return None
    stem = frame_stem(frame_path)
    for suffix in (".fits", ".npy", ".png", ".tif", ".tiff"):
        candidate = os.path.join(masks_dir, stem + suffix)
        if os.path.exists(candidate):
            return candidate
    return None


def load_sequence(
    frames_dir: str,
    masks_dir: str | None = None,
    pattern: str = "*.fits",
    require_masks: bool = False,
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    paths = sorted(glob.glob(os.path.join(frames_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"no frames matching {pattern!r} in {frames_dir}")
    images, masks = [], []
    for path in paths:
        image, _ = read_fits(path)
        mask_path = find_mask(masks_dir, path)
        if mask_path is None and require_masks:
            raise FileNotFoundError(f"no mask for {path} in {masks_dir}")
        mask = read_mask(mask_path) if mask_path else np.zeros(image.shape, dtype=bool)
        if mask.shape != image.shape:
            raise ValueError(
                f"mask shape {mask.shape} != image shape {image.shape}: {mask_path}"
            )
        images.append(image)
        masks.append(mask)
    return paths, images, masks


def reference_star_catalog(
    target: np.ndarray,
    target_mask: np.ndarray,
    reference: np.ndarray,
    reference_mask: np.ndarray,
    cfg: Config,
) -> Stars | None:
    """Star positions in target coordinates, detected in a clean reference frame.

    The target's own trail hides the stars we care about, so the catalog must come
    from the held-out pool.  The reference frame is aligned to the target with the
    stars that are visible away from the hole.
    """
    hole = dilate(target_mask, cfg.target_dilate)
    target_stars = detect_stars(target, cfg, exclude=hole)
    reference_stars = detect_stars(reference, cfg, exclude=reference_mask)
    if len(target_stars) < 3 or len(reference_stars) < 3:
        return None
    alignment = estimate_similarity(
        reference_stars.head(cfg.align_max_stars).xy,
        target_stars.head(cfg.align_max_stars).xy,
        cfg,
    )
    if not alignment.ok:
        return None
    xy = reference_stars.xy @ alignment.affine[:, :2].T + alignment.affine[:, 2]
    inside = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < target.shape[1])
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < target.shape[0])
    )
    return Stars(
        xy[inside, 0],
        xy[inside, 1],
        reference_stars.peak[inside],
        reference_stars.flux[inside],
    )


def reference_fluxes(
    target: np.ndarray,
    target_mask: np.ndarray,
    target_stars: Stars,
    reference_images: list[np.ndarray],
    reference_masks: list[np.ndarray],
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure each target star in the held-out reference pool.

    Every reference is aligned and photometrically matched to the target, then the
    same aperture is measured.  A reference contributes no value for a star whose
    aperture touches that reference's trail mask.  The per-star median is the truth
    used by the real-trail evaluation.
    """
    values: list[list[float]] = [[] for _ in range(len(target_stars))]
    hole = dilate(target_mask, cfg.target_dilate)
    for image, mask in zip(reference_images, reference_masks):
        alignment = align_to_target(target_stars, image, cfg, mask)
        if not alignment.ok:
            continue
        warped = warp_to_target(image, alignment.affine, target.shape)
        warped_mask = (
            warp_to_target(
                mask.astype(np.float32), alignment.affine, target.shape, nearest=True
            )
            > 0.5
        )
        scale = fit_scale(target, warped, target_stars, hole, warped_mask, cfg)
        if not scale.ok:
            continue
        for i, (x, y) in enumerate(target_stars.xy):
            if aperture_touches(warped_mask, x, y, cfg.aperture_radius + 1.0):
                continue
            if warped[round(y), round(x)] >= cfg.saturation:
                continue
            flux = aperture_flux(warped, x, y, cfg)
            if np.isfinite(flux.flux) and flux.flux > 0:
                values[i].append(float(flux.flux * scale.scale))

    flux = np.full(len(target_stars), np.nan)
    error = np.full(len(target_stars), np.nan)
    count = np.zeros(len(target_stars), dtype=int)
    for i, samples in enumerate(values):
        if not samples:
            continue
        array = np.asarray(samples, dtype=float)
        flux[i] = np.median(array)
        error[i] = (
            1.4826 * np.median(np.abs(array - flux[i])) / np.sqrt(max(len(array), 1))
        )
        count[i] = len(array)
    return flux, error, count
