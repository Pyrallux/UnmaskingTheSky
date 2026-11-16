"""Photometric and pixel-level metrics for a repaired frame."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

from .config import Config
from .fits_io import robust_range
from .stars import Stars, aperture_flux, aperture_touches, detect_stars


def psnr_in_mask(
    reference: np.ndarray,
    test: np.ndarray,
    mask: np.ndarray,
    data_range: float | None = None,
) -> float:
    valid = mask & np.isfinite(reference) & np.isfinite(test)
    if not valid.any():
        return float("nan")
    mse = float(np.mean((reference[valid] - test[valid]) ** 2))
    if mse <= 0:
        return float("inf")
    scale = robust_range(reference) if data_range is None else float(data_range)
    return float(10.0 * np.log10(scale**2 / mse))


def ssim_in_mask(
    reference: np.ndarray,
    test: np.ndarray,
    mask: np.ndarray,
    data_range: float | None = None,
) -> float:
    valid = mask & np.isfinite(reference) & np.isfinite(test)
    if valid.sum() < 10:
        return float("nan")
    ys, xs = np.nonzero(valid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if min(y1 - y0, x1 - x0) < 3:
        return float("nan")
    ref = np.nan_to_num(reference[y0:y1, x0:x1], nan=0.0)
    tst = np.nan_to_num(test[y0:y1, x0:x1], nan=0.0)
    scale = robust_range(reference) if data_range is None else float(data_range)
    win = min(7, y1 - y0, x1 - x0)
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return float("nan")
    _, ssim_map = structural_similarity(
        ref, tst, data_range=scale, win_size=win, full=True
    )
    return float(np.mean(ssim_map[valid[y0:y1, x0:x1]]))


def flux_recovery(
    reference: np.ndarray, damaged: np.ndarray, repaired: np.ndarray, mask: np.ndarray
) -> dict:
    valid = mask & np.isfinite(reference) & np.isfinite(damaged) & np.isfinite(repaired)
    if not valid.any():
        return {
            "trail_flux": float("nan"),
            "residual_flux": float("nan"),
            "recovered_fraction": float("nan"),
        }
    trail_flux = float(np.sum(damaged[valid] - reference[valid]))
    residual_flux = float(np.sum(repaired[valid] - reference[valid]))
    recovered = (
        float(1.0 - residual_flux / trail_flux)
        if abs(trail_flux) > 1e-9
        else float("nan")
    )
    return {
        "trail_flux": trail_flux,
        "residual_flux": residual_flux,
        "residual_fraction": float(residual_flux / trail_flux)
        if abs(trail_flux) > 1e-9
        else float("nan"),
        "recovered_fraction": recovered,
    }


def _unblended(star: Stars, index: int, min_separation: float) -> bool:
    if len(star) < 2:
        return True
    distances = np.hypot(star.x - star.x[index], star.y - star.y[index])
    distances[index] = np.inf
    return bool(distances.min() >= min_separation)


def select_crossed_stars(
    stars: Stars,
    mask: np.ndarray,
    cfg: Config,
    min_separation: float = 12.0,
) -> list[int]:
    """Indices of unblended stars whose aperture overlaps the trail mask."""
    selected = []
    for i, (x, y) in enumerate(stars.xy):
        if not aperture_touches(mask, x, y, cfg.aperture_radius + 1.0):
            continue
        if not _unblended(stars, i, min_separation):
            continue
        selected.append(i)
    return selected


def dmag(flux: float, reference_flux: float) -> float:
    if not (np.isfinite(flux) and flux > 0 and reference_flux > 0):
        return float("nan")
    return float(-2.5 * np.log10(flux / reference_flux))


def crossed_star_metrics(
    reference: np.ndarray,
    images: dict[str, np.ndarray],
    mask: np.ndarray,
    cfg: Config,
    min_snr: float = 20.0,
    min_separation: float = 12.0,
    max_stars: int = 200,
) -> tuple[list[dict], dict]:
    """Delta-magnitude for stars whose aperture overlaps the trail mask.

    ``reference`` is the clean truth (synthetic tier) or the held-out reference stack
    (real tier).  ``images`` maps a label to the image being judged.  The ``mask_only``
    entry is measured with the hole excluded and the surviving area corrected.
    """
    stars = detect_stars(reference, cfg, max_stars=max_stars)
    rows = []
    for i, (x, y) in enumerate(stars.xy):
        if not aperture_touches(mask, x, y, cfg.aperture_radius + 1.0):
            continue
        if not _unblended(stars, i, min_separation):
            continue
        ref_flux = aperture_flux(reference, x, y, cfg)
        if not np.isfinite(ref_flux.flux) or ref_flux.flux <= 0:
            continue
        if ref_flux.flux / max(ref_flux.error, 1e-6) < min_snr:
            continue
        row = {
            "x": float(x),
            "y": float(y),
            "ref_flux": float(ref_flux.flux),
            "ref_snr": float(ref_flux.flux / max(ref_flux.error, 1e-6)),
        }
        for label, image in images.items():
            area_correct = label == "mask_only"
            flux = aperture_flux(
                image,
                x,
                y,
                cfg,
                exclude=mask if area_correct else None,
                area_correct=area_correct,
            )
            row[f"{label}_flux"] = float(flux.flux)
            row[f"{label}_dmag"] = (
                float(-2.5 * np.log10(flux.flux / ref_flux.flux))
                if np.isfinite(flux.flux) and flux.flux > 0
                else float("nan")
            )
        rows.append(row)

    summary = {
        label: summarize([row[f"{label}_dmag"] for row in rows]) for label in images
    }
    summary["n_stars"] = len(rows)
    return rows, summary


def summarize(values: list[float]) -> dict:
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if array.size == 0:
        return {
            "n": 0,
            "median": float("nan"),
            "p95_abs": float("nan"),
            "frac_lt_0.01": float("nan"),
            "frac_lt_0.05": float("nan"),
        }
    absolute = np.abs(array)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p95_abs": float(np.percentile(absolute, 95)),
        "frac_lt_0.01": float(np.mean(absolute < 0.01)),
        "frac_lt_0.05": float(np.mean(absolute < 0.05)),
    }


def confidence_coverage(
    reference: np.ndarray,
    repaired: np.ndarray,
    sigma: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid = (
        mask
        & np.isfinite(reference)
        & np.isfinite(repaired)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    if not valid.any():
        return {
            "n": 0,
            "coverage_1sigma": float("nan"),
            "coverage_2sigma": float("nan"),
        }
    residual = np.abs(repaired[valid] - reference[valid])
    sigma_valid = sigma[valid]
    return {
        "n": int(valid.sum()),
        "coverage_1sigma": float(np.mean(residual <= sigma_valid)),
        "coverage_2sigma": float(np.mean(residual <= 2.0 * sigma_valid)),
        "median_sigma": float(np.median(sigma_valid)),
    }


def frame_usable(
    rows: list[dict], label: str = "repaired", threshold: float = 0.05
) -> tuple[bool, float]:
    if any(not row.get(f"{label}_usable", True) for row in rows):
        return False, float("nan")
    values = np.asarray(
        [row[f"{label}_dmag"] for row in rows if np.isfinite(row[f"{label}_dmag"])]
    )
    if values.size == 0:
        return False, float("nan")
    worst = float(np.max(np.abs(values)))
    return bool(worst < threshold), worst
