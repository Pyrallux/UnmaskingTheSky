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
    mean_squared_error = float(np.mean((reference[valid] - test[valid]) ** 2))
    if mean_squared_error <= 0:
        return float("inf")
    scale = (
        robust_range(reference) if data_range is None else float(data_range)
    )
    return float(10.0 * np.log10(scale**2 / mean_squared_error))


def ssim_in_mask(
    reference: np.ndarray,
    test: np.ndarray,
    mask: np.ndarray,
    data_range: float | None = None,
) -> float:
    valid = mask & np.isfinite(reference) & np.isfinite(test)
    if valid.sum() < 10:
        return float("nan")
    rows, cols = np.nonzero(valid)
    row_start, row_end = int(rows.min()), int(rows.max()) + 1
    col_start, col_end = int(cols.min()), int(cols.max()) + 1
    if min(row_end - row_start, col_end - col_start) < 3:
        return float("nan")
    reference_crop = np.nan_to_num(
        reference[row_start:row_end, col_start:col_end],
        nan=0.0,
    )
    test_crop = np.nan_to_num(
        test[row_start:row_end, col_start:col_end],
        nan=0.0,
    )
    scale = (
        robust_range(reference) if data_range is None else float(data_range)
    )
    window = min(7, row_end - row_start, col_end - col_start)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return float("nan")
    _, ssim_map = structural_similarity(
        reference_crop,
        test_crop,
        data_range=scale,
        win_size=window,
        full=True,
    )
    return float(
        np.mean(ssim_map[valid[row_start:row_end, col_start:col_end]])
    )


def _empty_intensity_stats() -> dict:
    return {
        "n_pixels": 0,
        "reference_mean": float("nan"),
        "reference_std": float("nan"),
        "damaged_mean": float("nan"),
        "damaged_std": float("nan"),
        "reconstructed_mean": float("nan"),
        "reconstructed_std": float("nan"),
        "difference_mean": float("nan"),
        "difference_std": float("nan"),
        "mae": float("nan"),
        "rmse": float("nan"),
        "p95_abs_difference": float("nan"),
        "psnr": float("nan"),
        "ssim": float("nan"),
        "trail_flux": float("nan"),
        "residual_flux": float("nan"),
        "recovered_fraction": float("nan"),
    }


def intensity_stats(
    reference: np.ndarray,
    damaged: np.ndarray,
    reconstructed: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid = (
        mask
        & np.isfinite(reference)
        & np.isfinite(damaged)
        & np.isfinite(reconstructed)
    )
    if not valid.any():
        return _empty_intensity_stats()

    reference_values = reference[valid]
    damaged_values = damaged[valid]
    reconstructed_values = reconstructed[valid]
    # Paper's MSD convention: positive means the reconstruction is darker.
    difference = reference_values - reconstructed_values
    trail_flux = float(np.sum(damaged_values - reference_values))
    residual_flux = float(np.sum(reconstructed_values - reference_values))
    recovered = (
        float(1.0 - residual_flux / trail_flux)
        if abs(trail_flux) > 1e-9
        else float("nan")
    )
    return {
        "n_pixels": int(valid.sum()),
        "reference_mean": float(np.mean(reference_values)),
        "reference_std": float(np.std(reference_values)),
        "damaged_mean": float(np.mean(damaged_values)),
        "damaged_std": float(np.std(damaged_values)),
        "reconstructed_mean": float(np.mean(reconstructed_values)),
        "reconstructed_std": float(np.std(reconstructed_values)),
        "difference_mean": float(np.mean(difference)),
        "difference_std": float(np.std(difference)),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "p95_abs_difference": float(np.percentile(np.abs(difference), 95)),
        "psnr": psnr_in_mask(reference, reconstructed, mask),
        "ssim": ssim_in_mask(reference, reconstructed, mask),
        "trail_flux": trail_flux,
        "residual_flux": residual_flux,
        "recovered_fraction": recovered,
    }


def _unblended(star: Stars, index: int, min_separation: float) -> bool:
    if len(star) < 2:
        return True
    distances = np.hypot(
        star.x - star.x[index],
        star.y - star.y[index],
    )
    distances[index] = np.inf
    return bool(distances.min() >= min_separation)


def dmag(flux: float, reference_flux: float) -> float:
    if not (np.isfinite(flux) and flux > 0 and reference_flux > 0):
        return float("nan")
    return float(-2.5 * np.log10(flux / reference_flux))


def _selected_star_measurements(
    reference: np.ndarray,
    mask: np.ndarray,
    config: Config,
    min_snr: float,
    min_separation: float,
    max_stars: int,
) -> list[tuple[float, float, float, float]]:
    stars = detect_stars(reference, config, max_stars=max_stars)
    selected = []
    for index, (x, y) in enumerate(stars.xy):
        if not aperture_touches(
            mask,
            x,
            y,
            config.aperture_radius + 1.0,
        ):
            continue
        if not _unblended(stars, index, min_separation):
            continue
        reference_measure = aperture_flux(reference, x, y, config)
        if (
            not np.isfinite(reference_measure.flux)
            or reference_measure.flux <= 0
        ):
            continue
        reference_snr = reference_measure.flux / max(
            reference_measure.error,
            1e-6,
        )
        if reference_snr < min_snr:
            continue
        selected.append((x, y, reference_measure.flux, reference_snr))
    return selected


def _star_row(
    x: float,
    y: float,
    reference_flux: float,
    reference_snr: float,
    images: dict[str, np.ndarray],
    config: Config,
) -> dict:
    row = {
        "x": float(x),
        "y": float(y),
        "reference_flux": float(reference_flux),
        "reference_snr": float(reference_snr),
    }
    for label, image in images.items():
        measure = aperture_flux(image, x, y, config)
        row[f"{label}_flux"] = float(measure.flux)
        row[f"{label}_dmag"] = dmag(measure.flux, reference_flux)
    return row


def star_delta_magnitudes(
    reference: np.ndarray,
    images: dict[str, np.ndarray],
    mask: np.ndarray,
    config: Config,
    min_snr: float = 20.0,
    min_separation: float = 12.0,
    max_stars: int = 200,
) -> tuple[list[dict], dict]:
    selected = _selected_star_measurements(
        reference,
        mask,
        config,
        min_snr,
        min_separation,
        max_stars,
    )
    rows = [
        _star_row(x, y, flux, snr, images, config)
        for x, y, flux, snr in selected
    ]
    summary = {
        label: summarize([row[f"{label}_dmag"] for row in rows])
        for label in images
    }
    summary["n_stars"] = len(rows)
    return rows, summary


def summarize(values: list[float]) -> dict:
    array = np.asarray(
        [value for value in values if np.isfinite(value)],
        dtype=float,
    )
    if array.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "p95_abs": float("nan"),
            "frac_lt_0.01": float("nan"),
            "frac_lt_0.05": float("nan"),
        }
    absolute = np.abs(array)
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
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
            "median_sigma": float("nan"),
        }
    residual = np.abs(repaired[valid] - reference[valid])
    sigma_valid = sigma[valid]
    return {
        "n": int(valid.sum()),
        "coverage_1sigma": float(np.mean(residual <= sigma_valid)),
        "coverage_2sigma": float(np.mean(residual <= 2.0 * sigma_valid)),
        "median_sigma": float(np.median(sigma_valid)),
    }
