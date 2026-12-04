from __future__ import annotations

import cv2
import numpy as np


def _starlinc_trail(
    image: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    from starlinc.io import to_u8
    from starlinc.synthetic import inject_trail as starlinc_inject

    finite = image[np.isfinite(image)]
    low, high = np.percentile(finite, (0.5, 99.5))
    if high <= low:
        high = low + 1.0
    filled = np.nan_to_num(image, nan=low, posinf=high, neginf=low)
    normalized = np.clip((filled - low) / (high - low), 0.0, 1.0)
    clean_u8 = to_u8(normalized)
    damaged_u8, info = starlinc_inject(clean_u8, rng)
    trail = (
        (damaged_u8.astype(np.float32) - clean_u8.astype(np.float32))
        / 255.0
        * (high - low)
    )
    limit = float(np.nanmax(image))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.nanmax(trail))
    damaged = np.clip(image.astype(np.float32) + trail, 0.0, limit)
    mask = np.zeros(image.shape, dtype=np.uint8)
    cv2.line(
        mask,
        (int(info["x1"]), int(info["y1"])),
        (int(info["x2"]), int(info["y2"])),
        1,
        thickness=3,
        lineType=cv2.LINE_8,
    )
    metadata = {
        "x1": float(info["x1"]),
        "y1": float(info["y1"]),
        "x2": float(info["x2"]),
        "y2": float(info["y2"]),
        "angle_deg": float(info["angle_deg"]),
        "length_px": float(info["length_px"]),
        "sigma_px": float(info["thickness_px"]) / 2.354820045,
        "peak_flux": float(info["brightness"]) * (high - low) / 255.0,
        "mask_thickness_px": 3,
    }
    return damaged.astype(np.float32), mask.astype(bool), metadata


def _manual_trail(
    image: np.ndarray,
    rng: np.random.Generator,
    start: tuple[float, float] | None,
    end: tuple[float, float] | None,
    peak: float | None,
    sigma: float | None,
    mask_thickness: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    try:
        from starlinc.synthetic import render_psf_trail, sample_segment
    except ImportError as error:
        raise ImportError(
            "STARLINC is required for synthetic trail generation; "
            "install it with pip install -e STARLINC"
        ) from error

    height, width = image.shape
    if start is None or end is None:
        start, end, angle, length = sample_segment(height, width, rng)
    else:
        angle = (
            float(np.degrees(np.arctan2(end[1] - start[1], end[0] - start[0])))
            % 360.0
        )
        length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    if sigma is None:
        sigma = max(0.5, float(rng.normal(1.15, 0.25)))
    if peak is None:
        peak = float(rng.uniform(0.35, 0.65) * np.nanmax(image))
    trail = render_psf_trail(
        (height, width),
        start,
        end,
        peak,
        sigma,
        rng,
        gain=0.0,
        read_noise=0.0,
    )
    limit = float(np.nanmax(image))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.nanmax(trail))
    damaged = np.clip(image.astype(np.float32) + trail, 0.0, limit)

    mask = np.zeros(image.shape, dtype=np.uint8)
    cv2.line(
        mask,
        (int(round(start[0])), int(round(start[1]))),
        (int(round(end[0])), int(round(end[1]))),
        1,
        thickness=max(1, int(mask_thickness)),
        lineType=cv2.LINE_8,
    )
    metadata = {
        "x1": float(start[0]),
        "y1": float(start[1]),
        "x2": float(end[0]),
        "y2": float(end[1]),
        "angle_deg": angle,
        "length_px": length,
        "sigma_px": float(sigma),
        "peak_flux": float(peak),
        "mask_thickness_px": int(mask_thickness),
    }
    return damaged.astype(np.float32), mask.astype(bool), metadata


def inject_trail(
    image: np.ndarray,
    rng: np.random.Generator,
    start: tuple[float, float] | None = None,
    end: tuple[float, float] | None = None,
    peak: float | None = None,
    sigma: float | None = None,
    mask_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    use_starlinc_distribution = (
        start is None
        and end is None
        and peak is None
        and sigma is None
        and mask_thickness == 3
    )
    if use_starlinc_distribution:
        return _starlinc_trail(image, rng)
    return _manual_trail(
        image,
        rng,
        start,
        end,
        peak,
        sigma,
        mask_thickness,
    )
