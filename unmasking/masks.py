from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import Config
from .fits_io import background


@dataclass
class TrailMaskCheck:
    ok: bool
    reason: str
    pixels: int
    components: int
    length: float
    coverage: float
    max_gap: float
    band_fraction: float


@dataclass
class MaskChoice:
    mask: np.ndarray
    source: str
    check: TrailMaskCheck
    fallback_mask: np.ndarray | None = None
    fallback_check: TrailMaskCheck | None = None


@dataclass
class _LineMetrics:
    pixels: int
    components: int
    length: float
    coverage: float
    max_gap: float
    band_fraction: float


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )
    grown = cv2.dilate(np.asarray(mask, dtype=np.uint8), kernel)
    return grown.astype(bool)


def hough_trail_mask(
    image: np.ndarray,
    threshold_sigma: float = 6.0,
    max_line_gap: int = 12,
) -> np.ndarray:
    sky, noise = background(image)
    filled = np.nan_to_num(image, nan=sky)
    high_pass = filled - gaussian_filter(filled, 3.0)
    binary = (high_pass > threshold_sigma * noise).astype(np.uint8)
    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=max(60, min(image.shape) // 10),
        maxLineGap=max_line_gap,
    )
    mask = np.zeros(image.shape, dtype=np.uint8)
    if lines is None:
        return dilate(mask.astype(bool), 2)
    if lines.ndim == 3:
        lines = lines[:, 0]
    height, width = image.shape
    margin = 3
    for start_x, start_y, end_x, end_y in lines:
        if _is_border_line(
            start_x,
            start_y,
            end_x,
            end_y,
            width,
            height,
            margin,
        ):
            continue
        cv2.line(
            mask,
            (int(start_x), int(start_y)),
            (int(end_x), int(end_y)),
            1,
            thickness=3,
        )
    return dilate(mask.astype(bool), 2)


def _is_border_line(
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    width: int,
    height: int,
    margin: int,
) -> bool:
    return (
        max(start_x, end_x) <= margin
        or min(start_x, end_x) >= width - 1 - margin
        or max(start_y, end_y) <= margin
        or min(start_y, end_y) >= height - 1 - margin
    )


def _largest_component(
    labels: np.ndarray,
    stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, cols = np.nonzero(labels == largest_label)
    if len(cols) < 10:
        return None
    return rows, cols


def _fit_line(
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    vector_x, vector_y, origin_x, origin_y = cv2.fitLine(
        np.column_stack([cols, rows]).astype(np.float32),
        cv2.DIST_L2,
        0,
        0.01,
        0.01,
    ).ravel()
    vector_length = max(float(np.hypot(vector_x, vector_y)), 1e-9)
    vector_x = float(vector_x / vector_length)
    vector_y = float(vector_y / vector_length)
    projected = (cols - origin_x) * vector_x + (rows - origin_y) * vector_y
    start, end = np.percentile(projected, [1, 99])
    return vector_x, vector_y, origin_x, origin_y, float(start), float(end)


def _coverage_and_gap(
    mask: np.ndarray,
    vector_x: float,
    vector_y: float,
    origin_x: float,
    origin_y: float,
    start: float,
    end: float,
) -> tuple[float, float]:
    positions = np.arange(start, end + 1.0, 1.0)
    offsets = np.arange(-12.0, 12.5, 0.5)
    sample_x = origin_x + positions[:, None] * vector_x
    sample_y = origin_y + positions[:, None] * vector_y
    x_coords = np.round(sample_x - offsets[None, :] * vector_y).astype(int)
    y_coords = np.round(sample_y + offsets[None, :] * vector_x).astype(int)
    inside = (
        (x_coords >= 0)
        & (x_coords < mask.shape[1])
        & (y_coords >= 0)
        & (y_coords < mask.shape[0])
    )
    hits = np.zeros((len(positions), len(offsets)), dtype=bool)
    hits[inside] = mask[y_coords[inside], x_coords[inside]]
    covered = hits.any(axis=1)
    coverage = float(covered.mean()) if covered.size else 0.0

    max_gap = 0.0
    gap_start_index = None
    for index, is_covered in enumerate(covered):
        if not is_covered and gap_start_index is None:
            gap_start_index = index
        elif is_covered and gap_start_index is not None:
            max_gap = max(
                max_gap,
                float(index - gap_start_index),
            )
            gap_start_index = None
    return coverage, max_gap


def _band_fraction(
    mask: np.ndarray,
    vector_x: float,
    vector_y: float,
    origin_x: float,
    origin_y: float,
) -> float:
    rows, cols = np.nonzero(mask)
    distance_to_line = np.abs(
        (cols - origin_x) * vector_y - (rows - origin_y) * vector_x
    )
    return float(np.mean(distance_to_line <= 12.0))


def _line_metrics(mask: np.ndarray) -> _LineMetrics:
    mask = np.asarray(mask, dtype=bool)
    pixels = int(mask.sum())
    components, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        8,
    )
    component_count = max(components - 1, 0)
    component = (
        _largest_component(labels, stats)
        if pixels and components > 1
        else None
    )
    if component is None:
        return _LineMetrics(pixels, component_count, 0.0, 0.0, 0.0, 0.0)

    rows, cols = component
    vector_x, vector_y, origin_x, origin_y, start, end = _fit_line(
        rows,
        cols,
    )
    coverage, max_gap = _coverage_and_gap(
        mask,
        vector_x,
        vector_y,
        origin_x,
        origin_y,
        start,
        end,
    )
    band_fraction = _band_fraction(
        mask,
        vector_x,
        vector_y,
        origin_x,
        origin_y,
    )
    return _LineMetrics(
        pixels,
        component_count,
        end - start,
        coverage,
        max_gap,
        band_fraction,
    )


def complete_trail_line(mask: np.ndarray, thickness: int = 7) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        8,
    )
    if count <= 1:
        return mask
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, cols = np.nonzero(labels == largest_label)
    if len(cols) < 10:
        return mask
    vector_x, vector_y, origin_x, origin_y = cv2.fitLine(
        np.column_stack([cols, rows]).astype(np.float32),
        cv2.DIST_L2,
        0,
        0.01,
        0.01,
    ).ravel()
    norm = max(float(np.hypot(vector_x, vector_y)), 1e-9)
    vector_x = float(vector_x / norm)
    vector_y = float(vector_y / norm)
    along = (cols - origin_x) * vector_x + (rows - origin_y) * vector_y
    start, end = np.percentile(along, [0.5, 99.5])
    first = (
        int(round(origin_x + start * vector_x)),
        int(round(origin_y + start * vector_y)),
    )
    last = (
        int(round(origin_x + end * vector_x)),
        int(round(origin_y + end * vector_y)),
    )
    output = np.zeros(mask.shape, dtype=np.uint8)
    cv2.line(
        output,
        first,
        last,
        1,
        thickness=thickness,
        lineType=cv2.LINE_8,
    )
    return output.astype(bool)


def truth_overlap(predicted: np.ndarray, truth: np.ndarray) -> dict:
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    overlap = int((predicted & truth).sum())
    truth_pixels = int(truth.sum())
    predicted_pixels = int(predicted.sum())
    return {
        "pixels": truth_pixels,
        "recall": overlap / max(truth_pixels, 1),
        "precision": overlap / max(predicted_pixels, 1),
    }


def check_trail_mask(mask: np.ndarray, config: Config) -> TrailMaskCheck:
    mask = np.asarray(mask, dtype=bool)
    metrics = _line_metrics(mask)
    minimum_pixels = max(
        100,
        int(config.mask_min_pixels_fraction * mask.size),
    )
    minimum_length = config.mask_min_length_fraction * min(mask.shape)
    if metrics.pixels == 0:
        reason = "empty mask"
    elif metrics.pixels < minimum_pixels:
        reason = f"too few pixels ({metrics.pixels} < {minimum_pixels})"
    elif metrics.length < minimum_length:
        reason = (
            f"line too short ({metrics.length:.1f} < " f"{minimum_length:.1f})"
        )
    elif metrics.coverage < config.mask_min_coverage:
        reason = (
            f"coverage too low ({metrics.coverage:.3f} < "
            f"{config.mask_min_coverage:.3f})"
        )
    elif metrics.max_gap > config.mask_max_gap:
        reason = (
            f"gap too large ({metrics.max_gap:.1f} > "
            f"{config.mask_max_gap})"
        )
    elif metrics.band_fraction < config.mask_min_band_fraction:
        reason = (
            f"scattered mask ({metrics.band_fraction:.3f} < "
            f"{config.mask_min_band_fraction:.3f})"
        )
    else:
        reason = ""
    return TrailMaskCheck(
        ok=not reason,
        reason=reason,
        pixels=metrics.pixels,
        components=metrics.components,
        length=metrics.length,
        coverage=metrics.coverage,
        max_gap=metrics.max_gap,
        band_fraction=metrics.band_fraction,
    )


def choose_trail_mask(
    starlinc_mask: np.ndarray,
    image: np.ndarray,
    config: Config,
    allow_hough: bool = True,
    hough_threshold: float = 6.0,
    hough_max_gap: int = 12,
) -> MaskChoice:
    starlinc_mask = np.asarray(starlinc_mask, dtype=bool)
    starlinc_check = check_trail_mask(starlinc_mask, config)
    if starlinc_check.ok:
        return MaskChoice(starlinc_mask, "starlinc", starlinc_check)

    fallback_mask = None
    fallback_check = None
    if allow_hough:
        fallback_mask = hough_trail_mask(
            image,
            threshold_sigma=hough_threshold,
            max_line_gap=hough_max_gap,
        )
        fallback_check = check_trail_mask(fallback_mask, config)
        if fallback_check.ok:
            return MaskChoice(
                fallback_mask,
                "hough_fallback",
                fallback_check,
                fallback_mask,
                fallback_check,
            )

    if not starlinc_mask.any():
        if fallback_mask is None or not fallback_mask.any():
            return MaskChoice(
                np.zeros_like(starlinc_mask, dtype=bool),
                "clean",
                starlinc_check,
                fallback_mask,
                fallback_check,
            )
        return MaskChoice(
            fallback_mask,
            "failed",
            fallback_check or starlinc_check,
            fallback_mask,
            fallback_check,
        )
    return MaskChoice(
        starlinc_mask,
        "failed",
        starlinc_check,
        fallback_mask,
        fallback_check,
    )
