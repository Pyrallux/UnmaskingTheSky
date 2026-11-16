"""Trail-mask handling: dilation, Hough fallback, and mask statistics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import Config
from .fits_io import background


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    grown = cv2.dilate(np.asarray(mask, dtype=np.uint8), kernel)
    return grown.astype(bool)


def hough_trail_mask(
    image: np.ndarray, cfg: Config, threshold_sigma: float = 6.0
) -> np.ndarray:
    """Fallback trail detector for frames where STARLINC is unavailable.

    High-pass the image, threshold, then keep long straight segments.  This is a
    detector, not a segmentation model; it is deliberately conservative (long
    minLineLength) so clean frames stay clean.
    """
    bg, sigma = background(image)
    filled = np.nan_to_num(image, nan=bg)
    high_pass = filled - gaussian_filter(filled, 3.0)
    binary = (high_pass > threshold_sigma * sigma).astype(np.uint8)
    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=max(60, min(image.shape) // 10),
        maxLineGap=8,
    )
    mask = np.zeros(image.shape, dtype=np.uint8)
    if lines is not None:
        if lines.ndim == 3:  # OpenCV < 5
            lines = lines[:, 0]
        for x0, y0, x1, y1 in lines:
            cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 1, thickness=3)
    return dilate(mask.astype(bool), 2)


def mask_fraction(mask: np.ndarray) -> float:
    return float(np.mean(np.asarray(mask, dtype=bool)))
