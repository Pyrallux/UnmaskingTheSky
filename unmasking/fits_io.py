from __future__ import annotations

import os

import cv2
import numpy as np
from astropy.io import fits


def read_fits(path: str, ext: int = 0) -> tuple[np.ndarray, object]:
    with fits.open(path, memmap=False) as hdu_list:
        data = np.asarray(hdu_list[ext].data, dtype=np.float32)
        header = hdu_list[ext].header.copy()
    return data, header


def write_fits(path: str, data: np.ndarray, header=None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=np.float32))
    if header is not None:
        hdu.header.update(header)
    hdu.writeto(path, overwrite=True)


def read_mask(path: str, threshold: float = 0.5) -> np.ndarray:
    lower = path.lower()
    if lower.endswith((".fits", ".fit", ".fts")):
        data, _ = read_fits(path)
        return np.asarray(data) > threshold
    if lower.endswith(".npy"):
        return np.load(path) > threshold
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"could not read mask: {path}")
    return image > threshold * 255.0


def write_mask(path: str, mask: np.ndarray) -> None:
    mask = np.asarray(mask, dtype=np.uint8)
    if path.lower().endswith((".fits", ".fit", ".fts")):
        write_fits(path, mask)
        return
    if path.lower().endswith(".npy"):
        np.save(path, mask)
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not cv2.imwrite(path, mask * 255):
        raise OSError(f"could not write mask: {path}")


def frame_stem(path: str) -> str:
    name = os.path.basename(path)
    for suffix in (
        ".fits.gz",
        ".fit.gz",
        ".fits",
        ".fit",
        ".fts",
        ".npy",
        ".png",
        ".tif",
        ".tiff",
    ):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return os.path.splitext(name)[0]


def background(image: np.ndarray) -> tuple[float, float]:
    finite_values = image[np.isfinite(image)]
    if finite_values.size == 0:
        return 0.0, 1.0
    median = float(np.median(finite_values))
    sigma = float(1.4826 * np.median(np.abs(finite_values - median)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(finite_values)) or 1.0
    return median, sigma


def robust_range(image: np.ndarray) -> float:
    finite_values = image[np.isfinite(image)]
    if finite_values.size == 0:
        return 1.0
    low_percentile, high_percentile = np.percentile(
        finite_values,
        [0.1, 99.9],
    )
    return float(max(high_percentile - low_percentile, 1.0))
