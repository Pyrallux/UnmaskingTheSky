"""FITS and mask I/O, plus robust background estimates."""

from __future__ import annotations

import os

import numpy as np

try:
    from astropy.io import fits
except ImportError:  # pragma: no cover - the error message is the useful part
    fits = None


def _require_astropy():
    if fits is None:
        raise ImportError("astropy is required for FITS I/O: pip install astropy")


def read_fits(path: str, ext: int = 0) -> tuple[np.ndarray, object]:
    _require_astropy()
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[ext].data, dtype=np.float32)
        header = hdul[ext].header.copy()
    return data, header


def write_fits(path: str, data: np.ndarray, header=None) -> None:
    _require_astropy()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=np.float32))
    if header is not None:
        hdu.header.update(header)
    hdu.writeto(path, overwrite=True)


def read_mask(path: str, threshold: float = 0.5) -> np.ndarray:
    """Read a trail mask from .fits, .npy, .png, or .tif."""
    lower = path.lower()
    if lower.endswith((".fits", ".fit", ".fts")):
        data, _ = read_fits(path)
        return np.asarray(data) > threshold
    if lower.endswith(".npy"):
        return np.load(path) > threshold
    from PIL import Image

    return np.asarray(Image.open(path)) > (threshold * 255.0)


def write_mask(path: str, mask: np.ndarray) -> None:
    mask = np.asarray(mask, dtype=np.uint8)
    if path.lower().endswith((".fits", ".fit", ".fts")):
        write_fits(path, mask)
        return
    if path.lower().endswith(".npy"):
        np.save(path, mask)
        return
    from PIL import Image

    Image.fromarray(mask * 255).save(path)


def frame_stem(path: str) -> str:
    """File name without its final image suffix (handles .fits.gz too)."""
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
    """Median sky level and MAD-based sigma, ignoring non-finite pixels."""
    good = image[np.isfinite(image)]
    if good.size == 0:
        return 0.0, 1.0
    median = float(np.median(good))
    sigma = float(1.4826 * np.median(np.abs(good - median)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(good)) or 1.0
    return median, sigma


def robust_range(image: np.ndarray) -> float:
    good = image[np.isfinite(image)]
    if good.size == 0:
        return 1.0
    lo, hi = np.percentile(good, [0.1, 99.9])
    return float(max(hi - lo, 1.0))
