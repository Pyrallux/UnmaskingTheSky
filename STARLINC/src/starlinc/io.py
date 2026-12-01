"""Image loading and output helpers."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".fits", ".fit", ".fts"}


def _natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_frames(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory not found: {directory}")
    paths = [path for path in directory.iterdir() if path.suffix.lower() in SUPPORTED_SUFFIXES]
    return sorted(paths, key=_natural_key)


def _normalize(array: np.ndarray) -> np.ndarray:
    if np.issubdtype(array.dtype, np.integer):
        scale = float(np.iinfo(array.dtype).max)
        return np.clip(array.astype(np.float32) / scale, 0.0, 1.0)

    array = array.astype(np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        raise ValueError("Image contains no finite pixels")
    low, high = np.percentile(array[finite], (0.5, 99.5))
    if high <= low:
        return np.zeros_like(array, dtype=np.float32)
    array = np.nan_to_num(array, nan=low, posinf=high, neginf=low)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


def read_grayscale(path: str | Path) -> np.ndarray:
    """Read an image as a normalized float32 grayscale array in [0, 1]."""
    path = Path(path)
    if path.suffix.lower() in {".fits", ".fit", ".fts"}:
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise ImportError("FITS input requires `pip install starlinc[fits]`") from exc
        array = np.asarray(fits.getdata(path)).squeeze()
        if array.ndim != 2:
            raise ValueError(f"Expected a 2-D FITS image, got shape {array.shape}: {path}")
        return _normalize(array)

    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError(f"Could not read image: {path}")
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    return _normalize(array)


def to_u8(array: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)


def write_image(path: str | Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Could not write image: {path}")

