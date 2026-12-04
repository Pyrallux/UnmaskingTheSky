from __future__ import annotations

import glob
import os

import numpy as np

from .fits_io import frame_stem


def local_path(value: str) -> str:
    if os.sep != "\\":
        return value.replace("\\", os.sep)
    return value


def find_mask(masks_dir: str | None, frame_path: str) -> str | None:
    if not masks_dir:
        return None
    stem = frame_stem(frame_path)
    for suffix in (".fits", ".npy", ".png", ".tif", ".tiff"):
        candidate = os.path.join(masks_dir, stem + suffix)
        if os.path.exists(candidate):
            return candidate
    return None


def missing_mask_stems(
    frames_dir: str,
    masks_dir: str,
    pattern: str = "*.fits",
) -> set[str]:
    frame_stems = {
        frame_stem(path)
        for path in glob.glob(os.path.join(frames_dir, pattern))
    }
    mask_stems = {
        frame_stem(path)
        for path in glob.glob(os.path.join(masks_dir, "*.fits"))
    }
    return frame_stems - mask_stems


def evenly_spaced(items: list, maximum: int) -> list:
    if maximum <= 0 or len(items) <= maximum:
        return items
    picks = np.linspace(0, len(items) - 1, maximum).round().astype(int)
    return [items[index] for index in dict.fromkeys(picks.tolist())]


def select_donor_indices(
    target_index: int,
    frame_count: int,
    max_donors: int,
    excluded: set[int] | None = None,
) -> list[int]:
    excluded = excluded or set()
    candidates = [
        index
        for index in range(frame_count)
        if index != target_index and index not in excluded
    ]
    candidates.sort(key=lambda index: abs(index - target_index))
    if max_donors > 0:
        candidates = candidates[:max_donors]
    return sorted(candidates)
