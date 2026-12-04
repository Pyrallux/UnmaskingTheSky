from __future__ import annotations

import glob
import os

import numpy as np

from .fits_io import frame_stem, read_fits, read_mask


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


def load_sequence(
    frames_dir: str,
    masks_dir: str | None = None,
    pattern: str = "*.fits",
    require_masks: bool = False,
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    paths = sorted(glob.glob(os.path.join(frames_dir, pattern)))
    if not paths:
        raise FileNotFoundError(
            f"no frames matching {pattern!r} in {frames_dir}"
        )
    images = []
    masks = []
    for path in paths:
        image, _ = read_fits(path)
        mask_path = find_mask(masks_dir, path)
        if mask_path is None and require_masks:
            raise FileNotFoundError(f"no mask for {path} in {masks_dir}")
        if mask_path is None:
            mask = np.zeros(image.shape, dtype=bool)
        else:
            mask = read_mask(mask_path)
        if mask.shape != image.shape:
            raise ValueError(
                f"mask shape {mask.shape} != image shape {image.shape}: "
                f"{mask_path}"
            )
        images.append(image)
        masks.append(mask)
    return paths, images, masks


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
