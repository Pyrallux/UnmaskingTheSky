"""Inter-frame registration and SSIM difference cues."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def align_translation(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Align ``moving`` to ``reference`` with an ECC translation transform."""
    if reference.shape != moving.shape:
        raise ValueError(f"Frame shapes differ: {reference.shape} and {moving.shape}")
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(
            reference,
            moving,
            warp,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5),
        )
        return cv2.warpAffine(
            moving,
            warp,
            (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error:
        return moving


def difference_map(reference: np.ndarray, comparison: np.ndarray, align: bool = True) -> np.ndarray:
    """Return the clipped ``1 - SSIM`` map for two normalized frames."""
    if reference.shape != comparison.shape:
        raise ValueError(f"Frame shapes differ: {reference.shape} and {comparison.shape}")
    if min(reference.shape) < 7:
        raise ValueError("SSIM requires images at least 7 pixels wide and high")
    comparison = align_translation(reference, comparison) if align else comparison
    _, similarity = structural_similarity(reference, comparison, full=True, data_range=1.0)
    return np.clip(1.0 - similarity, 0.0, 1.0).astype(np.float32)


def build_difference_stack(
    reference: np.ndarray,
    comparisons: list[np.ndarray],
    count: int = 29,
    align: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build classifier cues and their non-padded average."""
    maps = [difference_map(reference, image, align=align) for image in comparisons[:count]]
    actual_count = len(maps)
    if not maps:
        raise ValueError("At least one comparison frame is required")
    average = np.mean(maps, axis=0, dtype=np.float32)
    maps.extend(np.zeros_like(reference, dtype=np.float32) for _ in range(count - len(maps)))
    stack = np.stack([np.repeat(item[None, ...], 3, axis=0) for item in maps], axis=0)
    return stack.astype(np.float32), average.astype(np.float32), actual_count

