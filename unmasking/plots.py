from __future__ import annotations

import math
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


def _limits(image: np.ndarray, low: float = 1.0, high: float = 99.5):
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0, 1.0
    lower, upper = np.percentile(finite, [low, high])
    if upper <= lower:
        upper = lower + 1.0
    return float(lower), float(upper)


def _show_gray(axis, image: np.ndarray, lower: float, upper: float) -> None:
    axis.imshow(
        image,
        cmap="gray",
        vmin=lower,
        vmax=upper,
        origin="lower",
        interpolation="nearest",
    )
    axis.axis("off")


def _to_u8(image: np.ndarray) -> np.ndarray:
    lower, upper = _limits(image)
    scaled = (np.nan_to_num(image, nan=lower) - lower) / (upper - lower)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _save(fig, path: str, title: str | None = None) -> None:
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    path: str,
    title: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lower, upper = _limits(image)
    fig, axis = plt.subplots(figsize=(7, 6), dpi=150)
    _show_gray(axis, image, lower, upper)
    if mask.any():
        axis.contour(mask, colors="tab:red", linewidths=0.8)
    axis.set_title(title, fontsize=9)
    _save(fig, path)


def save_feature_panel(
    target: np.ndarray,
    donor: np.ndarray,
    target_stars,
    donor_stars,
    path: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    for axis, image, stars, label in (
        (axes[0], target, target_stars, "damaged target"),
        (axes[1], donor, donor_stars, "donor"),
    ):
        lower, upper = _limits(image)
        _show_gray(axis, image, lower, upper)
        for x, y in stars.xy:
            axis.add_patch(
                Circle(
                    (float(x), float(y)),
                    radius=6.0,
                    fill=False,
                    color="red",
                    linewidth=0.8,
                )
            )
        axis.set_title(f"{label}: {len(stars)} detected features")
    _save(
        fig,
        path,
        "Features above the detection threshold (red)",
    )


def save_match_panel(
    target: np.ndarray,
    donor: np.ndarray,
    target_stars,
    donor_stars,
    alignment,
    path: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    target_u8 = _to_u8(target)
    donor_u8 = _to_u8(donor)
    if (
        alignment.source_indices is None
        or alignment.destination_indices is None
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
        _show_gray(axes[0], target, *_limits(target))
        _show_gray(axes[1], donor, *_limits(donor))
        _save(fig, path, "No alignment matches")
        return

    target_keypoints = [
        cv2.KeyPoint(float(x), float(y), 5) for x, y in target_stars.xy
    ]
    donor_keypoints = [
        cv2.KeyPoint(float(x), float(y), 5) for x, y in donor_stars.xy
    ]
    matches = [
        cv2.DMatch(int(target_index), int(donor_index), 0.0)
        for target_index, donor_index in zip(
            alignment.destination_indices,
            alignment.source_indices,
            strict=True,
        )
    ]
    drawn = cv2.drawMatches(
        target_u8,
        target_keypoints,
        donor_u8,
        donor_keypoints,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 160, 0),
        flags=2,
    )
    drawn = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
    fig, axis = plt.subplots(figsize=(14, 5), dpi=150)
    axis.imshow(drawn)
    axis.axis("off")
    title = (
        f"{alignment.n_inliers} star matches, "
        f"median residual {alignment.residual:.3f} px"
    )
    _save(fig, path, title)


def save_fusion_panel(
    reconstructed: np.ndarray,
    confidence: np.ndarray,
    donor_overlays: list[tuple[str, np.ndarray]],
    path: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    panel_count = 2 + len(donor_overlays)
    columns = min(4, panel_count)
    rows = max(1, math.ceil(panel_count / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.0 * columns, 3.6 * rows),
        dpi=150,
        squeeze=False,
    )
    flat = axes.ravel()
    lower, upper = _limits(reconstructed)
    _show_gray(flat[0], reconstructed, lower, upper)
    flat[0].set_title("reconstructed")
    for axis, (label, warped) in zip(
        flat[1 : 1 + len(donor_overlays)],
        donor_overlays,
        strict=True,
    ):
        blended = 0.65 * reconstructed + 0.35 * warped
        _show_gray(axis, blended, lower, upper)
        axis.set_title(label)
    confidence_axis = flat[1 + len(donor_overlays)]
    confidence_image = confidence_axis.imshow(
        confidence,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        origin="lower",
    )
    confidence_axis.set_title("confidence")
    confidence_axis.axis("off")
    fig.colorbar(confidence_image, ax=confidence_axis, fraction=0.046)
    for axis in flat[panel_count:]:
        axis.axis("off")
    _save(fig, path)


def save_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    reference: np.ndarray | None,
    hole: np.ndarray | None,
    stats: dict | None,
    path: str,
    show_metrics: bool,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lower, upper = _limits(original)
    has_intensity = (
        show_metrics
        and reference is not None
        and hole is not None
        and stats is not None
        and hole.any()
    )
    panel_count = 3 if has_intensity else 2
    fig, axes = plt.subplots(
        1, panel_count, figsize=(5.2 * panel_count, 5), dpi=150
    )
    _show_gray(axes[0], original, lower, upper)
    axes[0].set_title("original with trail")
    _show_gray(axes[1], reconstructed, lower, upper)
    axes[1].set_title("reconstructed")
    if has_intensity:
        reference_values = reference[hole]
        reconstructed_values = reconstructed[hole]
        axes[2].scatter(
            reference_values,
            reconstructed_values,
            s=2,
            alpha=0.35,
            color="tab:blue",
            edgecolors="none",
        )
        low = float(
            min(np.nanmin(reference_values), np.nanmin(reconstructed_values))
        )
        high = float(
            max(np.nanmax(reference_values), np.nanmax(reconstructed_values))
        )
        axes[2].plot([low, high], [low, high], color="black", linewidth=0.8)
        axes[2].set(
            xlabel="clean original intensity (ADU)",
            ylabel="reconstructed intensity (ADU)",
        )
        axes[2].set_title("masked-area intensity comparison")
        axes[2].grid(alpha=0.25)
    title = None
    if show_metrics and stats is not None:
        title = (
            f"PSNR {stats.get('psnr', float('nan')):.2f} dB | "
            f"SSIM {stats.get('ssim', float('nan')):.3f} | "
            f"MAE {stats.get('mae', float('nan')):.1f} ADU | "
            f"mean {stats.get('difference_mean', float('nan')):.2f} | "
            f"std {stats.get('difference_std', float('nan')):.2f}"
        )
    _save(fig, path, title)


def save_summary_chart(rows: list[dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    labels = [str(row["target"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    for axis, key, title, label in (
        (axes[0], "psnr", "PSNR in hole", "dB"),
        (axes[1], "ssim", "SSIM in hole", "SSIM"),
        (axes[2], "mae", "Mean absolute error", "ADU"),
    ):
        values = [float(row[key]) for row in rows]
        axis.bar(labels, values)
        axis.set_title(title)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=30, labelsize=7)
    _save(fig, path)
