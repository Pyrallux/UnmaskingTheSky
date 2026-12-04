from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .pipeline import evenly_spaced

IMAGE_GAP_PX = 16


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


def _gray_rgb(
    image: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray:
    scaled = (np.nan_to_num(image, nan=lower) - lower) / (upper - lower)
    scaled = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(scaled, cv2.COLOR_GRAY2RGB)


def _image_row(
    images: list[np.ndarray],
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    frames = []
    for image in images:
        if lower is None or upper is None:
            image_lower, image_upper = _limits(image)
        else:
            image_lower, image_upper = lower, upper
        frames.append(_gray_rgb(image, image_lower, image_upper))
    height = max(frame.shape[0] for frame in frames)
    width = sum(frame.shape[1] for frame in frames)
    width += IMAGE_GAP_PX * (len(frames) - 1)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    starts = []
    x = 0
    for frame in frames:
        canvas[: frame.shape[0], x : x + frame.shape[1]] = frame
        starts.append((x, frame.shape[1]))
        x += frame.shape[1] + IMAGE_GAP_PX
    return canvas, starts


def _title_row(
    axis,
    canvas: np.ndarray,
    starts: list[tuple[int, int]],
    titles: list[str],
) -> None:
    width = canvas.shape[1]
    for (start, image_width), title in zip(starts, titles, strict=True):
        axis.text(
            (start + image_width / 2.0) / width,
            1.01,
            title,
            transform=axis.transAxes,
            fontsize=12,
            ha="center",
            va="bottom",
            clip_on=False,
        )


def _save(
    fig,
    path: str,
    title: str | None = None,
    tight: bool = True,
) -> None:
    if title:
        fig.suptitle(title, fontsize=13)
    if tight:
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
    canvas, target_width, gap = _side_by_side(target, donor)
    for x, y in target_stars.xy:
        cv2.circle(
            canvas,
            (int(round(x)), int(round(y))),
            6,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )
    donor_offset = target_width + gap
    for x, y in donor_stars.xy:
        cv2.circle(
            canvas,
            (int(round(x)) + donor_offset, int(round(y))),
            6,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )
    donor_width = canvas.shape[1] - target_width - gap
    fig, axis = plt.subplots(figsize=(12, 6.5), dpi=150)
    axis.imshow(canvas)
    _title_row(
        axis,
        canvas,
        [(0, target_width), (donor_offset, donor_width)],
        [
            f"Damaged Target: {len(target_stars)} Detected Features",
            f"Donor: {len(donor_stars)} Detected Features",
        ],
    )
    axis.axis("off")
    _save(fig, path, "Visualization of Detected Features")


def _side_by_side(
    target: np.ndarray,
    donor: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    target_rgb = cv2.cvtColor(_to_u8(target), cv2.COLOR_GRAY2RGB)
    donor_rgb = cv2.cvtColor(_to_u8(donor), cv2.COLOR_GRAY2RGB)
    gap = IMAGE_GAP_PX
    height = max(target_rgb.shape[0], donor_rgb.shape[0])
    width = target_rgb.shape[1] + gap + donor_rgb.shape[1]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[: target_rgb.shape[0], : target_rgb.shape[1]] = target_rgb
    canvas[: donor_rgb.shape[0], target_rgb.shape[1] + gap :] = donor_rgb
    return canvas, target_rgb.shape[1], gap


def save_match_panel(
    target: np.ndarray,
    donor: np.ndarray,
    target_stars,
    donor_stars,
    alignment,
    path: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas, target_width, gap = _side_by_side(target, donor)
    donor_offset = target_width + gap
    donor_width = canvas.shape[1] - donor_offset
    starts = [(0, target_width), (donor_offset, donor_width)]
    if (
        alignment.source_indices is None
        or alignment.destination_indices is None
    ):
        fig, axis = plt.subplots(figsize=(14, 5), dpi=150)
        axis.imshow(canvas)
        _title_row(
            axis,
            canvas,
            starts,
            ["Damaged Target", "Donor"],
        )
        axis.axis("off")
        _save(fig, path, "No alignment matches")
        return

    for target_index, donor_index in zip(
        alignment.destination_indices,
        alignment.source_indices,
        strict=True,
    ):
        target_x, target_y = target_stars.xy[int(target_index)]
        donor_x, donor_y = donor_stars.xy[int(donor_index)]
        target_point = (int(round(target_x)), int(round(target_y)))
        donor_point = (
            int(round(donor_x)) + target_width + gap,
            int(round(donor_y)),
        )
        cv2.line(
            canvas,
            target_point,
            donor_point,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            target_point,
            4,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            donor_point,
            4,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
    fig, axis = plt.subplots(figsize=(14, 5), dpi=150)
    axis.imshow(canvas)
    _title_row(
        axis,
        canvas,
        starts,
        ["Damaged Target", "Donor"],
    )
    axis.axis("off")
    title = (
        "Visualization of Star Matches Between Target and Donor "
        f"({alignment.n_inliers})"
    )
    _save(fig, path, title)


def _as_homography(affine: np.ndarray) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2] = np.asarray(affine, dtype=np.float64)
    return matrix


def _project_corners(shape: tuple[int, int], matrix: np.ndarray) -> np.ndarray:
    height, width = shape
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    homogeneous = np.column_stack([corners, np.ones(len(corners))])
    projected = homogeneous @ matrix.T
    return projected[:, :2] / projected[:, 2:3]


def _rgba_layer(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lower, upper = _limits(image)
    scaled = (np.nan_to_num(image, nan=lower) - lower) / (upper - lower)
    layer = np.zeros((*image.shape, 4), dtype=np.float32)
    layer[..., :3] = np.clip(scaled, 0.0, 1.0)[..., None]
    layer[..., 3] = valid.astype(np.float32)
    return layer


def _crop_reference(
    reference: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = reference.shape
    crop_height = max(int(round(height * fraction)), 1)
    crop_width = max(int(round(width * fraction)), 1)
    y0 = (height - crop_height) // 2
    x0 = (width - crop_width) // 2
    matrix = np.array(
        [[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    cropped = reference[y0 : y0 + crop_height, x0 : x0 + crop_width]
    return cropped, matrix


def _donor_crop_side(
    size: int,
    reference_fraction: float,
    overlap: float,
) -> int:
    reference_size = max(int(round(size * reference_fraction)), 1)
    left = (size - reference_size) // 2
    right = size - reference_size - left
    max_side = int(np.floor(np.sqrt(overlap) * reference_size))
    return max(min(left, right) + max_side, 1)


def _crop_donor(
    image: np.ndarray,
    valid: np.ndarray,
    affine: np.ndarray,
    corner: int,
    reference_fraction: float,
    overlap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape
    crop_height = _donor_crop_side(height, reference_fraction, overlap)
    crop_width = _donor_crop_side(width, reference_fraction, overlap)
    left = corner in (0, 3)
    top = corner in (0, 1)
    x0 = 0 if left else width - crop_width
    y0 = 0 if top else height - crop_height
    crop_matrix = np.array(
        [[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    matrix = _as_homography(affine) @ crop_matrix
    cropped = image[y0 : y0 + crop_height, x0 : x0 + crop_width]
    cropped_valid = valid[y0 : y0 + crop_height, x0 : x0 + crop_width]
    return cropped, matrix[:2], cropped_valid


def _fusion_canvas(
    reference: np.ndarray,
    donors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    reference_matrix: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    list[tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    layers = []
    if reference_matrix is None:
        reference_matrix = np.eye(3, dtype=np.float64)
    corners = [_project_corners(reference.shape, reference_matrix)]
    for image, affine, valid in donors:
        matrix = _as_homography(affine)
        corners.append(_project_corners(image.shape, matrix))
        layers.append((image, valid, matrix))
    stacked = np.vstack(corners)
    low = np.floor(stacked.min(axis=0)) - 12.0
    high = np.ceil(stacked.max(axis=0)) + 12.0
    translation = np.array(
        [
            [1.0, 0.0, -low[0]],
            [0.0, 1.0, -low[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    width = max(int(round(high[0] - low[0])), 1)
    height = max(int(round(high[1] - low[1])), 1)
    reference_layer = _rgba_layer(
        reference,
        np.ones(reference.shape, dtype=bool),
    )
    warped_reference = cv2.warpPerspective(
        reference_layer,
        translation @ reference_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    for image, valid, matrix in layers:
        warped = cv2.warpPerspective(
            _rgba_layer(image, valid),
            translation @ matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        alpha = warped[..., 3:4] * 0.5
        canvas = canvas * (1.0 - alpha) + warped[..., :3] * alpha
    return (
        canvas,
        warped_reference,
        translation,
        width,
        height,
        layers,
    )


def _donor_mean_canvas(
    layers: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    translation: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    total = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    for image, valid, matrix in layers:
        warped = cv2.warpPerspective(
            _rgba_layer(image, valid),
            translation @ matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        coverage = (warped[..., 3:4] > 0.5).astype(np.float32)
        total += warped[..., :3] * coverage
        weights += coverage
    return np.divide(
        total,
        weights,
        out=np.zeros_like(total),
        where=weights > 0,
    )


def save_fusion_panel(
    reference: np.ndarray,
    donors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    path: str,
    reference_fraction: float = 0.62,
    overlap: float = 0.33,
    max_donors: int = 4,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cropped, reference_matrix = _crop_reference(reference, reference_fraction)
    selected = evenly_spaced(donors, max_donors)
    cropped_donors = [
        _crop_donor(
            image,
            valid,
            affine,
            index % 4,
            reference_fraction,
            overlap,
        )
        for index, (image, affine, valid) in enumerate(selected)
    ]
    (
        canvas,
        warped_reference,
        translation,
        width,
        height,
        layers,
    ) = _fusion_canvas(cropped, cropped_donors, reference_matrix)
    donor_mean = _donor_mean_canvas(
        layers,
        translation,
        width,
        height,
    )
    alpha = warped_reference[..., 3:4]
    canvas = canvas * (1.0 - alpha) + donor_mean * alpha
    fig, axis = plt.subplots(figsize=(10, 7), dpi=150)
    axis.imshow(canvas, extent=(0, width, height, 0))
    anchors = (
        ("left", "top"),
        ("right", "top"),
        ("right", "bottom"),
        ("left", "bottom"),
    )
    colors = ("tab:red", "tab:orange", "tab:purple", "tab:blue")
    for index, (image, _, matrix) in enumerate(layers):
        outline = _project_corners(
            image.shape,
            translation @ matrix,
        )
        outline = np.vstack([outline, outline[:1]])
        color = colors[index % len(colors)]
        axis.plot(
            outline[:, 0],
            outline[:, 1],
            color=color,
            linestyle="--",
            linewidth=1.0,
            zorder=5,
        )
        corner = index % len(anchors)
        horizontal, vertical = anchors[corner]
        axis.text(
            outline[corner, 0],
            outline[corner, 1],
            f"D{index + 1}",
            color="white",
            fontsize=8,
            fontweight="bold",
            ha=horizontal,
            va=vertical,
            clip_on=False,
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": color,
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
    border = _project_corners(
        cropped.shape,
        translation @ reference_matrix,
    )
    border = np.vstack([border, border[:1]])
    axis.plot(
        border[:, 0],
        border[:, 1],
        color="white",
        linewidth=1.5,
        zorder=4,
    )
    axis.set_aspect("equal")
    axis.axis("off")
    _save(fig, path, "Visualization of Image Alignment and Fusion")


def _difference_panel(
    axis,
    difference: np.ndarray,
    mask: np.ndarray | None,
    title: str,
):
    difference = np.nan_to_num(difference, nan=0.0)
    limit = float(np.percentile(np.abs(difference), 99.9))
    if not np.isfinite(limit) or limit <= 0:
        limit = 1.0
    image = axis.imshow(
        difference,
        cmap="PiYG",
        vmin=-limit,
        vmax=limit,
        origin="upper",
    )
    axis.set_title(title)
    axis.axis("off")
    average = (
        float(difference[mask].mean())
        if mask is not None and mask.any()
        else float(difference.mean())
    )
    axis.text(
        0.97,
        0.97,
        f"avg. diff = {average:.1f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
        },
    )
    return image


def save_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    path: str,
    starlinc_mask: np.ndarray | None = None,
    hole: np.ndarray | None = None,
    synthetic: bool = False,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lower, upper = _limits(original)
    masked = original.copy()
    if starlinc_mask is not None:
        masked[starlinc_mask] = 0
    if synthetic:
        fig = plt.figure(figsize=(15.6, 11), dpi=150)
        top_axis = fig.add_axes([0.04, 0.503, 0.92, 0.427])
        top_canvas, starts = _image_row(
            [original, masked, reconstructed],
            lower,
            upper,
        )
        top_axis.imshow(top_canvas)
        top_axis.axis("off")
        _title_row(
            top_axis,
            top_canvas,
            starts,
            [
                "(1) Original Image (Before Trail Added)",
                "(2) Image Masked With STARLINC",
                "(3) Reconstructed Image",
            ],
        )
        figure_width_px = fig.get_figwidth() * fig.dpi
        figure_height_px = fig.get_figheight() * fig.dpi
        bottom = 0.06
        height = 0.36
        axis_width = (height * figure_height_px) / figure_width_px
        gap = IMAGE_GAP_PX / figure_width_px
        total_width = 2.0 * axis_width + gap
        left = (1.0 - total_width) / 2.0
        left_diff = [left, bottom, axis_width, height]
        right_diff = [
            left + axis_width + gap,
            bottom,
            axis_width,
            height,
        ]
        right_cbar = [
            right_diff[0] + axis_width + 0.006,
            bottom,
            0.012,
            height,
        ]
        left_diff_axis = fig.add_axes(left_diff)
        right_diff_axis = fig.add_axes(right_diff)
        difference = original.astype(np.float32) - reconstructed.astype(
            np.float32
        )
        starlinc_difference = original.astype(np.float32) - masked.astype(
            np.float32
        )
        _difference_panel(
            left_diff_axis,
            starlinc_difference,
            starlinc_mask,
            "Difference Between (1) and (2)",
        )
        difference_image = _difference_panel(
            right_diff_axis,
            difference,
            hole,
            "Difference Between (1) and (3)",
        )
        fig.colorbar(difference_image, cax=fig.add_axes(right_cbar))
        _save(
            fig,
            path,
            "Visualization of Reconstruction Accuracy",
            tight=False,
        )
    else:
        images = [original]
        titles = ["Original Image"]
        if starlinc_mask is not None:
            images.append(masked)
            titles.append("Image Masked With STARLINC")
        images.append(reconstructed)
        titles.append("Reconstructed Image")
        top_canvas, starts = _image_row(images, lower, upper)
        fig, axis = plt.subplots(figsize=(15.6, 6.5), dpi=150)
        axis.imshow(top_canvas)
        axis.axis("off")
        _title_row(axis, top_canvas, starts, titles)
        _save(fig, path, "Visualization of Reconstruction Accuracy")


def save_summary_chart(rows: list[dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    labels = [str(row["target"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    for axis, key, title, label in (
        (axes[0], "psnr", "Peak Signal-to-Noise Ratio (PSNR) in Hole", "dB"),
        (
            axes[1],
            "ssim",
            "Structural Similarity Index Measure (SSIM) in Hole",
            "SSIM",
        ),
        (axes[2], "mae", "Mean Absolute Error (MAE)", "ADU"),
    ):
        values = [float(row[key]) for row in rows]
        axis.bar(labels, values)
        axis.set_title(title)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=30, labelsize=7)
    _save(fig, path)
