from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .config import Config
from .stars import Stars, detect_stars


@dataclass
class Alignment:
    affine: np.ndarray | None
    n_inliers: int
    residual: float
    ok: bool
    source_indices: np.ndarray | None = None
    destination_indices: np.ndarray | None = None


def _triangle_descriptors(
    points: np.ndarray,
    min_side: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_points = len(points)
    if n_points < 3:
        return np.empty((0, 2)), np.empty((0, 3), dtype=np.int64)

    indices = np.array(list(combinations(range(n_points), 3)), dtype=np.int64)
    triangle_points = points[indices]
    first_second = np.linalg.norm(
        triangle_points[:, 0] - triangle_points[:, 1], axis=1
    )
    first_third = np.linalg.norm(
        triangle_points[:, 0] - triangle_points[:, 2], axis=1
    )
    second_third = np.linalg.norm(
        triangle_points[:, 1] - triangle_points[:, 2], axis=1
    )
    sides = np.stack([first_second, first_third, second_third], axis=1)
    sorted_sides = np.sort(sides, axis=1)
    short_side = sorted_sides[:, 0]
    middle_side = sorted_sides[:, 1]
    longest_side = sorted_sides[:, 2]
    longest_side_index = np.argmax(sides, axis=1)

    vertex_a = np.choose(longest_side_index, [0, 0, 1])
    vertex_b = np.choose(longest_side_index, [1, 2, 2])
    vertex_c = np.choose(longest_side_index, [2, 1, 0])
    point_a = triangle_points[np.arange(len(indices)), vertex_a]
    point_b = triangle_points[np.arange(len(indices)), vertex_b]
    point_c = triangle_points[np.arange(len(indices)), vertex_c]

    cross = (point_b[:, 0] - point_a[:, 0]) * (
        point_c[:, 1] - point_a[:, 1]
    ) - (point_b[:, 1] - point_a[:, 1]) * (point_c[:, 0] - point_a[:, 0])
    needs_swap = cross < 0
    vertex_a[needs_swap], vertex_b[needs_swap] = (
        vertex_b[needs_swap],
        vertex_a[needs_swap],
    )
    point_a[needs_swap], point_b[needs_swap] = (
        point_b[needs_swap].copy(),
        point_a[needs_swap].copy(),
    )

    double_area = np.abs(cross)
    valid = (
        (longest_side >= min_side)
        & (short_side > 0)
        & (double_area > 0.01 * longest_side * longest_side)
    )
    descriptors = np.column_stack(
        [
            short_side[valid] / longest_side[valid],
            middle_side[valid] / longest_side[valid],
        ]
    )
    local_vertices = np.column_stack([vertex_a, vertex_b, vertex_c])[valid]
    triangle_indices = np.take_along_axis(
        indices[valid], local_vertices, axis=1
    )
    return descriptors, triangle_indices


def _triangle_matches(
    source_points: np.ndarray,
    destination_points: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, np.ndarray]:
    source_descriptors, source_triangles = _triangle_descriptors(source_points)
    destination_descriptors, destination_triangles = _triangle_descriptors(
        destination_points
    )
    if len(source_descriptors) == 0 or len(destination_descriptors) == 0:
        return np.empty((0, 3, 2)), np.empty((0, 3, 2))

    descriptor_tree = cKDTree(destination_descriptors)
    descriptor_distances, descriptor_indices = descriptor_tree.query(
        source_descriptors,
        k=1,
        workers=-1,
    )
    keep = descriptor_distances < config.align_desc_tol
    if not keep.any():
        return np.empty((0, 3, 2)), np.empty((0, 3, 2))
    return (
        source_points[source_triangles[keep]],
        destination_points[destination_triangles[descriptor_indices[keep]]],
    )


def _fit_similarity(
    source: np.ndarray,
    destination: np.ndarray,
) -> np.ndarray | None:
    if len(source) < 2:
        return None
    rows = 2 * len(source)
    design = np.zeros((rows, 4), dtype=np.float64)
    target = np.empty(rows, dtype=np.float64)
    design[0::2, 0] = source[:, 0]
    design[0::2, 1] = -source[:, 1]
    design[0::2, 2] = 1.0
    design[1::2, 0] = source[:, 1]
    design[1::2, 1] = source[:, 0]
    design[1::2, 3] = 1.0
    target[0::2] = destination[:, 0]
    target[1::2] = destination[:, 1]
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    scale_a, scale_b, translate_x, translate_y = solution
    if scale_a * scale_a + scale_b * scale_b < 1e-12:
        return None
    return np.array(
        [
            [scale_a, -scale_b, translate_x],
            [scale_b, scale_a, translate_y],
        ],
        dtype=np.float64,
    )


def _count_inliers(
    affine: np.ndarray,
    source: np.ndarray,
    destination: np.ndarray,
    threshold: float,
) -> tuple[int, np.ndarray]:
    predicted = source @ affine[:, :2].T + affine[:, 2]
    residual = np.linalg.norm(predicted - destination, axis=1)
    return int(np.sum(residual < threshold)), residual


def _nearest_indices(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(
        query[:, None, :] - reference[None, :, :], axis=2
    )
    return np.argmin(distances, axis=1)


def _triangle_pairs(
    source_triangles: np.ndarray,
    destination_triangles: np.ndarray,
) -> np.ndarray:
    source_points = source_triangles.reshape(-1, 2)
    destination_points = destination_triangles.reshape(-1, 2)
    pairs = np.hstack([source_points, destination_points])
    return np.unique(np.round(pairs, 5), axis=0)


def _best_triangle_model(
    source_triangles: np.ndarray,
    destination_triangles: np.ndarray,
    source_all: np.ndarray,
    destination_all: np.ndarray,
    config: Config,
) -> tuple[np.ndarray | None, int]:
    candidate_count = len(source_triangles)
    candidate_indices = np.arange(candidate_count)
    if candidate_count > 1000:
        rng = np.random.default_rng(0)
        candidate_indices = rng.choice(candidate_count, 1000, replace=False)

    best_affine = None
    best_inlier_count = 0
    for index in candidate_indices:
        affine = _fit_similarity(
            source_triangles[index],
            destination_triangles[index],
        )
        if affine is None:
            continue
        inlier_count, _ = _count_inliers(
            affine,
            source_all,
            destination_all,
            config.align_ransac_px,
        )
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_affine = affine
    return best_affine, best_inlier_count


def _refine_model(
    affine: np.ndarray,
    source_all: np.ndarray,
    destination_all: np.ndarray,
    config: Config,
) -> np.ndarray | None:
    _, residual = _count_inliers(
        affine,
        source_all,
        destination_all,
        config.align_ransac_px,
    )
    inlier_mask = residual < config.align_ransac_px
    if inlier_mask.sum() < 3:
        return affine
    return _fit_similarity(
        source_all[inlier_mask],
        destination_all[inlier_mask],
    )


def estimate_similarity(
    source_points: np.ndarray,
    destination_points: np.ndarray,
    config: Config,
) -> Alignment:
    source_triangles, destination_triangles = _triangle_matches(
        source_points,
        destination_points,
        config,
    )
    pairs = _triangle_pairs(source_triangles, destination_triangles)
    if len(pairs) < 3:
        return Alignment(None, 0, np.inf, False)

    source_all = pairs[:, :2]
    destination_all = pairs[:, 2:]
    best_affine, best_inlier_count = _best_triangle_model(
        source_triangles,
        destination_triangles,
        source_all,
        destination_all,
        config,
    )
    if best_affine is None or best_inlier_count < 3:
        return Alignment(None, best_inlier_count, np.inf, False)

    affine = _refine_model(
        best_affine,
        source_all,
        destination_all,
        config,
    )
    if affine is None:
        return Alignment(None, 0, np.inf, False)

    _, residual = _count_inliers(
        affine,
        source_all,
        destination_all,
        config.align_ransac_px,
    )
    inlier_mask = residual < config.align_ransac_px
    n_inliers = int(inlier_mask.sum())
    median_residual = (
        float(np.median(residual[inlier_mask])) if n_inliers else np.inf
    )
    ok = (
        n_inliers >= config.align_min_inliers
        and median_residual <= config.align_max_residual
    )
    source_indices = _nearest_indices(
        source_all[inlier_mask],
        source_points,
    )
    destination_indices = _nearest_indices(
        destination_all[inlier_mask],
        destination_points,
    )
    unique_pairs = np.unique(
        np.column_stack([source_indices, destination_indices]),
        axis=0,
    )
    return Alignment(
        affine,
        n_inliers,
        median_residual,
        bool(ok),
        source_indices=unique_pairs[:, 0],
        destination_indices=unique_pairs[:, 1],
    )


def align_to_target(
    target_stars: Stars,
    donor_image: np.ndarray,
    config: Config,
    donor_mask: np.ndarray | None = None,
) -> Alignment:
    donor_stars = detect_stars(
        donor_image,
        config,
        max_stars=config.align_max_stars,
        exclude=(
            None if donor_mask is None else np.asarray(donor_mask, dtype=bool)
        ),
    )
    aligned_target_stars = target_stars.head(config.align_max_stars)
    if len(donor_stars) < 3 or len(aligned_target_stars) < 3:
        return Alignment(None, 0, np.inf, False)
    return estimate_similarity(
        donor_stars.xy,
        aligned_target_stars.xy,
        config,
    )


def warp_to_target(
    image: np.ndarray,
    affine: np.ndarray,
    shape: tuple[int, int],
    nearest: bool = False,
    border: float = 0.0,
) -> np.ndarray:
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(
        np.asarray(image, dtype=np.float32),
        affine.astype(np.float64),
        (shape[1], shape[0]),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def warp_tile(
    image: np.ndarray,
    affine: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    height: int,
    nearest: bool = False,
) -> np.ndarray:
    shifted = np.array(affine, dtype=np.float64, copy=True)
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    return warp_to_target(
        image,
        shifted,
        (height, width),
        nearest=nearest,
    )
