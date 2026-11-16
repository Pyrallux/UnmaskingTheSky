"""Star-pattern alignment: triangle invariants, RANSAC similarity, sub-pixel warp.

This is the detect -> describe -> match -> robust-fit structure from the course
feature-matching assignment, with star geometry replacing SIFT appearance.
"""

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
    affine: np.ndarray | None  # 2x3, maps donor pixel coordinates to target pixels
    n_inliers: int
    n_matches: int
    residual: float
    ok: bool
    src_indices: np.ndarray | None = None  # donor star indices of inlier pairs
    dst_indices: np.ndarray | None = None  # target star indices of inlier pairs


def _triangle_descriptors(
    points: np.ndarray, min_side: float = 6.0
) -> tuple[np.ndarray, np.ndarray]:
    """Scale/rotation/translation-invariant descriptors and canonical vertices.

    A triangle is described by its two side ratios.  Vertices are ordered so the
    longest side runs first and the third vertex is counter-clockwise; that makes
    the three point correspondences unambiguous under a similarity transform.
    """
    n = len(points)
    if n < 3:
        return np.empty((0, 2)), np.empty((0, 3), dtype=np.int64)

    idx = np.array(list(combinations(range(n), 3)), dtype=np.int64)
    p = points[idx]  # (m, 3, 2)
    d01 = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    d02 = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    d12 = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
    sides = np.stack([d01, d02, d12], axis=1)
    sorted_sides = np.sort(sides, axis=1)
    short = sorted_sides[:, 0]
    middle = sorted_sides[:, 1]
    long_side = sorted_sides[:, 2]
    which = np.argmax(sides, axis=1)

    # Endpoint pair opposite the selected longest side.
    a = np.choose(which, [0, 0, 1])
    b = np.choose(which, [1, 2, 2])
    c = np.choose(which, [2, 1, 0])
    u = p[np.arange(len(idx)), a]
    v = p[np.arange(len(idx)), b]
    w = p[np.arange(len(idx)), c]

    cross = (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (
        w[:, 0] - u[:, 0]
    )
    swap = cross < 0
    a[swap], b[swap] = b[swap], a[swap]
    u[swap], v[swap] = v[swap].copy(), u[swap].copy()

    area2 = np.abs(cross)

    valid = (
        (long_side >= min_side) & (short > 0) & (area2 > 0.01 * long_side * long_side)
    )
    desc = np.column_stack(
        [short[valid] / long_side[valid], middle[valid] / long_side[valid]]
    )
    # a/b/c are local vertex numbers (0..2); map them back to star indices.
    local = np.column_stack([a, b, c])[valid]
    tri = np.take_along_axis(idx[valid], local, axis=1)
    return desc, tri


def _triangle_matches(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    """Return matched triangle vertex triples, shape (m, 3, 2) each."""
    src_desc, src_tri = _triangle_descriptors(src_points)
    dst_desc, dst_tri = _triangle_descriptors(dst_points)
    if len(src_desc) == 0 or len(dst_desc) == 0:
        return np.empty((0, 3, 2)), np.empty((0, 3, 2))

    tree = cKDTree(dst_desc)
    distances, indices = tree.query(src_desc, k=1, workers=-1)
    keep = distances < cfg.align_desc_tol
    if not keep.any():
        return np.empty((0, 3, 2)), np.empty((0, 3, 2))
    return src_points[src_tri[keep]], dst_points[dst_tri[indices[keep]]]


def _fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares similarity ``dst = [a -b; b a] src + t``."""
    if len(src) < 2:
        return None
    rows = 2 * len(src)
    design = np.zeros((rows, 4), dtype=np.float64)
    target = np.empty(rows, dtype=np.float64)
    design[0::2, 0] = src[:, 0]
    design[0::2, 1] = -src[:, 1]
    design[0::2, 2] = 1.0
    design[1::2, 0] = src[:, 1]
    design[1::2, 1] = src[:, 0]
    design[1::2, 3] = 1.0
    target[0::2] = dst[:, 0]
    target[1::2] = dst[:, 1]
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    a, b, tx, ty = solution
    if a * a + b * b < 1e-12:
        return None
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def _count_inliers(
    affine: np.ndarray, src: np.ndarray, dst: np.ndarray, threshold: float
) -> tuple[int, np.ndarray]:
    predicted = src @ affine[:, :2].T + affine[:, 2]
    residual = np.linalg.norm(predicted - dst, axis=1)
    return int(np.sum(residual < threshold)), residual


def _nearest_indices(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(query[:, None, :] - reference[None, :, :], axis=2)
    return np.argmin(distances, axis=1)


def estimate_similarity(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    cfg: Config,
) -> Alignment:
    """Estimate the similarity transform mapping ``src_points`` to ``dst_points``.

    A triangle match supplies three point correspondences, which is a minimal set
    for a similarity.  We try a sample of those minimal sets and keep the one with
    the most inliers among all unique star pairs.  This avoids the degenerate
    scale-zero solution that point-level RANSAC likes when many triangles have
    similar shapes.
    """
    src_tri, dst_tri = _triangle_matches(src_points, dst_points, cfg)

    src_pts = src_tri.reshape(-1, 2)
    dst_pts = dst_tri.reshape(-1, 2)
    pairs = np.hstack([src_pts, dst_pts])
    pairs = np.unique(np.round(pairs, 5), axis=0)
    if len(pairs) < 3:
        return Alignment(None, 0, len(pairs), np.inf, False)
    src_all, dst_all = pairs[:, :2], pairs[:, 2:]
    n_matches = len(src_all)

    n_candidates = len(src_tri)
    sample = np.arange(n_candidates)
    if n_candidates > 1000:
        rng = np.random.default_rng(0)
        sample = rng.choice(n_candidates, 1000, replace=False)

    best_affine = None
    best_count = 0
    for index in sample:
        affine = _fit_similarity(src_tri[index], dst_tri[index])
        if affine is None:
            continue
        count, _ = _count_inliers(affine, src_all, dst_all, cfg.align_ransac_px)
        if count > best_count:
            best_count = count
            best_affine = affine
    if best_affine is None or best_count < 3:
        return Alignment(None, best_count, n_matches, np.inf, False)

    _, residual = _count_inliers(best_affine, src_all, dst_all, cfg.align_ransac_px)
    inliers = residual < cfg.align_ransac_px
    affine = (
        _fit_similarity(src_all[inliers], dst_all[inliers])
        if inliers.sum() >= 3
        else best_affine
    )
    if affine is None:
        return Alignment(None, 0, n_matches, np.inf, False)

    _, residual = _count_inliers(affine, src_all, dst_all, cfg.align_ransac_px)
    inliers = residual < cfg.align_ransac_px
    n_inliers = int(inliers.sum())
    median_residual = float(np.median(residual[inliers])) if n_inliers else np.inf
    ok = (
        n_inliers >= cfg.align_min_inliers and median_residual <= cfg.align_max_residual
    )
    src_indices = _nearest_indices(src_all[inliers], src_points)
    dst_indices = _nearest_indices(dst_all[inliers], dst_points)
    unique = np.unique(np.column_stack([src_indices, dst_indices]), axis=0)
    return Alignment(
        affine,
        n_inliers,
        n_matches,
        median_residual,
        bool(ok),
        src_indices=unique[:, 0],
        dst_indices=unique[:, 1],
    )


def align_to_target(
    target_stars: Stars,
    donor_image: np.ndarray,
    cfg: Config,
    donor_mask: np.ndarray | None = None,
) -> Alignment:
    donor_stars = detect_stars(
        donor_image,
        cfg,
        max_stars=cfg.align_max_stars,
        exclude=None if donor_mask is None else np.asarray(donor_mask, dtype=bool),
    )
    target = target_stars.head(cfg.align_max_stars)
    if len(donor_stars) < 3 or len(target) < 3:
        return Alignment(None, 0, 0, np.inf, False)
    return estimate_similarity(donor_stars.xy, target.xy, cfg)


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
    """Warp a full-frame donor into one target-grid tile."""
    shifted = np.array(affine, dtype=np.float64, copy=True)
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    return warp_to_target(
        image,
        shifted,
        (height, width),
        nearest=nearest,
    )
