"""Synthetic trails and a small offline sequence for tests and demos."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .fits_io import write_fits, write_mask


def line_through_point(
    shape: tuple[int, int], point: tuple[float, float], angle: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Intersect a full line through ``point`` with the image rectangle."""
    height, width = shape
    origin = np.array(point, dtype=float)
    direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
    ts = []
    for value, delta, low, high, other_axis in (
        (origin[0], direction[0], 0.0, width - 1.0, 1),
        (origin[1], direction[1], 0.0, height - 1.0, 0),
    ):
        if abs(delta) < 1e-9:
            continue
        for bound in (low, high):
            t = (bound - value) / delta
            other = origin + t * direction
            if (
                -1.0
                <= other[other_axis]
                <= (height - 1.0 if other_axis == 1 else width - 1.0) + 1.0
            ):
                ts.append(t)
    if len(ts) < 2:
        return (0.0, float(point[1])), (float(width - 1), float(point[1]))
    t0, t1 = min(ts), max(ts)
    p0 = origin + t0 * direction
    p1 = origin + t1 * direction
    return (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))


def inject_trail(
    image: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    peak_flux: float,
    psf_sigma: float = 1.1,
    mask_radius: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add a Gaussian-profile straight trail. Returns damaged, mask, trail-only."""
    line = np.zeros(image.shape, dtype=np.float32)
    cv2.line(
        line,
        (round(p0[0]), round(p0[1])),
        (round(p1[0]), round(p1[1])),
        1.0,
        thickness=1,
        lineType=cv2.LINE_8,
    )
    trail = cv2.GaussianBlur(line, (0, 0), psf_sigma)
    peak = float(trail.max())
    if peak > 0:
        trail *= peak_flux / peak
    mask = np.zeros(image.shape, dtype=np.uint8)
    cv2.line(
        mask,
        (round(p0[0]), round(p0[1])),
        (round(p1[0]), round(p1[1])),
        1,
        thickness=max(1, round(2 * mask_radius + 1)),
        lineType=cv2.LINE_8,
    )
    return (
        (image + trail).astype(np.float32),
        mask.astype(bool),
        trail.astype(np.float32),
    )


def render_star_field(
    shape: tuple[int, int],
    n_stars: int,
    rng: np.random.Generator,
    sky: float = 200.0,
    psf_sigma: float = 1.2,
    margin: int = 20,
) -> np.ndarray:
    height, width = shape
    image = np.full(shape, sky, dtype=np.float32)
    xs = rng.uniform(margin, width - margin, n_stars)
    ys = rng.uniform(margin, height - margin, n_stars)
    # A steep power law: many faint stars, a few bright ones.
    fluxes = 10.0 ** rng.uniform(2.0, 5.0, n_stars)
    radius = int(np.ceil(4 * psf_sigma))
    for x, y, flux in zip(xs, ys, fluxes):
        x0, x1 = max(0, int(x) - radius), min(width, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(height, int(y) + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        spot = (
            flux
            / (2 * np.pi * psf_sigma**2)
            * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * psf_sigma**2))
        )
        image[y0:y1, x0:x1] += spot.astype(np.float32)
    return image


def make_demo_sequence(
    out_dir: str,
    n_frames: int = 24,
    size: int = 512,
    seed: int = 7,
    n_stars: int = 220,
) -> dict:
    """Write a clean, slightly drifting sequence of FITS frames.

    Each frame has its own sub-pixel shift/rotation, transparency, and noise.  The
    frames are clean; ``evaluate_synthetic.py`` injects trails with known truth.
    """
    rng = np.random.default_rng(seed)
    frames_dir = os.path.join(out_dir, "frames")
    masks_dir = os.path.join(out_dir, "masks")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    field = render_star_field((size, size), n_stars, rng)
    manifest = {"seed": seed, "size": size, "n_frames": n_frames, "frames": []}

    for i in range(n_frames):
        angle = rng.normal(0.0, 0.25)  # degrees
        scale = 1.0 + rng.normal(0.0, 0.0008)
        dx, dy = rng.normal(0.0, 1.5, 2)
        center = (size / 2 - 0.5, size / 2 - 0.5)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        matrix[0, 2] += dx
        matrix[1, 2] += dy
        shifted = cv2.warpAffine(
            field,
            matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=200.0,
        )
        transparency = 1.0 + rng.normal(0.0, 0.02)
        noisy = shifted * transparency + rng.normal(0.0, 5.0, shifted.shape)
        path = os.path.join(frames_dir, f"frame_{i:04d}.fits")
        write_fits(path, noisy.astype(np.float32))
        write_mask(
            os.path.join(masks_dir, f"frame_{i:04d}.fits"),
            np.zeros((size, size), dtype=bool),
        )
        manifest["frames"].append(
            {
                "path": path,
                "mask": os.path.join(masks_dir, f"frame_{i:04d}.fits"),
                "angle_deg": float(angle),
                "scale": float(scale),
                "dx": float(dx),
                "dy": float(dy),
                "transparency": float(transparency),
            }
        )

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest
