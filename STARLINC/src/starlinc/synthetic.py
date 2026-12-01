"""Synthetic satellite-trail generation with a Gaussian PSF and detector noise."""

from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def _seed_for(path: Path, base_seed: int) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{path.name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32)


def sample_segment(
    height: int, width: int, rng: np.random.Generator
) -> tuple[tuple[int, int], tuple[int, int], float, float]:
    """Sample an in-frame segment with a minimum length of 10% of image size."""
    minimum = min(height, width) / 10.0
    for _ in range(20):
        angle = float(rng.uniform(0.0, 360.0))
        length = float(np.clip(rng.normal(min(height, width) / 2, min(height, width) / 4),
                               minimum, min(height, width) * 0.8))
        x1, y1 = float(rng.uniform(0, width)), float(rng.uniform(0, height))
        radians = np.radians(angle)
        x2 = float(np.clip(x1 + length * np.cos(radians), 0, width - 1))
        y2 = float(np.clip(y1 + length * np.sin(radians), 0, height - 1))
        start = (round(np.clip(x1, 0, width - 1)), round(np.clip(y1, 0, height - 1)))
        end = (round(x2), round(y2))
        actual = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        if actual >= minimum:
            return start, end, angle, actual
    start = (width // 4, height // 2)
    end = (3 * width // 4, height // 2)
    return start, end, 0.0, float(end[0] - start[0])


def render_psf_trail(
    shape: tuple[int, int],
    start: tuple[int, int],
    end: tuple[int, int],
    peak: float,
    sigma: float,
    rng: np.random.Generator,
    gain: float = 1.0,
    read_noise: float = 1.0,
) -> np.ndarray:
    """Render a finite Gaussian line-spread function with shot/read noise."""
    height, width = shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    x1, y1 = map(float, start)
    x2, y2 = map(float, end)
    dx, dy = x2 - x1, y2 - y1
    denominator = max(dx * dx + dy * dy, 1e-6)
    position = np.clip(((xx - x1) * dx + (yy - y1) * dy) / denominator, 0.0, 1.0)
    distance_squared = (xx - (x1 + position * dx)) ** 2 + (yy - (y1 + position * dy)) ** 2
    expected = peak * np.exp(-0.5 * distance_squared / max(sigma * sigma, 0.0025))
    if gain > 0:
        signal = rng.poisson(np.clip(expected * gain, 0, None)).astype(np.float32) / gain
    else:
        signal = expected.astype(np.float32)
    if read_noise > 0:
        support = expected > max(peak, 1.0) * 1e-3
        signal += rng.normal(0, read_noise, shape).astype(np.float32) * support
    return np.clip(signal, 0, None)


def inject_trail(
    image: np.ndarray,
    rng: np.random.Generator,
    min_width: float = 0.2,
    max_width: float = 1.5,
    psf_sigma: float = 1.15,
    psf_jitter: float = 0.25,
    gain: float = 1.0,
    read_noise: float = 1.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Inject one trail while preserving the input dtype and channel count."""
    height, width = image.shape[:2]
    maximum = float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0
    start, end, angle, length = sample_segment(height, width, rng)
    nominal_width = min_width + (max_width - min_width) * float(rng.beta(2.0, 6.0))
    sigma = max(0.05, float(rng.normal(psf_sigma, psf_jitter)))
    low, high = (0.25, 0.55) if nominal_width < 1 else (0.45, 0.80)
    peak = float(rng.uniform(maximum * low, maximum * high))
    trail = render_psf_trail(
        (height, width), start, end, peak, sigma, rng, gain=gain, read_noise=read_noise
    )
    result = image.astype(np.float32) + (trail if image.ndim == 2 else trail[..., None])
    result = np.clip(result, 0, maximum)
    if np.issubdtype(image.dtype, np.integer):
        result = np.rint(result).astype(image.dtype)
    else:
        result = result.astype(image.dtype)
    return result, {
        "x1": start[0], "y1": start[1], "x2": end[0], "y2": end[1],
        "center_x": (start[0] + end[0]) / (2 * width),
        "center_y": (start[1] + end[1]) / (2 * height),
        "angle_deg": angle, "length_px": length,
        "thickness_px": 2.354820045 * sigma, "brightness": peak,
    }


def generate_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    line_ratio: float = 0.5,
    seed: int = 42,
    min_width: float = 0.2,
    max_width: float = 1.5,
    psf_sigma: float = 1.15,
    psf_jitter: float = 0.25,
    gain: float = 1.0,
    read_noise: float = 1.0,
) -> Path:
    """Create a deterministic synthetic dataset and its ``line_info.csv``."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not 0 <= line_ratio <= 1:
        raise ValueError("line_ratio must be between 0 and 1")
    paths = sorted(
        path for path in input_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    if not paths:
        raise ValueError(f"No supported images found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    selector = np.random.default_rng(seed)
    selected = set(selector.choice(len(paths), size=round(len(paths) * line_ratio), replace=False))
    rows = []
    for index, path in enumerate(tqdm(paths, desc="Synthetic trails")):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        if index in selected:
            result, info = inject_trail(
                image, np.random.default_rng(_seed_for(path, seed)), min_width, max_width,
                psf_sigma, psf_jitter, gain, read_noise,
            )
            row = {"filename": path.name, "label_name": "synthetic", "line_probability": 1, **info}
            if not cv2.imwrite(str(output_dir / path.name), result):
                raise OSError(f"Could not write {output_dir / path.name}")
        else:
            shutil.copy2(path, output_dir / path.name)
            row = {
                "filename": path.name, "label_name": "unlined", "line_probability": 0,
                "x1": 0, "y1": 0, "x2": 0, "y2": 0, "center_x": 0, "center_y": 0,
                "angle_deg": 0, "length_px": 0, "thickness_px": 0, "brightness": 0,
            }
        rows.append(row)
    csv_path = output_dir / "line_info.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path
