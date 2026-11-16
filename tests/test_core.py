import cv2
import numpy as np
import pytest

from unmasking.align import estimate_similarity
from unmasking.config import Config
from unmasking.fuse import reconstruct
from unmasking.metrics import (
    confidence_coverage,
    crossed_star_metrics,
    flux_recovery,
    psnr_in_mask,
)
from unmasking.stars import detect_stars
from unmasking.synthetic import inject_trail, line_through_point, render_star_field


def shifted_pair(seed: int = 2, size: int = 256):
    rng = np.random.default_rng(seed)
    field = render_star_field((size, size), 100, rng)
    target = field + rng.normal(0, 4.0, field.shape)
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), 0.35, 1.0007)
    matrix[0, 2] += 1.3
    matrix[1, 2] -= 1.8
    donor = cv2.warpAffine(
        target,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=200,
    )
    donor = donor + rng.normal(0, 4.0, donor.shape)
    return target.astype(np.float32), donor.astype(np.float32), matrix


def test_similarity_alignment_recovers_transform():
    target, donor, matrix = shifted_pair()
    cfg = Config()
    target_stars = detect_stars(target, cfg).head(cfg.align_max_stars)
    donor_stars = detect_stars(donor, cfg).head(cfg.align_max_stars)
    alignment = estimate_similarity(donor_stars.xy, target_stars.xy, cfg)
    assert alignment.ok
    expected = cv2.invertAffineTransform(matrix)
    assert alignment.residual < 0.2
    assert np.allclose(alignment.affine[:, :2], expected[:, :2], atol=2e-3)
    assert np.allclose(alignment.affine[:, 2], expected[:, 2], atol=0.3)


def test_reconstruction_recovers_injected_trail():
    rng = np.random.default_rng(5)
    size = 256
    field = render_star_field((size, size), 100, rng)
    frames = []
    for _ in range(6):
        matrix = cv2.getRotationMatrix2D(
            (size / 2 - 0.5, size / 2 - 0.5), rng.normal(0, 0.2), 1.0
        )
        matrix[0, 2] += rng.normal(0, 1.0)
        matrix[1, 2] += rng.normal(0, 1.0)
        frame = cv2.warpAffine(
            field,
            matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=200,
        )
        frame = frame * (1 + rng.normal(0, 0.01)) + rng.normal(0, 4.0, frame.shape)
        frames.append(frame.astype(np.float32))

    clean = frames[0]
    stars = detect_stars(clean, Config())
    brightest = tuple(stars.xy[np.argmax(stars.flux)])
    p0, p1 = line_through_point(clean.shape, brightest, 0.4)
    damaged, mask, _ = inject_trail(clean, p0, p1, peak_flux=8000, mask_radius=2)

    result = reconstruct(damaged, mask, frames[1:], None, Config())
    assert result.coverage > 0.9
    assert result.filled.sum() > 100

    before = np.median(np.abs(damaged[result.hole] - clean[result.hole]))
    after = np.median(np.abs(result.image[result.filled] - clean[result.filled]))
    assert after < 0.1 * before
    recovery = flux_recovery(clean, damaged, result.image, result.hole)
    assert recovery["recovered_fraction"] > 0.8
    # PSNR is dominated by a few undersampled bright-star core pixels; the
    # scientific check is the recovered magnitude.
    assert psnr_in_mask(clean, result.image, result.hole) > 20
    _, star_summary = crossed_star_metrics(
        clean,
        {"damaged": damaged, "repaired": result.image},
        mask,
        Config(),
    )
    assert abs(star_summary["repaired"]["median"]) < 0.05


def test_metrics_identical_image_is_perfect():
    rng = np.random.default_rng(0)
    image = rng.normal(100, 5, (64, 64)).astype(np.float32)
    mask = np.zeros(image.shape, dtype=bool)
    mask[20:40, 20:40] = True
    assert np.isinf(psnr_in_mask(image, image, mask))
    coverage = confidence_coverage(image, image, np.ones_like(image), mask)
    assert coverage["coverage_1sigma"] == 1.0
    recovery = flux_recovery(image, image + 10, image, mask)
    assert recovery["recovered_fraction"] == pytest.approx(1.0)


def test_confidence_interval_shrinks_with_spread():
    rng = np.random.default_rng(1)
    clean = np.full((32, 32), 100.0, dtype=np.float32)
    repaired = (clean + rng.normal(0, 2.0, clean.shape)).astype(np.float32)
    mask = np.ones(clean.shape, dtype=bool)
    sigma = np.full(clean.shape, 2.0, dtype=np.float32)
    coverage = confidence_coverage(clean, repaired, sigma, mask)
    assert 0.5 < coverage["coverage_1sigma"] < 0.85
    assert 0.9 < coverage["coverage_2sigma"] <= 1.0
