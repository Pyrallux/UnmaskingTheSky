import cv2
import numpy as np
import pytest

from tests.helpers import inject_test_trail, render_star_field
from unmasking.align import estimate_similarity
from unmasking.config import Config
from unmasking.fuse import reconstruct
from unmasking.masks import (
    check_trail_mask,
    choose_trail_mask,
    hough_trail_mask,
    truth_overlap,
)
from unmasking.metrics import (
    confidence_coverage,
    intensity_stats,
    psnr_in_mask,
    star_delta_magnitudes,
)
from unmasking.pipeline import select_donor_indices
from unmasking.stars import detect_stars
from unmasking.synthetic import inject_trail


def shifted_pair(seed: int = 2, size: int = 256):
    rng = np.random.default_rng(seed)
    field = render_star_field((size, size), 100, rng)
    target = field + rng.normal(0, 4.0, field.shape)
    matrix = cv2.getRotationMatrix2D(
        (size / 2 - 0.5, size / 2 - 0.5),
        0.35,
        1.0007,
    )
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


def star_frames(seed: int = 5, size: int = 256, count: int = 6):
    rng = np.random.default_rng(seed)
    field = render_star_field((size, size), 100, rng)
    frames = []
    for _ in range(count):
        matrix = cv2.getRotationMatrix2D(
            (size / 2 - 0.5, size / 2 - 0.5),
            rng.normal(0, 0.2),
            1.0,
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
        frame = frame * (1 + rng.normal(0, 0.01))
        frame = frame + rng.normal(0, 4.0, frame.shape)
        frames.append(frame.astype(np.float32))
    return frames


def horizontal_trail(image: np.ndarray, peak: float = 8000.0):
    stars = detect_stars(image, Config())
    row = int(round(stars.xy[np.argmax(stars.flux)][1]))
    damaged, mask = inject_test_trail(
        image,
        (10.0, float(row)),
        (image.shape[1] - 11.0, float(row)),
        peak=peak,
    )
    return damaged, mask, {"row": row}


def test_similarity_alignment_recovers_transform():
    target, donor, matrix = shifted_pair()
    config = Config()
    target_stars = detect_stars(target, config).head(config.align_max_stars)
    donor_stars = detect_stars(donor, config).head(config.align_max_stars)
    alignment = estimate_similarity(donor_stars.xy, target_stars.xy, config)
    assert alignment.ok
    expected = cv2.invertAffineTransform(matrix)
    assert alignment.residual < 0.2
    assert np.allclose(alignment.affine[:, :2], expected[:, :2], atol=2e-3)
    assert np.allclose(alignment.affine[:, 2], expected[:, 2], atol=0.3)


def test_reconstruction_recovers_injected_trail():
    frames = star_frames()
    clean = frames[0]
    damaged, mask, _ = horizontal_trail(clean)
    result = reconstruct(damaged, mask, frames[1:], None, Config())
    assert result.coverage > 0.9
    assert result.filled.sum() > 100
    before = np.median(np.abs(damaged[result.hole] - clean[result.hole]))
    after = np.median(
        np.abs(result.image[result.filled] - clean[result.filled])
    )
    assert after < 0.1 * before
    stats = intensity_stats(clean, damaged, result.image, result.hole)
    assert stats["recovered_fraction"] > 0.8
    assert psnr_in_mask(clean, result.image, result.hole) > 20
    _, summary = star_delta_magnitudes(
        clean,
        {"damaged": damaged, "repaired": result.image},
        result.hole,
        Config(),
    )
    assert summary["n_stars"] >= 1
    assert abs(summary["repaired"]["median"]) < 0.05


def test_metrics_identical_image_is_perfect():
    rng = np.random.default_rng(0)
    image = rng.normal(100, 5, (64, 64)).astype(np.float32)
    mask = np.zeros(image.shape, dtype=bool)
    mask[20:40, 20:40] = True
    assert np.isinf(psnr_in_mask(image, image, mask))
    coverage = confidence_coverage(image, image, np.ones_like(image), mask)
    assert coverage["coverage_1sigma"] == 1.0
    stats = intensity_stats(image, image + 10, image, mask)
    assert stats["mae"] == 0.0
    assert stats["recovered_fraction"] == pytest.approx(1.0)
    assert stats["psnr"] == float("inf")


def test_starlinc_trail_mask_is_thin():
    pytest.importorskip("starlinc")
    rng = np.random.default_rng(3)
    image = render_star_field((256, 256), 40, rng)
    damaged, mask, info = inject_trail(
        image,
        rng,
        start=(20.0, 128.0),
        end=(235.0, 128.0),
        peak=5000.0,
        sigma=1.15,
    )
    assert mask.any()
    assert damaged.max() >= image.max()
    assert info["length_px"] > 0
    length = np.hypot(
        info["x2"] - info["x1"],
        info["y2"] - info["y1"],
    )
    assert 2.0 <= mask.sum() / length <= 6.0


def test_contaminated_donor_is_rejected():
    rng = np.random.default_rng(9)
    clean = render_star_field((256, 256), 120, rng, sky=200.0)
    target, target_mask, _ = horizontal_trail(clean)
    contaminated, donor_mask, _ = horizontal_trail(clean)
    empty = np.zeros(clean.shape, dtype=bool)
    config = Config().with_updates(min_donors=2)
    result = reconstruct(
        target,
        target_mask,
        [clean, clean, contaminated],
        [empty, empty, donor_mask],
        config,
    )
    assert result.coverage > 0.9
    residual = np.abs(result.image[result.hole] - clean[result.hole])
    assert np.median(residual) < 100.0
    assert result.n_donors[target_mask].max() <= 2


def test_confidence_interval_shrinks_with_spread():
    rng = np.random.default_rng(1)
    clean = np.full((32, 32), 100.0, dtype=np.float32)
    repaired = (clean + rng.normal(0, 2.0, clean.shape)).astype(np.float32)
    mask = np.ones(clean.shape, dtype=bool)
    sigma = np.full(clean.shape, 2.0, dtype=np.float32)
    coverage = confidence_coverage(clean, repaired, sigma, mask)
    assert 0.5 < coverage["coverage_1sigma"] < 0.85
    assert 0.9 < coverage["coverage_2sigma"] <= 1.0


def test_hough_mask_bridges_star_gap():
    rng = np.random.default_rng(0)
    image = np.full((256, 256), 200.0, dtype=np.float32)
    image += rng.normal(0.0, 2.0, image.shape)
    cv2.line(image, (20, 128), (100, 128), 2000.0, 1)
    cv2.line(image, (120, 128), (220, 128), 2000.0, 1)
    bridged = hough_trail_mask(image, 6.0, max_line_gap=20)
    broken = hough_trail_mask(image, 6.0, max_line_gap=4)
    assert bridged[128, 105:121].all()
    assert not broken[128, 105:121].any()


def test_trail_mask_validation_accepts_continuous_line():
    mask = np.zeros((128, 128), dtype=bool)
    cv2.line(mask, (10, 64), (118, 64), 1, 3)
    check = check_trail_mask(mask, Config())
    assert check.ok
    assert check.coverage > 0.95


def test_trail_mask_validation_rejects_scattered_blobs():
    rng = np.random.default_rng(2)
    mask = np.zeros((128, 128), dtype=bool)
    for _ in range(20):
        row, col = rng.integers(10, 116, 2)
        mask[row : row + 3, col : col + 3] = True
    check = check_trail_mask(mask, Config())
    assert not check.ok
    assert check.reason


def test_mask_choice_falls_back_to_hough():
    rng = np.random.default_rng(0)
    image = np.full((256, 256), 200.0, dtype=np.float32)
    image += rng.normal(0.0, 2.0, image.shape)
    cv2.line(image, (20, 128), (220, 128), 2000.0, 1)
    empty = np.zeros(image.shape, dtype=bool)
    choice = choose_trail_mask(
        empty,
        image,
        Config(),
        allow_hough=True,
        hough_threshold=4.0,
    )
    assert choice.source == "hough_fallback"
    assert choice.check.ok


def test_intensity_stats_reports_mean_std_and_score():
    reference = np.full((20, 20), 10.0, dtype=np.float32)
    damaged = reference + 5.0
    reconstructed = reference.copy()
    mask = np.ones(reference.shape, dtype=bool)
    stats = intensity_stats(reference, damaged, reconstructed, mask)
    assert stats["n_pixels"] == 400
    assert stats["reference_mean"] == pytest.approx(10.0)
    assert stats["damaged_mean"] == pytest.approx(15.0)
    assert stats["reconstructed_mean"] == pytest.approx(10.0)
    assert stats["difference_mean"] == pytest.approx(0.0)
    assert stats["mae"] == pytest.approx(0.0)
    assert stats["ssim"] == pytest.approx(1.0)


def test_select_donor_indices_excludes_target_and_prefers_neighbours():
    indices = select_donor_indices(50, 100, 5, excluded={49})
    assert len(indices) == 5
    assert 50 not in indices
    assert 49 not in indices
    assert max(abs(index - 50) for index in indices) <= 5


def test_synthetic_injection_returns_clean_damaged_mask_and_metadata():
    pytest.importorskip("starlinc")
    rng = np.random.default_rng(8)
    image = np.zeros((64, 64), dtype=np.float32)
    damaged, mask, metadata = inject_trail(
        image,
        rng,
        start=(5.0, 32.0),
        end=(58.0, 32.0),
        peak=100.0,
        sigma=1.0,
    )
    assert damaged.shape == image.shape
    assert mask.any()
    assert damaged.max() > 0
    assert metadata["length_px"] > 0


def test_truth_overlap_reports_recall_and_precision():
    predicted = np.zeros((10, 10), dtype=bool)
    truth = np.zeros((10, 10), dtype=bool)
    predicted[2:5, 2:5] = True
    truth[3:6, 2:5] = True
    overlap = truth_overlap(predicted, truth)
    assert overlap["pixels"] == 9
    assert overlap["recall"] == pytest.approx(6 / 9)
    assert overlap["precision"] == pytest.approx(6 / 9)
