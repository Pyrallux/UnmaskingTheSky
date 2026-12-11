import cv2
import numpy as np
import pytest

import unmasking.masks as masks_module
from tests.helpers import inject_test_trail, render_star_field
from unmasking.align import Alignment, estimate_similarity
from unmasking.config import Config
from unmasking.fuse import reconstruct
from unmasking.masks import (
    _coverage_and_gap,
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
from unmasking.pipeline import missing_mask_stems, select_donor_indices
from unmasking.plots import (
    _crop_reference,
    _donor_crop_side,
    _donor_mean_canvas,
    _fusion_canvas,
    _project_corners,
    _rgba_layer,
    save_comparison,
    save_feature_panel,
    save_fusion_panel,
    save_match_panel,
)
from unmasking.stars import Stars, detect_stars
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


def test_coverage_and_gap_reports_missing_span():
    mask = np.zeros((128, 128), dtype=bool)
    mask[64, 10:50] = True
    mask[64, 90:120] = True
    coverage, max_gap = _coverage_and_gap(
        mask,
        1.0,
        0.0,
        0.0,
        64.0,
        10.0,
        120.0,
    )
    assert coverage < 1.0
    assert max_gap > 30.0


def test_trail_mask_validation_rejects_gap(monkeypatch):
    metrics = masks_module._LineMetrics(500, 1, 100.0, 1.0, 20.0, 1.0)
    monkeypatch.setattr(
        masks_module,
        "_line_metrics",
        lambda mask: metrics,
    )
    check = check_trail_mask(
        np.ones((64, 64), dtype=bool),
        Config().with_updates(mask_min_coverage=0.0),
    )
    assert not check.ok
    assert "gap too large" in check.reason


def test_mask_choice_reports_clean_and_failed():
    image = np.full((64, 64), 200.0, dtype=np.float32)
    empty = np.zeros(image.shape, dtype=bool)
    for allow_hough in (False, True):
        clean = choose_trail_mask(
            empty,
            image,
            Config(),
            allow_hough=allow_hough,
        )
        assert clean.source == "clean"
        assert not clean.mask.any()

    rng = np.random.default_rng(2)
    scattered = np.zeros(image.shape, dtype=bool)
    for _ in range(20):
        row, col = rng.integers(10, 52, 2)
        scattered[row : row + 3, col : col + 3] = True
    failed = choose_trail_mask(
        scattered,
        image,
        Config(),
        allow_hough=False,
    )
    assert failed.source == "failed"
    assert np.array_equal(failed.mask, scattered)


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


def test_intensity_stats_msd_is_positive_when_reconstruction_is_darker():
    reference = np.arange(400, dtype=np.float32).reshape(20, 20)
    reconstructed = reference - 2.0
    mask = np.ones(reference.shape, dtype=bool)
    stats = intensity_stats(reference, reference, reconstructed, mask)
    assert stats["difference_mean"] == pytest.approx(2.0)


def test_missing_mask_stems_ignores_extra_masks(tmp_path):
    frames_dir = tmp_path / "frames"
    masks_dir = tmp_path / "masks"
    frames_dir.mkdir()
    masks_dir.mkdir()
    for stem in ("a", "b"):
        (frames_dir / f"{stem}.fits").touch()
    (masks_dir / "a.fits").touch()
    assert missing_mask_stems(str(frames_dir), str(masks_dir)) == {"b"}
    (masks_dir / "b.fits").touch()
    assert not missing_mask_stems(str(frames_dir), str(masks_dir))
    (masks_dir / "stale.fits").touch()
    assert not missing_mask_stems(str(frames_dir), str(masks_dir))


def test_select_donor_indices_excludes_target_and_prefers_neighbours():
    indices = select_donor_indices(50, 100, 5, excluded={49})
    assert len(indices) == 5
    assert 50 not in indices
    assert 49 not in indices
    assert max(abs(index - 50) for index in indices) <= 5


def test_starlinc_default_injection_keeps_trail_on_zero_image():
    pytest.importorskip("starlinc")
    image = np.zeros((64, 64), dtype=np.float32)
    damaged, mask, metadata = inject_trail(
        image,
        np.random.default_rng(3),
    )
    assert mask.any()
    assert damaged.max() > 0
    assert metadata["length_px"] > 0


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


def test_feature_and_match_panels_write_pngs(tmp_path):
    rng = np.random.default_rng(4)
    image = render_star_field((64, 64), 20, rng, sky=100.0)
    stars = Stars(
        np.array([10.0, 20.0]),
        np.array([12.0, 22.0]),
        np.array([100.0, 100.0]),
        np.array([1000.0, 1000.0]),
    )
    feature_path = tmp_path / "features.png"
    match_path = tmp_path / "matches.png"
    save_feature_panel(
        image,
        image,
        stars,
        stars,
        str(feature_path),
    )
    alignment = Alignment(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        2,
        0.1,
        True,
        source_indices=np.array([0]),
        destination_indices=np.array([0]),
    )
    save_match_panel(
        image,
        image,
        stars,
        stars,
        alignment,
        str(match_path),
    )
    assert feature_path.stat().st_size > 0
    assert match_path.stat().st_size > 0


def test_comparison_panels_write_pngs(tmp_path):
    original = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(
        32,
        32,
    )
    reconstructed = original.copy()
    mask = np.zeros(original.shape, dtype=bool)
    mask[8:16, 8:16] = True
    synthetic_path = tmp_path / "synthetic.png"
    real_path = tmp_path / "real.png"
    save_comparison(
        original,
        reconstructed,
        str(synthetic_path),
        starlinc_mask=mask,
        hole=mask,
        synthetic=True,
    )
    save_comparison(
        original,
        reconstructed,
        str(real_path),
        starlinc_mask=mask,
        synthetic=False,
    )
    assert synthetic_path.stat().st_size > 0
    assert real_path.stat().st_size > 0


def test_fusion_panel_projects_corners_and_writes_png(tmp_path):
    affine = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0]])
    matrix = np.vstack([affine, [0.0, 0.0, 1.0]])
    projected = _project_corners((10, 20), matrix)
    assert np.allclose(
        projected,
        [[3.0, -2.0], [23.0, -2.0], [23.0, 8.0], [3.0, 8.0]],
    )
    reference = np.arange(400, dtype=np.float32).reshape(20, 20)
    valid = np.ones(reference.shape, dtype=bool)
    valid[:3] = False
    path = tmp_path / "fusion.png"
    save_fusion_panel(
        reference,
        [(reference * 0.8, affine, valid)],
        str(path),
    )
    assert path.stat().st_size > 0


def test_donor_crop_side_limits_overlap():
    reference_fraction = 0.62
    overlap = 0.33
    for size in (13, 20, 64, 594, 890):
        reference_size = max(round(size * reference_fraction), 1)
        left = (size - reference_size) // 2
        crop = _donor_crop_side(size, reference_fraction, overlap)
        assert ((crop - left) / reference_size) ** 2 <= overlap + 1e-12
    size = 594
    reference_size = max(round(size * reference_fraction), 1)
    left = (size - reference_size) // 2
    crop = _donor_crop_side(size, reference_fraction, overlap)
    ratio = ((crop - left) / reference_size) ** 2
    assert ratio == pytest.approx(overlap, abs=0.005)


def test_donor_mean_canvas_averages_valid_layers():
    size = 16
    pattern = np.tile(np.linspace(0.0, 1.0, size), (size, 1))
    first = pattern.astype(np.float32)
    second = (pattern * 3.0 + 5.0).astype(np.float32)
    valid = np.ones((size, size), dtype=bool)
    mean = _donor_mean_canvas(
        [
            (first, valid, np.eye(3)),
            (second, valid, np.eye(3)),
        ],
        np.eye(3),
        size,
        size,
    )
    expected = _rgba_layer(first, valid)[..., :3]
    assert np.allclose(mean, expected, atol=1e-5)


def test_reference_crop_is_centered_and_sized():
    reference = np.zeros((100, 200), dtype=np.float32)
    cropped, matrix = _crop_reference(reference, 0.5)
    assert cropped.shape == (50, 100)
    assert matrix[0, 2] == 50
    assert matrix[1, 2] == 25


def test_fusion_canvas_blends_donors_at_half_alpha():
    rng = np.random.default_rng(12)
    size = 64
    margin = 16
    height = width = size + 2 * margin
    gradient = np.linspace(1000.0, 50000.0, width)[None, :] * np.ones(
        (height, 1)
    )
    base = gradient + render_star_field(
        (height, width),
        40,
        rng,
        sky=0.0,
    )
    reference = base[margin : margin + size, margin : margin + size]
    dx, dy = 12, 8
    donor = base[
        margin + dy : margin + dy + size,
        margin + dx : margin + dx + size,
    ]
    shift = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    fusion = _fusion_canvas(
        reference.astype(np.float32),
        [
            (
                donor.astype(np.float32),
                shift,
                np.ones(donor.shape, dtype=bool),
            )
        ],
    )
    canvas = fusion.canvas
    translation = fusion.translation
    width = fusion.width
    height = fusion.height
    layers = fusion.layers
    assert width > size
    reference_alpha = fusion.warped_reference[..., 3] > 0.5
    donor_alpha = np.zeros(canvas.shape[:2], dtype=np.float32)
    for _, valid, matrix in layers:
        donor_alpha = np.maximum(
            donor_alpha,
            cv2.warpPerspective(
                valid.astype(np.float32),
                translation @ matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
            ),
        )
    donor_region = donor_alpha > 0.5
    reference_only = reference_alpha & ~donor_region
    donor_only = donor_region & ~reference_alpha
    assert np.allclose(canvas[reference_only], 0.0, atol=1e-6)
    donor_peak = float(canvas[..., :3][donor_only].max())
    assert 0.2 < donor_peak <= 0.55
    donor_layer = _rgba_layer(
        donor.astype(np.float32),
        np.ones(donor.shape, dtype=bool),
    )
    warped_donor = cv2.warpPerspective(
        donor_layer,
        translation @ layers[0][2],
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    assert np.allclose(
        canvas[donor_region],
        warped_donor[..., :3][donor_region] * 0.5,
        atol=1e-5,
    )
    assert np.allclose(
        fusion.warped_reference[..., 3][reference_alpha],
        1.0,
    )
