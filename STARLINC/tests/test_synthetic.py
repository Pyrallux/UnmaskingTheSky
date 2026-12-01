from pathlib import Path

import cv2
import numpy as np

from starlinc.synthetic import generate_dataset, inject_trail


def test_injection_is_deterministic_and_preserves_dtype() -> None:
    image = np.zeros((32, 32), dtype=np.uint16)
    first, first_info = inject_trail(image, np.random.default_rng(7))
    second, second_info = inject_trail(image, np.random.default_rng(7))
    np.testing.assert_array_equal(first, second)
    assert first_info == second_info
    assert first.dtype == image.dtype
    assert np.count_nonzero(first) > 0


def test_generate_dataset_writes_images_and_labels(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    for index in range(4):
        cv2.imwrite(str(source / f"frame_{index:03d}.png"), np.zeros((16, 16), dtype=np.uint8))
    labels = generate_dataset(source, output, line_ratio=0.5, seed=3)
    rows = labels.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 5
    assert sum(",synthetic,1," in row for row in rows) == 2
