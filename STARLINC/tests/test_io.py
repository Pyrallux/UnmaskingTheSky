from pathlib import Path

import cv2
import numpy as np

from starlinc.io import list_frames, read_grayscale


def test_frames_are_naturally_sorted(tmp_path: Path) -> None:
    for name in ("frame_10.png", "frame_2.png", "frame_1.png"):
        cv2.imwrite(str(tmp_path / name), np.zeros((8, 8), dtype=np.uint8))
    assert [path.name for path in list_frames(tmp_path)] == [
        "frame_1.png",
        "frame_2.png",
        "frame_10.png",
    ]


def test_uint16_image_is_normalized(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), np.array([[0, 65535]], dtype=np.uint16))
    image = read_grayscale(path)
    np.testing.assert_allclose(image, [[0.0, 1.0]])

