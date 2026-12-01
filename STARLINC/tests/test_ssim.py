import numpy as np

from starlinc.ssim import build_difference_stack, difference_map


def test_identical_frames_have_zero_difference() -> None:
    frame = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    difference = difference_map(frame, frame, align=False)
    assert float(difference.max()) < 1e-5


def test_short_sequence_is_zero_padded() -> None:
    reference = np.zeros((16, 16), dtype=np.float32)
    comparison = np.ones((16, 16), dtype=np.float32)
    stack, average, actual = build_difference_stack(reference, [comparison], count=29, align=False)
    assert stack.shape == (29, 3, 16, 16)
    assert average.shape == reference.shape
    assert actual == 1
    assert np.count_nonzero(stack[1:]) == 0

