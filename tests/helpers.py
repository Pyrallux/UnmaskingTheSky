import numpy as np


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
    x_positions = rng.uniform(margin, width - margin, n_stars)
    y_positions = rng.uniform(margin, height - margin, n_stars)
    fluxes = 10.0 ** rng.uniform(2.0, 5.0, n_stars)
    radius = int(np.ceil(4 * psf_sigma))
    for x, y, flux in zip(x_positions, y_positions, fluxes, strict=True):
        x_start = max(0, int(x) - radius)
        x_end = min(width, int(x) + radius + 1)
        y_start = max(0, int(y) - radius)
        y_end = min(height, int(y) + radius + 1)
        grid_y, grid_x = np.mgrid[y_start:y_end, x_start:x_end]
        spot = (
            flux
            / (2 * np.pi * psf_sigma**2)
            * np.exp(
                -((grid_x - x) ** 2 + (grid_y - y) ** 2) / (2 * psf_sigma**2)
            )
        )
        image[y_start:y_end, x_start:x_end] += spot.astype(np.float32)
    return image


def inject_test_trail(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    peak: float = 8000.0,
    sigma: float = 1.1,
    thickness: int = 3,
):
    import cv2

    height, width = image.shape
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    x1, y1 = map(float, start)
    x2, y2 = map(float, end)
    dx, dy = x2 - x1, y2 - y1
    denominator = max(dx * dx + dy * dy, 1e-6)
    position = np.clip(
        ((grid_x - x1) * dx + (grid_y - y1) * dy) / denominator,
        0.0,
        1.0,
    )
    distance = (grid_x - (x1 + position * dx)) ** 2
    distance += (grid_y - (y1 + position * dy)) ** 2
    trail = peak * np.exp(-0.5 * distance / max(sigma**2, 0.0025))
    damaged = (image.astype(np.float32) + trail).astype(np.float32)
    mask = np.zeros(image.shape, dtype=np.uint8)
    cv2.line(
        mask,
        (int(round(x1)), int(round(y1))),
        (int(round(x2)), int(round(y2))),
        1,
        thickness=thickness,
        lineType=cv2.LINE_8,
    )
    return damaged, mask.astype(bool)
