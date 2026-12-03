from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    star_smooth_sigma: float = 1.2
    star_threshold_sigma: float = 6.0
    star_max: int = 400
    star_edge_margin: int = 16
    saturation: float = 60000.0

    align_max_stars: int = 60
    align_desc_tol: float = 0.001
    align_ransac_px: float = 2.0
    align_min_inliers: int = 10
    align_max_residual: float = 0.2

    mask_min_pixels_fraction: float = 0.001
    mask_min_length_fraction: float = 0.1
    mask_max_gap: int = 12
    mask_min_coverage: float = 0.95
    mask_min_band_fraction: float = 0.90
    target_dilate: int = 2
    donor_dilate: int = 2

    aperture_radius: float = 5.0
    annulus_inner: float = 8.0
    annulus_outer: float = 12.0
    min_scale_stars: int = 8
    max_scale_scatter: float = 0.03
    min_star_snr: float = 10.0

    min_donors: int = 3
    clip_sigma: float = 3.0
    max_donors: int = 0
    tile_rows: int = 64
    systematic_frac: float = 0.08

    def with_updates(self, **kwargs) -> "Config":
        return replace(self, **kwargs)
