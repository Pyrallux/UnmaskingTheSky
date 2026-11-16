"""Pipeline defaults.

The numbers are the proposal's acceptance thresholds where one exists; the rest are
ZTF-sized defaults that can be overridden from the command line.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # Star detection (ZTF: 1.01 arcsec/px, seeing ~2 arcsec).
    star_smooth_sigma: float = 1.2
    star_threshold_sigma: float = 6.0
    star_max: int = 400
    star_edge_margin: int = 16
    saturation: float = 60000.0

    # Alignment: triangle invariants + RANSAC similarity.
    align_max_stars: int = 60
    align_desc_tol: float = 0.001
    align_ransac_px: float = 2.0
    align_min_inliers: int = 20
    align_max_residual: float = 0.2

    # Trail masks.
    mask_threshold: float = 0.5
    target_dilate: int = 2
    donor_dilate: int = 2

    # Aperture photometry and the per-donor brightness scale.
    aperture_radius: float = 5.0
    annulus_inner: float = 8.0
    annulus_outer: float = 12.0
    min_scale_stars: int = 20
    max_scale_scatter: float = 0.03
    min_star_snr: float = 10.0

    # Fusion.
    min_donors: int = 3
    clip_sigma: float = 3.0
    max_donors: int = 0  # 0 means use every accepted donor.
    tile_rows: int = 64

    def with_updates(self, **kwargs) -> "Config":
        return replace(self, **kwargs)
