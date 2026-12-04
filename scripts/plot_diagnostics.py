import os

import numpy as np

from unmasking import plots
from unmasking.align import align_to_target
from unmasking.config import Config
from unmasking.fits_io import read_fits, read_mask
from unmasking.report import fusion_overlays, used_donors
from unmasking.stars import detect_stars


def save_target_panels(
    target_image: np.ndarray,
    repaired_image: np.ndarray,
    hole: np.ndarray,
    diagnostics: dict,
    config: Config,
    plot_dir: str,
) -> None:
    os.makedirs(plot_dir, exist_ok=True)
    target_stars = detect_stars(target_image, config, exclude=hole)
    donors = used_donors(diagnostics)
    if donors:
        donor = max(
            donors,
            key=lambda record: (
                record.get("n_scale_stars", 0),
                -record.get("align_residual", np.inf),
            ),
        )
        donor_index = int(donor["index"])
        donor_path = diagnostics["donor_paths"][donor_index]
        donor_image, _ = read_fits(donor_path)
        donor_mask_path = diagnostics["donor_mask_paths"][donor_index]
        donor_mask = (
            read_mask(donor_mask_path)
            if donor_mask_path
            else np.zeros(donor_image.shape, dtype=bool)
        )
        donor_stars = detect_stars(donor_image, config, exclude=donor_mask)
        alignment = align_to_target(
            target_stars,
            donor_image,
            config,
            donor_mask,
        )
        plots.save_feature_panel(
            target_image,
            donor_image,
            target_stars,
            donor_stars,
            os.path.join(plot_dir, "01_features.png"),
        )
        plots.save_match_panel(
            target_image,
            donor_image,
            target_stars,
            donor_stars,
            alignment,
            os.path.join(plot_dir, "02_matches.png"),
        )
    overlays = fusion_overlays(diagnostics, config)
    plots.save_fusion_panel(
        repaired_image,
        overlays,
        os.path.join(plot_dir, "03_fusion.png"),
    )
