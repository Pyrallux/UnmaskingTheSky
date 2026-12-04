import argparse
import glob
import os
import shutil

import numpy as np

from unmasking import plots
from unmasking.align import align_to_target
from unmasking.config import Config
from unmasking.fits_io import read_fits, read_mask
from unmasking.report import (
    fusion_overlays,
    read_json,
    used_donors,
    write_csv,
    write_json,
    write_markdown,
)
from unmasking.stars import detect_stars


def _draw_plots(
    field: str,
    target: str,
    original: np.ndarray,
    mask: np.ndarray,
    repaired: np.ndarray,
    hole: np.ndarray,
    diagnostics: dict,
    plot_dir: str,
    config: Config,
) -> None:
    os.makedirs(plot_dir, exist_ok=True)
    target_stars = detect_stars(original, config, exclude=hole)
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
            original,
            donor_image,
            target_stars,
            donor_stars,
            os.path.join(plot_dir, "01_features.png"),
        )
        plots.save_match_panel(
            original,
            donor_image,
            target_stars,
            donor_stars,
            alignment,
            os.path.join(plot_dir, "02_matches.png"),
        )
    overlays = fusion_overlays(diagnostics, config)
    plots.save_fusion_panel(
        repaired,
        overlays,
        os.path.join(plot_dir, "03_fusion.png"),
    )
    plots.save_comparison(
        original,
        repaired,
        os.path.join(plot_dir, "04_comparison.png"),
        starlinc_mask=mask,
        synthetic=False,
    )
    print(f"wrote plots for field {field} target {target}")


def _process_entry(
    field: str,
    entry: dict,
    out_dir: str,
    config: Config,
) -> dict | None:
    recon_dir = entry["reconstruction"]
    diagnostics_path = os.path.join(recon_dir, "diagnostics.json")
    if not os.path.exists(diagnostics_path):
        return None
    diagnostics = read_json(diagnostics_path)
    target = entry["target"]
    original, _ = read_fits(target)
    mask = read_mask(entry["mask"])
    repaired, _ = read_fits(os.path.join(recon_dir, "repaired.fits"))
    confidence, _ = read_fits(os.path.join(recon_dir, "confidence.fits"))
    hole_data, _ = read_fits(os.path.join(recon_dir, "hole.fits"))
    hole = hole_data > 0.5
    filled_data, _ = read_fits(os.path.join(recon_dir, "filled.fits"))
    filled = filled_data > 0.5
    metrics = {
        "field": field,
        "target": target,
        "mask_pixels": int(mask.sum()),
        "hole_pixels": int(hole.sum()),
        "filled_pixels": int(filled.sum()),
        "filled_fraction": (float(filled[hole].mean()) if hole.any() else 0.0),
        "accepted_donors": diagnostics.get("accepted_donors", 0),
        "used_donors": diagnostics.get("used_donors", 0),
        "total_donors": len(diagnostics.get("donors", [])),
        "mean_confidence": (
            float(confidence[hole].mean()) if hole.any() else 0.0
        ),
        "original_mean": (float(original[hole].mean()) if hole.any() else 0.0),
        "original_std": float(original[hole].std()) if hole.any() else 0.0,
        "reconstructed_mean": (
            float(repaired[hole].mean()) if hole.any() else 0.0
        ),
        "reconstructed_std": (
            float(repaired[hole].std()) if hole.any() else 0.0
        ),
    }
    write_json(os.path.join(recon_dir, "metrics.json"), metrics)
    legacy_dir = os.path.join(out_dir, f"field_{field}", "panels")
    if os.path.isdir(legacy_dir):
        shutil.rmtree(legacy_dir)
    _draw_plots(
        field,
        target,
        original,
        mask,
        repaired,
        hole,
        diagnostics,
        os.path.join(out_dir, f"field_{field}", "plots"),
        config,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--root", default="outputs/final/real")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if args.manifest:
        manifest = read_json(args.manifest)
    else:
        manifest = {"fields": {}}
        pattern = os.path.join(
            args.root,
            "field_*",
            "reconstruct",
            "diagnostics.json",
        )
        for path in sorted(glob.glob(pattern)):
            diagnostics = read_json(path)
            field = os.path.basename(os.path.dirname(os.path.dirname(path)))
            field = field.removeprefix("field_")
            manifest["fields"][field] = {
                "target": diagnostics["target"],
                "mask": diagnostics["target_mask"],
                "reconstruction": os.path.dirname(path),
            }
    config = Config()
    os.makedirs(args.out_dir, exist_ok=True)
    fields = [
        "field",
        "target",
        "mask_pixels",
        "hole_pixels",
        "filled_pixels",
        "filled_fraction",
        "accepted_donors",
        "used_donors",
        "total_donors",
        "mean_confidence",
        "original_mean",
        "original_std",
        "reconstructed_mean",
        "reconstructed_std",
    ]
    rows = []
    for field in sorted(manifest["fields"], key=int):
        entry = manifest["fields"][field]
        metrics = _process_entry(field, entry, args.out_dir, config)
        if metrics is not None:
            rows.append(metrics)
    if not rows:
        raise SystemExit("no real reconstructions found")
    write_csv(os.path.join(args.out_dir, "metrics.csv"), rows, fields)
    write_markdown(os.path.join(args.out_dir, "metrics.md"), rows, fields)
    write_json(os.path.join(args.out_dir, "summary.json"), {"fields": rows})
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
