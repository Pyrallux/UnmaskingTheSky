import argparse
import os
import random

import numpy as np

from unmasking import plots
from unmasking.align import align_to_target
from unmasking.config import Config
from unmasking.fits_io import read_fits, read_mask
from unmasking.metrics import (
    confidence_coverage,
    intensity_stats,
    star_delta_magnitudes,
)
from unmasking.report import (
    fusion_overlays,
    read_json,
    summarize_rows,
    used_donors,
    write_csv,
    write_json,
    write_markdown,
)
from unmasking.stars import detect_stars


def _draw_panels(
    frame: dict,
    diagnostics: dict,
    recon_dir: str,
    panel_dir: str,
    config: Config,
) -> None:
    stem = frame["stem"]
    clean, _ = read_fits(frame["clean"])
    damaged, _ = read_fits(frame["damaged"])
    repaired, _ = read_fits(os.path.join(recon_dir, "repaired.fits"))
    confidence, _ = read_fits(os.path.join(recon_dir, "confidence.fits"))
    hole_data, _ = read_fits(os.path.join(recon_dir, "hole.fits"))
    hole = hole_data > 0.5
    os.makedirs(panel_dir, exist_ok=True)

    target_stars = detect_stars(damaged, config, exclude=hole)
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
            damaged,
            donor_image,
            target_stars,
            donor_stars,
            os.path.join(panel_dir, "01_features.png"),
        )
        plots.save_match_panel(
            damaged,
            donor_image,
            target_stars,
            donor_stars,
            alignment,
            os.path.join(panel_dir, "02_matches.png"),
        )
    overlays = fusion_overlays(diagnostics, damaged.shape, config)
    plots.save_fusion_panel(
        repaired,
        confidence,
        overlays,
        os.path.join(panel_dir, "03_fusion.png"),
    )
    stats = intensity_stats(clean, damaged, repaired, hole)
    plots.save_comparison(
        damaged,
        repaired,
        clean,
        hole,
        stats,
        os.path.join(panel_dir, "04_comparison.png"),
        show_metrics=True,
    )
    print(f"wrote panels for {stem}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reconstructions-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    config = Config()
    os.makedirs(args.out_dir, exist_ok=True)
    fields = [
        "target",
        "n_pixels",
        "reference_mean",
        "reference_std",
        "damaged_mean",
        "damaged_std",
        "reconstructed_mean",
        "reconstructed_std",
        "difference_mean",
        "difference_std",
        "mae",
        "rmse",
        "p95_abs_difference",
        "psnr",
        "ssim",
        "recovered_fraction",
        "n_stars",
        "dmag_median",
        "dmag_p95_abs",
        "coverage_1sigma",
        "coverage_2sigma",
        "accepted_donors",
        "used_donors",
        "total_donors",
    ]
    rows = []
    examples = []
    for frame in manifest["targets"]:
        recon_dir = os.path.join(args.reconstructions_dir, frame["stem"])
        diagnostics_path = os.path.join(recon_dir, "diagnostics.json")
        if not os.path.exists(diagnostics_path):
            continue
        diagnostics = read_json(diagnostics_path)
        clean, _ = read_fits(frame["clean"])
        damaged, _ = read_fits(frame["damaged"])
        repaired, _ = read_fits(os.path.join(recon_dir, "repaired.fits"))
        confidence, _ = read_fits(os.path.join(recon_dir, "confidence.fits"))
        sigma, _ = read_fits(os.path.join(recon_dir, "sigma.fits"))
        hole_data, _ = read_fits(os.path.join(recon_dir, "hole.fits"))
        hole = hole_data > 0.5
        stats = intensity_stats(clean, damaged, repaired, hole)
        star_rows, star_summary = star_delta_magnitudes(
            clean,
            {"damaged": damaged, "repaired": repaired},
            hole,
            config,
        )
        coverage = confidence_coverage(clean, repaired, sigma, hole)
        metrics = {
            "target": frame["stem"],
            "source_frame": frame["source_frame"],
            "trail": frame["trail"],
            "pixel": stats,
            "stars": star_summary,
            "star_rows": star_rows,
            "confidence": coverage,
            "accepted_donors": diagnostics.get("accepted_donors", 0),
            "used_donors": diagnostics.get("used_donors", 0),
            "total_donors": len(diagnostics.get("donors", [])),
            "coverage": diagnostics.get("coverage", 0.0),
        }
        write_json(os.path.join(recon_dir, "metrics.json"), metrics)
        rows.append(
            {
                "target": frame["stem"],
                "n_pixels": stats["n_pixels"],
                "reference_mean": stats["reference_mean"],
                "reference_std": stats["reference_std"],
                "damaged_mean": stats["damaged_mean"],
                "damaged_std": stats["damaged_std"],
                "reconstructed_mean": stats["reconstructed_mean"],
                "reconstructed_std": stats["reconstructed_std"],
                "difference_mean": stats["difference_mean"],
                "difference_std": stats["difference_std"],
                "mae": stats["mae"],
                "rmse": stats["rmse"],
                "p95_abs_difference": stats["p95_abs_difference"],
                "psnr": stats["psnr"],
                "ssim": stats["ssim"],
                "recovered_fraction": stats["recovered_fraction"],
                "n_stars": star_summary.get("n_stars", 0),
                "dmag_median": star_summary["repaired"]["median"],
                "dmag_p95_abs": star_summary["repaired"]["p95_abs"],
                "coverage_1sigma": coverage["coverage_1sigma"],
                "coverage_2sigma": coverage["coverage_2sigma"],
                "accepted_donors": diagnostics.get("accepted_donors", 0),
                "used_donors": diagnostics.get("used_donors", 0),
                "total_donors": len(diagnostics.get("donors", [])),
            }
        )
        examples.append((frame, diagnostics, recon_dir))

    if not rows:
        raise SystemExit("no reconstructions found")
    write_csv(os.path.join(args.out_dir, "metrics.csv"), rows, fields)
    write_markdown(os.path.join(args.out_dir, "metrics.md"), rows, fields)
    write_json(
        os.path.join(args.out_dir, "summary.json"),
        summarize_rows(rows, fields),
    )
    plots.save_summary_chart(
        rows,
        os.path.join(args.out_dir, "summary_chart.png"),
    )

    selected = random.Random(args.seed).sample(
        examples,
        min(args.examples, len(examples)),
    )
    for frame, diagnostics, recon_dir in selected:
        _draw_panels(
            frame,
            diagnostics,
            recon_dir,
            os.path.join(args.out_dir, "targets", frame["stem"]),
            config,
        )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
