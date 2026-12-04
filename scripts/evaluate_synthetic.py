import argparse
import os

from scripts.plot_diagnostics import save_target_panels
from unmasking import plots
from unmasking.config import Config
from unmasking.fits_io import read_fits, read_mask
from unmasking.metrics import (
    confidence_coverage,
    intensity_stats,
    star_delta_magnitudes,
)
from unmasking.pipeline import local_path
from unmasking.report import (
    read_json,
    summarize_rows,
    write_csv,
    write_json,
    write_markdown,
)


def _draw_plots(
    frame: dict,
    diagnostics: dict,
    reconstruction_dir: str,
    plot_dir: str,
    config: Config,
) -> None:
    stem = frame["stem"]
    clean, _ = read_fits(local_path(frame["clean"]))
    damaged, _ = read_fits(local_path(frame["damaged"]))
    repaired, _ = read_fits(os.path.join(reconstruction_dir, "repaired.fits"))
    hole_data, _ = read_fits(os.path.join(reconstruction_dir, "hole.fits"))
    hole = hole_data > 0.5
    save_target_panels(
        damaged,
        repaired,
        hole,
        diagnostics,
        config,
        plot_dir,
    )
    target_mask_path = diagnostics.get("target_mask")
    starlinc_mask = read_mask(target_mask_path) if target_mask_path else hole
    plots.save_comparison(
        clean,
        repaired,
        os.path.join(plot_dir, "04_comparison.png"),
        starlinc_mask=starlinc_mask,
        hole=hole,
        synthetic=True,
    )
    print(f"wrote plots for {stem}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reconstructions-dir", required=True)
    parser.add_argument("--out-dir", required=True)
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
    plot_jobs = []
    for frame in manifest["targets"]:
        reconstruction_dir = os.path.join(
            args.reconstructions_dir, frame["stem"]
        )
        diagnostics_path = os.path.join(reconstruction_dir, "diagnostics.json")
        if not os.path.exists(diagnostics_path):
            continue
        diagnostics = read_json(diagnostics_path)
        clean, _ = read_fits(local_path(frame["clean"]))
        damaged, _ = read_fits(local_path(frame["damaged"]))
        repaired, _ = read_fits(
            os.path.join(reconstruction_dir, "repaired.fits")
        )
        confidence, _ = read_fits(
            os.path.join(reconstruction_dir, "confidence.fits")
        )
        sigma, _ = read_fits(os.path.join(reconstruction_dir, "sigma.fits"))
        hole_data, _ = read_fits(os.path.join(reconstruction_dir, "hole.fits"))
        hole = hole_data > 0.5
        intensity_metrics = intensity_stats(clean, damaged, repaired, hole)
        star_rows, star_summary = star_delta_magnitudes(
            clean,
            {"damaged": damaged, "repaired": repaired},
            hole,
            config,
        )
        confidence_metrics = confidence_coverage(clean, repaired, sigma, hole)
        metrics = {
            "target": frame["stem"],
            "source_frame": frame["source_frame"],
            "trail": frame["trail"],
            "pixel": intensity_metrics,
            "stars": star_summary,
            "star_rows": star_rows,
            "confidence": confidence_metrics,
            "accepted_donors": diagnostics.get("accepted_donors", 0),
            "used_donors": diagnostics.get("used_donors", 0),
            "total_donors": len(diagnostics.get("donors", [])),
            "coverage": diagnostics.get("coverage", 0.0),
        }
        write_json(os.path.join(reconstruction_dir, "metrics.json"), metrics)
        rows.append(
            {
                "target": frame["stem"],
                "n_pixels": intensity_metrics["n_pixels"],
                "reference_mean": intensity_metrics["reference_mean"],
                "reference_std": intensity_metrics["reference_std"],
                "damaged_mean": intensity_metrics["damaged_mean"],
                "damaged_std": intensity_metrics["damaged_std"],
                "reconstructed_mean": intensity_metrics["reconstructed_mean"],
                "reconstructed_std": intensity_metrics["reconstructed_std"],
                "difference_mean": intensity_metrics["difference_mean"],
                "difference_std": intensity_metrics["difference_std"],
                "mae": intensity_metrics["mae"],
                "rmse": intensity_metrics["rmse"],
                "p95_abs_difference": intensity_metrics["p95_abs_difference"],
                "psnr": intensity_metrics["psnr"],
                "ssim": intensity_metrics["ssim"],
                "recovered_fraction": intensity_metrics["recovered_fraction"],
                "n_stars": star_summary.get("n_stars", 0),
                "dmag_median": star_summary["repaired"]["median"],
                "dmag_p95_abs": star_summary["repaired"]["p95_abs"],
                "coverage_1sigma": confidence_metrics["coverage_1sigma"],
                "coverage_2sigma": confidence_metrics["coverage_2sigma"],
                "accepted_donors": diagnostics.get("accepted_donors", 0),
                "used_donors": diagnostics.get("used_donors", 0),
                "total_donors": len(diagnostics.get("donors", [])),
            }
        )
        plot_jobs.append((frame, diagnostics, reconstruction_dir))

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

    for frame, diagnostics, reconstruction_dir in plot_jobs:
        _draw_plots(
            frame,
            diagnostics,
            reconstruction_dir,
            os.path.join(args.out_dir, "plots", frame["stem"]),
            config,
        )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
