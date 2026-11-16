#!/usr/bin/env python3
"""Inject known trails into a clean sequence and measure reconstruction quality.

This is the exact tier of the proposal: the clean original is known, so pixel error,
flux recovery, and recovered star magnitudes are all measurable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.config import Config
from unmasking.fuse import reconstruct
from unmasking.metrics import (
    confidence_coverage,
    crossed_star_metrics,
    flux_recovery,
    psnr_in_mask,
    ssim_in_mask,
)
from unmasking.pipeline import load_sequence
from unmasking.stars import detect_stars
from unmasking.synthetic import inject_trail, line_through_point


def save_diagnostic(
    path: str,
    clean: np.ndarray,
    damaged: np.ndarray,
    mask_only: np.ndarray,
    repaired: np.ndarray,
    confidence: np.ndarray,
    hole: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = np.percentile(clean, [1, 99.5])
    residual = np.where(hole, repaired - clean, np.nan)
    limit = (
        np.nanpercentile(np.abs(residual), 99) if np.isfinite(residual).any() else 1.0
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=130)
    panels = [
        (clean, "clean (truth)", "gray", lo, hi),
        (damaged, "damaged", "gray", lo, hi),
        (mask_only, "mask-only baseline", "gray", lo, hi),
        (repaired, "repaired", "gray", lo, hi),
        (residual, "repaired - clean (hole)", "coolwarm", -limit, limit),
        (confidence, "confidence", "viridis", 0, 1),
    ]
    for axis, (image, title, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = axis.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.axis("off")
        fig.colorbar(im, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", default=None, help="masks for donor frames")
    parser.add_argument("--out-dir", default="outputs/synthetic")
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-donors", type=int, default=0)
    parser.add_argument("--min-donors", type=int, default=3)
    parser.add_argument("--clip-sigma", type=float, default=3.0)
    parser.add_argument("--target-dilate", type=int, default=2)
    parser.add_argument("--donor-dilate", type=int, default=2)
    parser.add_argument("--peak-flux", type=float, default=15000.0)
    parser.add_argument("--mask-radius", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = Config().with_updates(
        max_donors=args.max_donors,
        min_donors=args.min_donors,
        clip_sigma=args.clip_sigma,
        target_dilate=args.target_dilate,
        donor_dilate=args.donor_dilate,
    )
    if not args.masks_dir:
        print("warning: no --masks-dir; donor frames are assumed clean")
    paths, images, masks = load_sequence(
        args.frames_dir,
        args.masks_dir,
        args.pattern,
        require_masks=bool(args.masks_dir),
    )
    if not 0 <= args.target_index < len(images):
        raise SystemExit(
            f"target-index {args.target_index} outside 0..{len(images) - 1}"
        )
    clean = images[args.target_index]
    if masks[args.target_index].any():
        print(
            "warning: the target already has a trail mask; the injected-trail "
            "ground truth is contaminated. Pick a clean target for the exact tier."
        )
    donor_images = [image for i, image in enumerate(images) if i != args.target_index]
    donor_masks = [mask for i, mask in enumerate(masks) if i != args.target_index]
    if not donor_images:
        raise SystemExit("need at least one donor frame")

    rng = np.random.default_rng(args.seed)
    stars = detect_stars(clean, cfg)
    if len(stars) == 0:
        raise SystemExit("no stars detected in the clean target")
    # Pick from the brighter half so the trail actually matters.
    bright = np.argsort(stars.flux)[::-1][: max(3, len(stars) // 2)]

    os.makedirs(args.out_dir, exist_ok=True)
    trials = []
    for trial in range(args.trials):
        star_index = int(rng.choice(bright))
        point = tuple(stars.xy[star_index])
        angle = float(rng.uniform(0, np.pi))
        p0, p1 = line_through_point(clean.shape, point, angle)
        damaged, trail_mask, _ = inject_trail(
            clean, p0, p1, args.peak_flux, psf_sigma=1.1, mask_radius=args.mask_radius
        )
        sky = float(np.median(clean[~trail_mask]))
        result = reconstruct(damaged, trail_mask, donor_images, donor_masks, cfg)
        mask_only = np.where(result.hole, sky, damaged)
        repaired = result.image
        confidence = result.confidence
        hole = result.hole

        pixel = {}
        for label, image in (
            ("damaged", damaged),
            ("mask_only", mask_only),
            ("repaired", repaired),
        ):
            pixel[label] = {
                "psnr": psnr_in_mask(clean, image, hole),
                "ssim": ssim_in_mask(clean, image, hole),
            }
        recovery = flux_recovery(clean, damaged, repaired, hole)
        rows, star_summary = crossed_star_metrics(
            clean,
            {"damaged": damaged, "mask_only": mask_only, "repaired": repaired},
            trail_mask,
            cfg,
        )
        coverage = confidence_coverage(clean, repaired, result.sigma, hole)
        accepted = sum(1 for donor in result.donors if donor.accepted)

        trial_result = {
            "trial": trial,
            "target": paths[args.target_index],
            "star": {"x": point[0], "y": point[1]},
            "angle_rad": angle,
            "trail_pixels": int(trail_mask.sum()),
            "hole_pixels": int(result.hole.sum()),
            "filled_fraction": result.coverage,
            "accepted_donors": accepted,
            "total_donors": len(result.donors),
            "pixel": pixel,
            "flux_recovery": recovery,
            "stars": star_summary,
            "star_rows": rows,
            "confidence": coverage,
        }
        trials.append(trial_result)
        with open(
            os.path.join(args.out_dir, f"trial_{trial:02d}.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(trial_result, handle, indent=2, default=float)

        if not args.no_plots:
            save_diagnostic(
                os.path.join(args.out_dir, f"trial_{trial:02d}.png"),
                clean,
                damaged,
                mask_only,
                repaired,
                confidence,
                hole,
            )

        print(
            f"trial {trial}: PSNR {pixel['repaired']['psnr']:.2f} dB, "
            f"recovered {recovery['recovered_fraction']:.3f}, "
            f"median dmag {star_summary['repaired']['median']:.4f}, "
            f"filled {100 * result.coverage:.1f}%"
        )

    summary = {
        "n_trials": len(trials),
        "psnr_repaired_median": float(
            np.median([t["pixel"]["repaired"]["psnr"] for t in trials])
        ),
        "psnr_damaged_median": float(
            np.median([t["pixel"]["damaged"]["psnr"] for t in trials])
        ),
        "ssim_repaired_median": float(
            np.nanmedian([t["pixel"]["repaired"]["ssim"] for t in trials])
        ),
        "recovered_fraction_median": float(
            np.nanmedian([t["flux_recovery"]["recovered_fraction"] for t in trials])
        ),
        "dmag_repaired_median": float(
            np.nanmedian([t["stars"]["repaired"]["median"] for t in trials])
        ),
        "dmag_repaired_p95_abs_median": float(
            np.nanmedian([t["stars"]["repaired"]["p95_abs"] for t in trials])
        ),
        "dmag_mask_only_median": float(
            np.nanmedian([t["stars"]["mask_only"]["median"] for t in trials])
        ),
        "coverage_1sigma_median": float(
            np.nanmedian([t["confidence"]["coverage_1sigma"] for t in trials])
        ),
        "coverage_2sigma_median": float(
            np.nanmedian([t["confidence"]["coverage_2sigma"] for t in trials])
        ),
        "filled_fraction_median": float(
            np.median([t["filled_fraction"] for t in trials])
        ),
    }
    with open(
        os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {"summary": summary, "trials": trials}, handle, indent=2, default=float
        )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
