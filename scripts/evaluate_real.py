#!/usr/bin/env python3
"""Real-trail held-out photometry on a sequence split into repair/reference pools.

The repair pool supplies donors; the reference pool supplies truth.  They are never
mixed.  For each star crossed by the target's trail we compare the damaged image, a
mask-only aperture, and the repaired image against the reference-pool magnitude.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.config import Config
from unmasking.fits_io import write_fits
from unmasking.fuse import reconstruct
from unmasking.masks import dilate, hough_trail_mask
from unmasking.metrics import dmag, frame_usable, select_crossed_stars, summarize
from unmasking.pipeline import load_sequence, reference_fluxes, reference_star_catalog
from unmasking.stars import aperture_flux, aperture_touches


def evenly_spaced(items: list, maximum: int) -> list:
    if maximum <= 0 or len(items) <= maximum:
        return items
    picks = np.linspace(0, len(items) - 1, maximum).round().astype(int)
    return [items[i] for i in dict.fromkeys(picks.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--out-dir", default="outputs/real")
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument(
        "--repair-end", type=int, default=70, help="repair pool is [0, repair-end)"
    )
    parser.add_argument("--max-targets", type=int, default=5)
    parser.add_argument(
        "--max-donors", type=int, default=30, help="0 uses the whole repair pool"
    )
    parser.add_argument("--max-reference", type=int, default=30)
    parser.add_argument("--min-trail-pixels", type=int, default=200)
    parser.add_argument("--min-snr", type=float, default=20.0)
    parser.add_argument(
        "--max-residual-fraction",
        type=float,
        default=0.02,
        help="usable-frame cut: fraction of hole pixels still detected as a trail",
    )
    parser.add_argument("--min-donors", type=int, default=3)
    parser.add_argument("--clip-sigma", type=float, default=3.0)
    parser.add_argument("--target-dilate", type=int, default=2)
    parser.add_argument("--donor-dilate", type=int, default=2)
    parser.add_argument("--target", default=None, help="optional explicit target FITS")
    parser.add_argument("--save-repaired", action="store_true")
    args = parser.parse_args()

    cfg = Config().with_updates(
        min_donors=args.min_donors,
        clip_sigma=args.clip_sigma,
        target_dilate=args.target_dilate,
        donor_dilate=args.donor_dilate,
    )
    paths, images, masks = load_sequence(
        args.frames_dir, args.masks_dir, args.pattern, require_masks=True
    )
    n = len(images)
    repair_end = min(max(args.repair_end, 1), n - 1)
    repair_indices = list(range(repair_end))
    reference_indices = list(range(repair_end, n))
    if len(reference_indices) < 2:
        raise SystemExit("reference pool is too small; adjust --repair-end")

    if args.target:
        target_index = next(
            (
                i
                for i, path in enumerate(paths)
                if os.path.abspath(path) == os.path.abspath(args.target)
            ),
            None,
        )
        if target_index is None:
            raise SystemExit(f"target not found in frames-dir: {args.target}")
        target_indices = [target_index]
    else:
        with_trails = [
            i for i in repair_indices if int(masks[i].sum()) >= args.min_trail_pixels
        ]
        target_indices = evenly_spaced(with_trails, args.max_targets)
    if not target_indices:
        raise SystemExit(
            "no repair-pool frame has a trail mask above --min-trail-pixels"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    all_rows = []
    frame_summaries = []

    for target_index in target_indices:
        target = images[target_index]
        target_mask = masks[target_index]
        hole = dilate(target_mask, cfg.target_dilate)
        donor_indices = [i for i in repair_indices if i != target_index]
        donor_indices = evenly_spaced(donor_indices, args.max_donors)
        ref_indices = evenly_spaced(reference_indices, args.max_reference)

        # The trail hides the stars we need to measure, so build the catalog in the
        # cleanest reference frame and transform its positions into target space.
        catalog_index = min(reference_indices, key=lambda i: int(masks[i].sum()))
        target_stars = reference_star_catalog(
            target, target_mask, images[catalog_index], masks[catalog_index], cfg
        )
        if target_stars is None or len(target_stars) == 0:
            print(f"frame {target_index}: no reference star catalog, skipping")
            continue

        print(
            f"frame {target_index}: {len(donor_indices)} donors, {len(ref_indices)} reference frames"
        )
        result = reconstruct(
            target,
            target_mask,
            [images[i] for i in donor_indices],
            [masks[i] for i in donor_indices],
            cfg,
            target_stars=target_stars,
        )
        ref_flux, ref_error, ref_count = reference_fluxes(
            target,
            target_mask,
            target_stars,
            [images[i] for i in ref_indices],
            [masks[i] for i in ref_indices],
            cfg,
        )
        ref_snr = ref_flux / np.maximum(ref_error, 1e-9)

        stars = select_crossed_stars(target_stars, target_mask, cfg)
        rows = []
        for star_index in stars:
            x, y = target_stars.xy[star_index]
            truth = ref_flux[star_index]
            if (
                not np.isfinite(truth)
                or truth <= 0
                or ref_snr[star_index] < args.min_snr
            ):
                continue
            if target[round(y), round(x)] >= cfg.saturation:
                continue
            damaged_flux = aperture_flux(target, x, y, cfg).flux
            mask_only_flux = aperture_flux(
                target, x, y, cfg, exclude=target_mask, area_correct=True
            ).flux
            repaired_flux = aperture_flux(result.image, x, y, cfg).flux
            usable_map = (~result.hole) | result.filled
            repaired_usable = not aperture_touches(
                ~usable_map, x, y, cfg.aperture_radius
            )
            row = {
                "frame": target_index,
                "x": float(x),
                "y": float(y),
                "reference_flux": float(truth),
                "reference_snr": float(ref_snr[star_index]),
                "reference_frames": int(ref_count[star_index]),
                "damaged_dmag": dmag(damaged_flux, truth),
                "mask_only_dmag": dmag(mask_only_flux, truth),
                "repaired_dmag": dmag(repaired_flux, truth)
                if repaired_usable
                else float("nan"),
                "damaged_flux": float(damaged_flux),
                "mask_only_flux": float(mask_only_flux),
                "repaired_flux": float(repaired_flux),
                "repaired_usable": bool(repaired_usable),
                "in_hole": bool(hole[round(y), round(x)]),
            }
            rows.append(row)
            all_rows.append(row)

        if not rows:
            print(
                f"frame {target_index}: no crossed stars with SNR >= {args.min_snr}, skipping"
            )
            continue

        summary = {
            label: summarize([row[f"{label}_dmag"] for row in rows])
            for label in ("damaged", "mask_only", "repaired")
        }
        dmag_ok, worst = frame_usable(rows, "repaired")
        residual_mask = hough_trail_mask(result.image, cfg)
        residual_fraction = (
            float(residual_mask[result.hole].mean()) if result.hole.any() else 0.0
        )
        residual_ok = residual_fraction <= args.max_residual_fraction
        usable = bool(dmag_ok and residual_ok)
        frame_summary = {
            "frame": target_index,
            "target": paths[target_index],
            "n_stars": len(rows),
            "accepted_donors": sum(1 for donor in result.donors if donor.accepted),
            "total_donors": len(result.donors),
            "coverage": result.coverage,
            "hole_pixels": int(result.hole.sum()),
            "filled_pixels": int(result.filled.sum()),
            "dmag": summary,
            "usable": usable,
            "dmag_ok": dmag_ok,
            "residual_fraction": residual_fraction,
            "residual_ok": residual_ok,
            "worst_repaired_dmag": worst,
            "reference_scatter_median": float(
                np.nanmedian(ref_error / np.maximum(ref_flux, 1e-9))
            ),
        }
        frame_summaries.append(frame_summary)
        print(
            f"  repaired median {summary['repaired']['median']:.4f} mag, "
            f"p95 |dmag| {summary['repaired']['p95_abs']:.4f}, "
            f"mask-only median {summary['mask_only']['median']:.4f}, "
            f"usable={usable}"
        )

        if args.save_repaired:
            write_fits(
                os.path.join(args.out_dir, f"repaired_frame_{target_index:04d}.fits"),
                result.image,
            )
            write_fits(
                os.path.join(args.out_dir, f"confidence_frame_{target_index:04d}.fits"),
                result.confidence,
            )
            write_fits(
                os.path.join(args.out_dir, f"sigma_frame_{target_index:04d}.fits"),
                result.sigma,
            )

    if not frame_summaries:
        raise SystemExit("no frames produced crossed-star measurements")

    aggregate = {
        "n_frames": len(frame_summaries),
        "n_stars": len(all_rows),
        "pool_split": {
            "repair_end": repair_end,
            "repair_frames": repair_end,
            "reference_frames": n - repair_end,
        },
        "damaged": summarize([row["damaged_dmag"] for row in all_rows]),
        "mask_only": summarize([row["mask_only_dmag"] for row in all_rows]),
        "repaired": summarize([row["repaired_dmag"] for row in all_rows]),
        "usable_frame_yield": float(
            np.mean([frame["usable"] for frame in frame_summaries])
        ),
        "reference_scatter_median": float(
            np.nanmedian(
                [frame["reference_scatter_median"] for frame in frame_summaries]
            )
        ),
        "frames": frame_summaries,
    }
    with open(
        os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(aggregate, handle, indent=2, default=float)
    if all_rows:
        with open(
            os.path.join(args.out_dir, "stars.csv"), "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    print(
        json.dumps(
            {k: v for k, v in aggregate.items() if k != "frames"},
            indent=2,
            default=float,
        )
    )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
