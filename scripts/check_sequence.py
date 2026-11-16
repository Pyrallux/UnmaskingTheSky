#!/usr/bin/env python3
"""Week-1 checks: alignment residual, brightness scatter, and donor coverage."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.align import align_to_target, warp_to_target
from unmasking.config import Config
from unmasking.masks import dilate
from unmasking.photometry import fit_scale
from unmasking.pipeline import load_sequence
from unmasking.stars import detect_stars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", default=None)
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--min-donors", type=int, default=3)
    parser.add_argument("--target-dilate", type=int, default=2)
    parser.add_argument("--donor-dilate", type=int, default=2)
    parser.add_argument("--out", default="outputs/sequence_check.json")
    args = parser.parse_args()

    cfg = Config().with_updates(
        min_donors=args.min_donors,
        target_dilate=args.target_dilate,
        donor_dilate=args.donor_dilate,
    )
    paths, images, masks = load_sequence(
        args.frames_dir,
        args.masks_dir,
        args.pattern,
        require_masks=bool(args.masks_dir),
    )
    target = images[args.reference_index]
    target_mask = masks[args.reference_index]
    hole = dilate(target_mask, cfg.target_dilate)
    target_stars = detect_stars(target, cfg, exclude=hole if hole.any() else None)
    print(
        f"reference {args.reference_index}: {len(target_stars)} stars, {int(hole.sum())} hole pixels"
    )
    if not hole.any():
        print(
            "reference mask is empty; coverage will be trivial. Pass --masks-dir for a real check."
        )

    valid_count = np.zeros(target.shape, dtype=np.int32)
    records = []
    for index, (image, mask) in enumerate(zip(images, masks)):
        if index == args.reference_index:
            continue
        alignment = align_to_target(target_stars, image, cfg, mask)
        record = {
            "index": index,
            "path": paths[index],
            "inliers": alignment.n_inliers,
            "matches": alignment.n_matches,
            "residual": alignment.residual if np.isfinite(alignment.residual) else None,
            "alignment_ok": alignment.ok,
            "scale": None,
            "scale_scatter": None,
        }
        if alignment.ok:
            warped = warp_to_target(image, alignment.affine, target.shape)
            valid = (
                warp_to_target(
                    (~dilate(mask, cfg.donor_dilate)).astype(np.float32),
                    alignment.affine,
                    target.shape,
                    nearest=True,
                )
                > 0.5
            )
            scale = fit_scale(target, warped, target_stars, hole, ~valid, cfg)
            record["scale"] = scale.scale if np.isfinite(scale.scale) else None
            record["scale_scatter"] = (
                scale.scatter if np.isfinite(scale.scatter) else None
            )
            record["scale_ok"] = bool(scale.ok)
            if scale.ok:
                valid_count += valid.astype(np.int32)
        records.append(record)

    accepted = [
        record
        for record in records
        if record["alignment_ok"] and record.get("scale_ok")
    ]
    residuals = np.array(
        [record["residual"] for record in accepted if record["residual"] is not None]
    )
    scales = np.array(
        [record["scale"] for record in accepted if record["scale"] is not None]
    )
    scatters = np.array(
        [
            record["scale_scatter"]
            for record in accepted
            if record["scale_scatter"] is not None
        ]
    )
    coverage = (
        float(np.mean(valid_count[hole] >= args.min_donors)) if hole.any() else 1.0
    )
    median_valid = float(np.median(valid_count[hole])) if hole.any() else None

    summary = {
        "reference_index": args.reference_index,
        "n_frames": len(images),
        "n_hole_pixels": int(hole.sum()),
        "n_aligned": len(accepted),
        "median_alignment_residual": float(np.median(residuals))
        if residuals.size
        else None,
        "max_alignment_residual": float(np.max(residuals)) if residuals.size else None,
        "median_scale": float(np.median(scales)) if scales.size else None,
        "scale_std": float(np.std(scales)) if scales.size else None,
        "median_scale_scatter": float(np.median(scatters)) if scatters.size else None,
        "max_scale_scatter": float(np.max(scatters)) if scatters.size else None,
        "median_valid_donors_in_hole": median_valid,
        "donor_coverage": coverage,
        "passes_alignment": bool(residuals.size and np.median(residuals) < 0.2),
        "passes_coverage": bool(coverage >= 0.6),
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
