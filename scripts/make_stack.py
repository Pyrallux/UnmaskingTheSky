#!/usr/bin/env python3
"""Build a median stack of aligned frames (alignment diagnostic and baseline).

This is the panorama-assignment warp-and-combine step applied along time: every
exposure is warped onto the reference grid, then the per-pixel median is taken.
It is not the reconstruction method, but it is the baseline that shows whether the
alignment and brightness matching are working.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.align import align_to_target, warp_tile, warp_to_target
from unmasking.config import Config
from unmasking.fits_io import write_fits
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
    parser.add_argument("--out-dir", default="outputs/stack")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--strip-rows", type=int, default=128)
    args = parser.parse_args()

    cfg = Config()
    _, images, masks = load_sequence(
        args.frames_dir,
        args.masks_dir,
        args.pattern,
        require_masks=bool(args.masks_dir),
    )
    target = images[args.reference_index]
    target_mask = masks[args.reference_index]
    hole = dilate(target_mask, cfg.target_dilate)
    target_stars = detect_stars(target, cfg, exclude=hole if hole.any() else None)
    if len(target_stars) < 3:
        raise SystemExit("not enough stars in the reference frame")

    indices = list(range(len(images)))
    if args.max_frames > 0:
        picks = np.linspace(0, len(indices) - 1, args.max_frames).round().astype(int)
        indices = [indices[i] for i in dict.fromkeys(picks.tolist())]

    transforms = []
    records = []
    for index in indices:
        if index == args.reference_index:
            transforms.append(
                (
                    index,
                    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                    1.0,
                    ~dilate(target_mask, cfg.donor_dilate),
                )
            )
            records.append(
                {"index": index, "scale": 1.0, "residual": 0.0, "inliers": 0}
            )
            continue
        alignment = align_to_target(target_stars, images[index], cfg, masks[index])
        if not alignment.ok:
            records.append({"index": index, "accepted": False, "reason": "alignment"})
            continue
        warped = warp_to_target(images[index], alignment.affine, target.shape)
        valid = (
            warp_to_target(
                (~dilate(masks[index], cfg.donor_dilate)).astype(np.float32),
                alignment.affine,
                target.shape,
                nearest=True,
            )
            > 0.5
        )
        scale = fit_scale(target, warped, target_stars, hole, ~valid, cfg)
        if not scale.ok:
            records.append({"index": index, "accepted": False, "reason": "scale"})
            continue
        transforms.append((index, alignment.affine, scale.scale, valid))
        records.append(
            {
                "index": index,
                "accepted": True,
                "scale": scale.scale,
                "scale_scatter": scale.scatter,
                "residual": alignment.residual,
                "inliers": alignment.n_inliers,
            }
        )

    if not transforms:
        raise SystemExit("no frames survived alignment and brightness matching")

    height, width = target.shape
    stack = np.empty(target.shape, dtype=np.float32)
    counts = np.zeros(target.shape, dtype=np.int16)
    for y0 in range(0, height, args.strip_rows):
        y1 = min(height, y0 + args.strip_rows)
        rows = y1 - y0
        block = np.full((len(transforms), rows, width), np.nan, dtype=np.float32)
        for i, (index, affine, scale, valid) in enumerate(transforms):
            tile = warp_tile(images[index], affine, 0, y0, width, rows)
            valid_tile = (
                warp_tile(
                    valid.astype(np.float32), affine, 0, y0, width, rows, nearest=True
                )
                > 0.5
            )
            block[i] = np.where(valid_tile, tile * scale, np.nan)
        with np.errstate(all="ignore"):
            stack[y0:y1] = np.nanmedian(block, axis=0)
        counts[y0:y1] = np.sum(np.isfinite(block), axis=0)
        print(f"rows {y0}:{y1} / {height}")

    coverage = counts / max(len(transforms), 1)
    os.makedirs(args.out_dir, exist_ok=True)
    write_fits(os.path.join(args.out_dir, "median_stack.fits"), stack)
    write_fits(os.path.join(args.out_dir, "n_frames.fits"), counts)
    write_fits(os.path.join(args.out_dir, "coverage.fits"), coverage)
    with open(
        os.path.join(args.out_dir, "stack.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "reference_index": args.reference_index,
                "n_used": len(transforms),
                "records": records,
            },
            handle,
            indent=2,
            default=float,
        )
    print(f"wrote {args.out_dir} ({len(transforms)} frames)")


if __name__ == "__main__":
    main()
