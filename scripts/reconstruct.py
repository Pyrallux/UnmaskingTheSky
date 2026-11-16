#!/usr/bin/env python3
"""Reconstruct one damaged frame from a directory of neighbouring exposures."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.config import Config
from unmasking.fits_io import read_fits, read_mask, write_fits
from unmasking.fuse import reconstruct
from unmasking.masks import dilate
from unmasking.pipeline import find_mask


def save_preview(
    path: str,
    target: np.ndarray,
    repaired: np.ndarray,
    confidence: np.ndarray,
    hole: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = np.percentile(target, [1, 99.5])
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), dpi=130)
    axes[0].imshow(target, cmap="gray", vmin=lo, vmax=hi)
    axes[0].set_title("target (damaged)")
    axes[1].imshow(repaired, cmap="gray", vmin=lo, vmax=hi)
    axes[1].set_title("repaired")
    axes[2].imshow(np.where(hole, repaired, np.nan), cmap="gray", vmin=lo, vmax=hi)
    axes[2].set_title("hole only")
    im = axes[3].imshow(confidence, cmap="viridis", vmin=0, vmax=1)
    axes[3].set_title("confidence")
    fig.colorbar(im, ax=axes[3], fraction=0.046)
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--target", required=True, help="target FITS path")
    parser.add_argument("--masks-dir", default=None)
    parser.add_argument("--target-mask", default=None, help="override target mask path")
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--out-dir", default="outputs/reconstruct")
    parser.add_argument(
        "--max-donors", type=int, default=0, help="0 uses every accepted donor"
    )
    parser.add_argument("--min-donors", type=int, default=3)
    parser.add_argument("--clip-sigma", type=float, default=3.0)
    parser.add_argument("--target-dilate", type=int, default=2)
    parser.add_argument("--donor-dilate", type=int, default=2)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--allow-missing-masks", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    cfg = Config().with_updates(
        max_donors=args.max_donors,
        min_donors=args.min_donors,
        clip_sigma=args.clip_sigma,
        target_dilate=args.target_dilate,
        donor_dilate=args.donor_dilate,
        tile_rows=args.tile_rows,
    )
    target_path = os.path.abspath(args.target)
    target, _ = read_fits(target_path)
    target_mask_path = args.target_mask or find_mask(args.masks_dir, target_path)
    if target_mask_path is None:
        raise SystemExit("no target mask; pass --target-mask or --masks-dir")
    target_mask = read_mask(target_mask_path)

    donor_paths = [
        path
        for path in sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
        if os.path.abspath(path) != target_path
    ]
    if not donor_paths:
        raise SystemExit("no donor frames")
    donors, donor_masks = [], []
    missing = []
    for path in donor_paths:
        image, _ = read_fits(path)
        mask_path = find_mask(args.masks_dir, path)
        if mask_path is None:
            if not args.allow_missing_masks:
                raise SystemExit(
                    f"no mask for donor {path}; pass --allow-missing-masks to treat it as clean"
                )
            missing.append(path)
            donor_masks.append(np.zeros(image.shape, dtype=bool))
        else:
            donor_masks.append(read_mask(mask_path))
        donors.append(image)
    if missing:
        print(
            f"warning: {len(missing)} donor frames have no mask; treating them as clean"
        )

    print(f"target: {os.path.basename(target_path)}")
    print(f"donors: {len(donors)}")
    print(f"hole pixels (dilated): {int(dilate(target_mask, cfg.target_dilate).sum())}")

    result = reconstruct(target, target_mask, donors, donor_masks, cfg)
    accepted = [d for d in result.donors if d.accepted]
    print(f"accepted donors: {len(accepted)}/{len(result.donors)}")
    print(
        f"filled: {int(result.filled.sum())}/{int(result.hole.sum())} ({100 * result.coverage:.1f}%)"
    )

    os.makedirs(args.out_dir, exist_ok=True)
    write_fits(os.path.join(args.out_dir, "repaired.fits"), result.image)
    write_fits(os.path.join(args.out_dir, "confidence.fits"), result.confidence)
    write_fits(os.path.join(args.out_dir, "sigma.fits"), result.sigma)
    write_fits(os.path.join(args.out_dir, "n_donors.fits"), result.n_donors)
    write_fits(os.path.join(args.out_dir, "hole.fits"), result.hole.astype(np.uint8))
    write_fits(
        os.path.join(args.out_dir, "filled.fits"), result.filled.astype(np.uint8)
    )

    diagnostics = {
        "target": target_path,
        "target_mask": target_mask_path,
        "donors": [d.__dict__ for d in result.donors],
        "accepted_donors": len(accepted),
        "coverage": result.coverage,
        "hole_pixels": int(result.hole.sum()),
        "filled_pixels": int(result.filled.sum()),
        "config": cfg.__dict__,
    }
    with open(
        os.path.join(args.out_dir, "diagnostics.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(diagnostics, handle, indent=2, default=float)

    if not args.no_preview:
        save_preview(
            os.path.join(args.out_dir, "preview.png"),
            target,
            result.image,
            result.confidence,
            result.hole,
        )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
