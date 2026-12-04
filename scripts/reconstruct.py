import argparse
import glob
import json
import os

import numpy as np

from unmasking.config import Config
from unmasking.fits_io import frame_stem, read_fits, read_mask, write_fits
from unmasking.fuse import reconstruct
from unmasking.pipeline import (
    evenly_spaced,
    find_mask,
    select_donor_indices,
)


def _donor_record(donor) -> dict:
    return {
        "index": donor.index,
        "accepted": donor.accepted,
        "reason": donor.reason,
        "scale": donor.scale,
        "scale_scatter": donor.scale_scatter,
        "n_scale_stars": donor.n_scale_stars,
        "align_inliers": donor.align_inliers,
        "align_residual": donor.align_residual,
        "affine": None if donor.affine is None else donor.affine.tolist(),
        "used": donor.used,
    }


def _find_donors(
    frames_dir: str,
    pattern: str,
    target_path: str,
    excluded_stems: set[str],
) -> list[str]:
    donors = []
    for path in sorted(glob.glob(os.path.join(frames_dir, pattern))):
        if os.path.abspath(path) == target_path:
            continue
        if frame_stem(path) in excluded_stems:
            continue
        donors.append(path)
    return donors


def _load_donors(
    donor_paths: list[str],
    masks_dir: str,
    allow_missing_masks: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str | None]]:
    donors = []
    donor_masks = []
    donor_mask_paths = []
    missing = []
    for path in donor_paths:
        image, _ = read_fits(path)
        mask_path = find_mask(masks_dir, path)
        if mask_path is None:
            if not allow_missing_masks:
                raise SystemExit(
                    f"no mask for donor {path}; pass --allow-missing-masks "
                    "to treat it as clean"
                )
            missing.append(path)
            donor_masks.append(np.zeros(image.shape, dtype=bool))
            donor_mask_paths.append(None)
        else:
            donor_masks.append(read_mask(mask_path))
            donor_mask_paths.append(mask_path)
        donors.append(image)
    if missing:
        print(f"warning: {len(missing)} donor frames have no mask")
    return donors, donor_masks, donor_mask_paths


def _write_arrays(out_dir: str, result) -> None:
    os.makedirs(out_dir, exist_ok=True)
    write_fits(os.path.join(out_dir, "repaired.fits"), result.image)
    write_fits(os.path.join(out_dir, "confidence.fits"), result.confidence)
    write_fits(os.path.join(out_dir, "sigma.fits"), result.sigma)
    write_fits(os.path.join(out_dir, "n_donors.fits"), result.n_donors)
    write_fits(
        os.path.join(out_dir, "hole.fits"),
        result.hole.astype(np.uint8),
    )
    write_fits(
        os.path.join(out_dir, "filled.fits"),
        result.filled.astype(np.uint8),
    )


def _choose_donor_paths(
    all_paths: list[str],
    frames_dir: str,
    pattern: str,
    target_path: str,
    target_stem: str,
    excluded_stems: set[str],
    max_donors: int,
) -> list[str]:
    target_index = next(
        (
            index
            for index, path in enumerate(all_paths)
            if frame_stem(path) == target_stem
        ),
        None,
    )
    if target_index is None:
        donor_paths = _find_donors(
            frames_dir,
            pattern,
            target_path,
            excluded_stems,
        )
        return evenly_spaced(donor_paths, max_donors)
    excluded_indices = {
        index
        for index, path in enumerate(all_paths)
        if os.path.abspath(path) == target_path
        or frame_stem(path) in excluded_stems
    }
    donor_indices = select_donor_indices(
        target_index,
        len(all_paths),
        max_donors,
        excluded_indices,
    )
    return [all_paths[index] for index in donor_indices]


def _write_diagnostics(
    out_dir: str,
    target_path: str,
    target_mask_path: str,
    donor_paths: list[str],
    donor_mask_paths: list[str | None],
    result,
    config: Config,
) -> None:
    accepted = [donor for donor in result.donors if donor.accepted]
    diagnostics = {
        "target": target_path,
        "target_mask": target_mask_path,
        "donor_paths": donor_paths,
        "donor_mask_paths": donor_mask_paths,
        "donors": [_donor_record(donor) for donor in result.donors],
        "accepted_donors": len(accepted),
        "used_donors": sum(1 for donor in result.donors if donor.used),
        "coverage": result.coverage,
        "hole_pixels": int(result.hole.sum()),
        "filled_pixels": int(result.filled.sum()),
        "config": {
            "max_donors": config.max_donors,
            "min_donors": config.min_donors,
            "clip_sigma": config.clip_sigma,
            "target_dilate": config.target_dilate,
            "donor_dilate": config.donor_dilate,
            "tile_rows": config.tile_rows,
        },
    }
    with open(
        os.path.join(out_dir, "diagnostics.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(diagnostics, handle, indent=2, default=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--target-mask", default=None)
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--out-dir", default="outputs/reconstruct")
    parser.add_argument("--max-donors", type=int, default=0)
    parser.add_argument("--min-donors", type=int, default=3)
    parser.add_argument("--clip-sigma", type=float, default=3.0)
    parser.add_argument("--target-dilate", type=int, default=2)
    parser.add_argument("--donor-dilate", type=int, default=2)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--exclude-stem", action="append", default=[])
    parser.add_argument("--allow-missing-masks", action="store_true")
    args = parser.parse_args()

    config = Config().with_updates(
        max_donors=args.max_donors,
        min_donors=args.min_donors,
        clip_sigma=args.clip_sigma,
        target_dilate=args.target_dilate,
        donor_dilate=args.donor_dilate,
        tile_rows=args.tile_rows,
    )
    target_path = os.path.abspath(args.target)
    target, _ = read_fits(target_path)
    target_mask_path = args.target_mask or find_mask(
        args.masks_dir,
        target_path,
    )
    if target_mask_path is None:
        raise SystemExit("no target mask; pass --target-mask")
    target_mask = read_mask(target_mask_path)
    all_paths = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    target_stem = frame_stem(target_path)
    donor_paths = _choose_donor_paths(
        all_paths,
        args.frames_dir,
        args.pattern,
        target_path,
        target_stem,
        set(args.exclude_stem),
        args.max_donors,
    )
    if not donor_paths:
        raise SystemExit("no donor frames")
    donors, donor_masks, donor_mask_paths = _load_donors(
        donor_paths,
        args.masks_dir,
        args.allow_missing_masks,
    )
    print(f"target: {os.path.basename(target_path)}")
    print(f"donors: {len(donors)}")
    print(f"target mask: {target_mask_path}")
    result = reconstruct(
        target,
        target_mask,
        donors,
        donor_masks,
        config,
    )
    print(
        f"accepted donors: "
        f"{sum(1 for donor in result.donors if donor.accepted)}"
        f"/{len(result.donors)}"
    )
    print(
        f"filled: {int(result.filled.sum())}/{int(result.hole.sum())} "
        f"({100 * result.coverage:.1f}%)"
    )
    _write_arrays(args.out_dir, result)
    _write_diagnostics(
        args.out_dir,
        target_path,
        target_mask_path,
        donor_paths,
        donor_mask_paths,
        result,
        config,
    )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
