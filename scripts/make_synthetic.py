import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np

from unmasking.fits_io import frame_stem, read_fits, write_fits, write_mask
from unmasking.pipeline import evenly_spaced, select_donor_indices
from unmasking.synthetic import inject_trail


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--targets", type=int, default=10)
    parser.add_argument("--donors", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--pattern", default="*.fits")
    args = parser.parse_args()

    frames = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not frames:
        raise SystemExit(f"no frames matching {args.pattern!r}")
    target_indices = evenly_spaced(list(range(len(frames))), args.targets)
    clean_dir = os.path.join(args.out_dir, "clean")
    damaged_dir = os.path.join(args.out_dir, "damaged")
    truth_dir = os.path.join(args.out_dir, "truth_masks")
    sequence_dir = os.path.join(args.out_dir, "sequence")
    for path in (clean_dir, damaged_dir, truth_dir, sequence_dir):
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)

    recorded = []
    target_by_stem = {}
    for trial, target_index in enumerate(target_indices):
        path = frames[target_index]
        stem = frame_stem(path)
        image, header = read_fits(path)
        rng = np.random.default_rng(args.seed + trial)
        damaged, truth_mask, metadata = inject_trail(image, rng)
        clean_path = os.path.join(clean_dir, stem + ".fits")
        damaged_path = os.path.join(damaged_dir, stem + ".fits")
        mask_path = os.path.join(truth_dir, stem + ".fits")
        write_fits(clean_path, image, header)
        write_fits(damaged_path, damaged, header)
        write_mask(mask_path, truth_mask)
        donor_indices = select_donor_indices(
            target_index,
            len(frames),
            args.donors,
        )
        recorded.append(
            {
                "trial": trial,
                "index": target_index,
                "stem": stem,
                "source_frame": path,
                "clean": clean_path,
                "damaged": damaged_path,
                "truth_mask": mask_path,
                "donors": [frames[index] for index in donor_indices],
                "trail": metadata,
            }
        )
        target_by_stem[stem] = damaged_path
        print(f"target {stem}: {metadata['length_px']:.0f} px trail")

    for source in frames:
        stem = frame_stem(source)
        destination = os.path.join(sequence_dir, stem + ".fits")
        _link_or_copy(target_by_stem.get(stem, source), destination)

    manifest = {
        "frames_dir": os.path.abspath(args.frames_dir),
        "sequence": Path(sequence_dir).as_posix(),
        "seed": args.seed,
        "targets": recorded,
    }
    with open(
        os.path.join(args.out_dir, "manifest.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {len(recorded)} synthetic targets to {args.out_dir}")
    print(f"wrote the temporal sequence to {sequence_dir}")


if __name__ == "__main__":
    main()
