#!/usr/bin/env python3
"""Produce per-frame trail masks.

Preferred backend is the released STARLINC checkpoints (external repo).  The Hough
backend is a conservative offline fallback; ``empty`` writes clean masks for control
sequences.  Output names match frame stems so the other scripts find them.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.config import Config
from unmasking.fits_io import frame_stem, read_fits, read_mask, write_mask
from unmasking.masks import dilate, hough_trail_mask


def starlinc_command(args) -> list[str]:
    if args.starlinc_cmd:
        return args.starlinc_cmd.split()
    executable = shutil.which("starlinc")
    if executable:
        return [executable]
    return [sys.executable, "-m", "starlinc"]


def find_mask_file(output_dir: str, stem: str) -> str | None:
    candidates = []
    for root, _, files in os.walk(output_dir):
        for name in files:
            if not name.lower().endswith(
                (".png", ".fits", ".fit", ".npy", ".tif", ".tiff")
            ):
                continue
            candidate_stem = frame_stem(name)
            if candidate_stem == stem or candidate_stem.startswith(stem + "_"):
                candidates.append(os.path.join(root, name))
    preferred = [path for path in candidates if f"{os.sep}masks{os.sep}" in path]
    return min(preferred or candidates, key=len) if candidates else None


def link_or_copy(source: str, destination: str) -> None:
    """Hardlink when possible; copy on Windows or across volumes."""
    try:
        os.link(source, destination)
    except OSError:
        try:
            os.symlink(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def run_starlinc_group(
    frames: list[str], args, group_index: int
) -> dict[str, np.ndarray]:
    with (
        tempfile.TemporaryDirectory(prefix="starlinc_input_") as input_dir,
        tempfile.TemporaryDirectory(prefix="starlinc_output_") as output_dir,
    ):
        for path in frames:
            link_or_copy(
                os.path.abspath(path), os.path.join(input_dir, os.path.basename(path))
            )
        classifier = args.classifier_checkpoint or os.path.join(
            args.starlinc_dir or "", "checkpoints", "starlinc_resnet34.pth"
        )
        segmenter = args.segmenter_checkpoint or os.path.join(
            args.starlinc_dir or "", "checkpoints", "starlinc_unet.pth"
        )
        command = starlinc_command(args) + [
            "infer",
            "--input-dir",
            input_dir,
            "--classifier-checkpoint",
            classifier,
            "--segmenter-checkpoint",
            segmenter,
            "--output-dir",
            output_dir,
            "--device",
            args.device,
            "--threshold",
            str(args.threshold),
        ]
        print(f"STARLINC group {group_index}: {len(frames)} frames")
        subprocess.run(command, check=True)
        found = {}
        for path in frames:
            stem = frame_stem(path)
            mask_path = find_mask_file(output_dir, stem)
            if mask_path is None:
                raise RuntimeError(f"STARLINC produced no mask for {path}")
            found[path] = read_mask(mask_path, threshold=args.threshold)
        return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument(
        "--backend", choices=("starlinc", "hough", "empty"), default="starlinc"
    )
    parser.add_argument(
        "--starlinc-dir",
        default=None,
        help="STARLINC checkout (for default checkpoints)",
    )
    parser.add_argument(
        "--starlinc-cmd", default=None, help="override the starlinc executable"
    )
    parser.add_argument("--classifier-checkpoint", default=None)
    parser.add_argument("--segmenter-checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--group-size", type=int, default=30)
    parser.add_argument(
        "--dilate",
        type=int,
        default=0,
        help="extra mask dilation; fusion dilates again",
    )
    args = parser.parse_args()

    frames = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not frames:
        raise SystemExit(f"no frames matching {args.pattern!r} in {args.frames_dir}")
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config()
    manifest = {
        "backend": args.backend,
        "threshold": args.threshold,
        "dilate": args.dilate,
        "frames": [],
    }

    if args.backend == "starlinc":
        for start in range(0, len(frames), args.group_size):
            group = frames[start : start + args.group_size]
            produced = run_starlinc_group(group, args, start // args.group_size)
            for path, mask in produced.items():
                if args.dilate > 0:
                    mask = dilate(mask, args.dilate)
                output = os.path.join(args.out_dir, frame_stem(path) + ".fits")
                write_mask(output, mask)
                manifest["frames"].append(
                    {"frame": path, "mask": output, "source": "starlinc"}
                )
    elif args.backend == "hough":
        for path in frames:
            image, _ = read_fits(path)
            mask = hough_trail_mask(image, cfg)
            if args.dilate > 0:
                mask = dilate(mask, args.dilate)
            output = os.path.join(args.out_dir, frame_stem(path) + ".fits")
            write_mask(output, mask)
            manifest["frames"].append(
                {"frame": path, "mask": output, "source": "hough"}
            )
            print(f"{os.path.basename(path)}: {int(mask.sum())} mask pixels")
    else:
        for path in frames:
            image, _ = read_fits(path)
            mask = np.zeros(image.shape, dtype=bool)
            output = os.path.join(args.out_dir, frame_stem(path) + ".fits")
            write_mask(output, mask)
            manifest["frames"].append(
                {"frame": path, "mask": output, "source": "empty"}
            )

    with open(
        os.path.join(args.out_dir, "mask_manifest.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {len(manifest['frames'])} masks to {args.out_dir}")


if __name__ == "__main__":
    main()
