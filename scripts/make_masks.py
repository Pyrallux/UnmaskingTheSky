import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from unmasking.fits_io import (
    frame_stem,
    read_fits,
    read_mask,
    write_fits,
    write_mask,
)
from unmasking.masks import hough_trail_mask


def starlinc_command(args) -> list[str]:
    if args.starlinc_cmd:
        return args.starlinc_cmd.split()
    executable = shutil.which("starlinc")
    if executable:
        return [executable]
    sibling = os.path.join(
        os.path.dirname(sys.executable),
        "starlinc.exe" if os.name == "nt" else "starlinc",
    )
    if os.path.exists(sibling):
        return [sibling]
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
    preferred = [
        path for path in candidates if f"{os.sep}masks{os.sep}" in path
    ]
    return min(preferred or candidates, key=len) if candidates else None


def link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        try:
            os.symlink(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def run_starlinc_group(
    frames: list[str],
    args,
    group_index: int,
) -> dict[str, np.ndarray]:
    originals = {}
    with (
        tempfile.TemporaryDirectory(prefix="starlinc_input_") as input_dir,
        tempfile.TemporaryDirectory(prefix="starlinc_output_") as output_dir,
    ):
        for path in frames:
            if args.scale == 1.0:
                link_or_copy(
                    os.path.abspath(path),
                    os.path.join(input_dir, os.path.basename(path)),
                )
            else:
                image, _ = read_fits(path)
                originals[path] = image
                small = cv2.resize(
                    image,
                    None,
                    fx=args.scale,
                    fy=args.scale,
                    interpolation=cv2.INTER_AREA,
                )
                write_fits(
                    os.path.join(input_dir, os.path.basename(path)),
                    small,
                )
        classifier = args.classifier_checkpoint or os.path.join(
            args.starlinc_dir or "",
            "checkpoints",
            "starlinc_resnet34.pth",
        )
        segmenter = args.segmenter_checkpoint or os.path.join(
            args.starlinc_dir or "",
            "checkpoints",
            "starlinc_unet.pth",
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
                image, _ = read_fits(path)
                found[path] = np.zeros(image.shape, dtype=bool)
                continue
            mask = read_mask(mask_path, threshold=args.threshold)
            if args.scale != 1.0:
                original = originals[path]
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (original.shape[1], original.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            found[path] = mask
        return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument(
        "--backend",
        choices=("starlinc", "hough"),
        default="starlinc",
    )
    parser.add_argument("--starlinc-dir", default=None)
    parser.add_argument("--starlinc-cmd", default=None)
    parser.add_argument("--classifier-checkpoint", default=None)
    parser.add_argument("--segmenter-checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--group-size", type=int, default=30)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--hough-threshold", type=float, default=6.0)
    parser.add_argument("--hough-max-gap", type=int, default=12)
    args = parser.parse_args()

    frames = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not frames:
        raise SystemExit(
            f"no frames matching {args.pattern!r} in {args.frames_dir}"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {
        "backend": args.backend,
        "threshold": args.threshold,
        "scale": args.scale,
        "frames": [],
    }

    if args.backend == "starlinc":
        if len(frames) < 2:
            raise SystemExit(
                "STARLINC requires at least 2 frames; "
                "download more exposures or use --backend hough"
            )
        groups = [
            frames[start : start + args.group_size]
            for start in range(0, len(frames), args.group_size)
        ]
        if len(groups) > 1 and len(groups[-1]) == 1:
            groups[-2].extend(groups.pop())
        for group_index, group in enumerate(groups):
            produced = run_starlinc_group(group, args, group_index)
            for path, mask in produced.items():
                output = os.path.join(args.out_dir, frame_stem(path) + ".fits")
                write_mask(output, mask)
                manifest["frames"].append(
                    {"frame": path, "mask": output, "source": "starlinc"}
                )
    else:
        for path in frames:
            image, _ = read_fits(path)
            mask = hough_trail_mask(
                image,
                args.hough_threshold,
                args.hough_max_gap,
            )
            output = os.path.join(args.out_dir, frame_stem(path) + ".fits")
            write_mask(output, mask)
            manifest["frames"].append(
                {"frame": path, "mask": output, "source": "hough"}
            )
            print(f"{os.path.basename(path)}: {int(mask.sum())} mask pixels")

    with open(
        os.path.join(args.out_dir, "mask_manifest.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {len(manifest['frames'])} masks to {args.out_dir}")


if __name__ == "__main__":
    main()
