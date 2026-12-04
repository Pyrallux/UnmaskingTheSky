import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

from unmasking.fits_io import frame_stem, read_mask, write_mask
from unmasking.masks import complete_trail_line
from unmasking.pipeline import find_mask


def _select_frames(
    frames: list[str],
    target_path: str,
    neighbors: int,
) -> list[str]:
    target_index = next(
        (
            index
            for index, path in enumerate(frames)
            if os.path.abspath(path) == target_path
        ),
        None,
    )
    if target_index is None:
        raise SystemExit(f"target not found in frames dir: {target_path}")
    before = neighbors // 2
    after = neighbors - before
    chosen = frames[max(0, target_index - before) : target_index]
    chosen += [frames[target_index]]
    chosen += frames[target_index + 1 : target_index + 1 + after]
    return chosen


def _run_starlinc(args, input_dir: str, mask_dir: str) -> None:
    command = [
        sys.executable,
        "-m",
        "scripts.make_masks",
        "--frames-dir",
        input_dir,
        "--out-dir",
        mask_dir,
        "--backend",
        "starlinc",
        "--starlinc-dir",
        args.starlinc_dir,
        "--group-size",
        str(max(2, args.group_size)),
        "--scale",
        str(args.scale),
        "--threshold",
        str(args.threshold),
        "--device",
        args.device,
    ]
    if args.starlinc_cmd:
        command.extend(["--starlinc-cmd", args.starlinc_cmd])
    subprocess.run(command, check=True)


def _write_target_mask(
    args,
    mask_dir: str,
    target_path: str,
) -> None:
    target_mask = find_mask(mask_dir, target_path)
    if target_mask is None:
        raise SystemExit("STARLINC produced no mask for the target")
    mask = read_mask(target_mask, threshold=args.threshold)
    if args.line_complete:
        mask = complete_trail_line(mask)
    output = os.path.join(args.out_dir, frame_stem(args.target) + ".fits")
    write_mask(output, mask)
    print(f"wrote target mask {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument("--line-complete", action="store_true")
    parser.add_argument("--starlinc-dir", default="STARLINC")
    parser.add_argument("--starlinc-cmd", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--group-size", type=int, default=5)
    args = parser.parse_args()

    frames = sorted(glob.glob(os.path.join(args.frames_dir, "*.fits")))
    target_path = os.path.abspath(args.target)
    chosen = _select_frames(frames, target_path, args.neighbors)
    os.makedirs(args.out_dir, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(prefix="target_input_") as input_dir,
        tempfile.TemporaryDirectory(prefix="target_masks_") as mask_dir,
    ):
        for path in chosen:
            shutil.copy2(path, os.path.join(input_dir, os.path.basename(path)))
        _run_starlinc(args, input_dir, mask_dir)
        _write_target_mask(args, mask_dir, target_path)


if __name__ == "__main__":
    main()
