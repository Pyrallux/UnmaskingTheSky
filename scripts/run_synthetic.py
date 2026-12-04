import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

from unmasking.pipeline import local_path, missing_mask_stems


@dataclass
class RunPaths:
    root: str
    python: str
    data: str
    out: str
    frames: str
    synthetic: str


def script(name: str) -> list[str]:
    return ["-m", f"scripts.{name}"]


def run(command: list[str], root: str) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _download(args, paths: RunPaths) -> None:
    if not args.download:
        return
    run(
        [
            paths.python,
            *script("download_ztf"),
            "--out",
            paths.data,
            "--cutout-arcsec",
            "600",
            "--source",
            "irsa",
        ],
        paths.root,
    )


def _ensure_frames(paths: RunPaths) -> None:
    if not glob.glob(os.path.join(paths.frames, "*.fits")):
        raise SystemExit(f"no frames in {paths.frames}; rerun with --download")
    run(
        [paths.python, "normalize_shapes.py", "--frames-dir", paths.frames],
        paths.root,
    )


def _ensure_synthetic(args, paths: RunPaths) -> tuple[str, dict]:
    manifest_path = os.path.join(paths.synthetic, "manifest.json")
    rebuild = args.rebuild_synthetic or not os.path.exists(manifest_path)
    if not rebuild:
        rebuild = "sequence" not in read_json(manifest_path)
    if rebuild:
        run(
            [
                paths.python,
                *script("make_synthetic"),
                "--frames-dir",
                paths.frames,
                "--out-dir",
                paths.synthetic,
                "--targets",
                str(args.targets),
                "--donors",
                str(args.donors),
                "--seed",
                str(args.seed),
            ],
            paths.root,
        )
    return manifest_path, read_json(manifest_path)


def _ensure_sequence_masks(
    args,
    paths: RunPaths,
    manifest: dict,
) -> tuple[str, str]:
    sequence = local_path(manifest["sequence"])
    masks_raw = os.path.join(paths.synthetic, "sequence_masks_raw")
    if args.rebuild_synthetic or missing_mask_stems(sequence, masks_raw):
        shutil.rmtree(masks_raw, ignore_errors=True)
        run(
            [
                paths.python,
                *script("make_masks"),
                "--frames-dir",
                sequence,
                "--out-dir",
                masks_raw,
                "--backend",
                "starlinc",
                "--starlinc-dir",
                "STARLINC",
                "--group-size",
                "30",
                "--threshold",
                str(args.threshold),
                "--device",
                args.device,
            ],
            paths.root,
        )
    missing_masks = missing_mask_stems(sequence, masks_raw)
    if missing_masks:
        raise SystemExit(
            f"missing {len(missing_masks)} sequence masks after STARLINC"
        )
    return sequence, masks_raw


def _clear_stale_outputs(paths: RunPaths) -> None:
    for stale in ("success", "failures", "plots", "mask_overlays"):
        stale_dir = os.path.join(paths.out, stale)
        if os.path.isdir(stale_dir):
            shutil.rmtree(stale_dir)


def _validate_masks(
    args,
    paths: RunPaths,
    sequence: str,
    masks_raw: str,
    manifest_path: str,
) -> dict:
    validation_path = os.path.join(paths.out, "mask_validation.json")
    run(
        [
            paths.python,
            *script("validate_masks"),
            "--frames-dir",
            sequence,
            "--masks-dir",
            masks_raw,
            "--out-dir",
            os.path.join(paths.synthetic, "masks_final"),
            "--target-manifest",
            manifest_path,
            "--fallback",
            args.fallback,
            "--failures-dir",
            os.path.join(paths.out, "failures"),
            "--success-dir",
            os.path.join(paths.out, "success"),
            "--manifest-out",
            validation_path,
            "--truth-dir",
            os.path.join(paths.synthetic, "truth_masks"),
            "--min-truth-recall",
            "0.70",
        ],
        paths.root,
    )
    return read_json(validation_path)


def _reconstruct_targets(
    args,
    paths: RunPaths,
    manifest: dict,
    validation: dict,
) -> None:
    accepted = set(validation["accepted_targets"])
    targets_dir = os.path.join(paths.out, "targets")
    if os.path.isdir(targets_dir):
        shutil.rmtree(targets_dir)
    for frame in manifest["targets"]:
        stem = frame["stem"]
        if stem not in accepted:
            print(f"skipping failed synthetic target {stem}")
            continue
        run(
            [
                paths.python,
                *script("reconstruct"),
                "--frames-dir",
                paths.frames,
                "--masks-dir",
                os.path.join(paths.synthetic, "masks_final"),
                "--target",
                local_path(frame["damaged"]),
                "--target-mask",
                os.path.join(paths.synthetic, "masks_final", stem + ".fits"),
                "--exclude-stem",
                stem,
                "--out-dir",
                os.path.join(targets_dir, stem),
                "--max-donors",
                str(args.donors),
                "--min-donors",
                "3",
                "--target-dilate",
                "2",
            ],
            paths.root,
        )


def _evaluate(paths: RunPaths, manifest_path: str) -> None:
    run(
        [
            paths.python,
            *script("evaluate_synthetic"),
            "--manifest",
            manifest_path,
            "--reconstructions-dir",
            os.path.join(paths.out, "targets"),
            "--out-dir",
            paths.out,
        ],
        paths.root,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/ztf_20190529")
    parser.add_argument("--out-dir", default="outputs/final/synthetic")
    parser.add_argument("--targets", type=int, default=20)
    parser.add_argument("--donors", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--fallback",
        choices=("none", "hough"),
        default="none",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--rebuild-synthetic", action="store_true")
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = RunPaths(
        root=root,
        python=sys.executable,
        data=os.path.abspath(os.path.join(root, args.data_dir)),
        out=os.path.abspath(os.path.join(root, args.out_dir)),
        frames=os.path.abspath(os.path.join(root, args.data_dir, "frames")),
        synthetic=os.path.abspath(
            os.path.join(root, args.data_dir, "synthetic")
        ),
    )
    os.makedirs(paths.out, exist_ok=True)
    _download(args, paths)
    _ensure_frames(paths)
    manifest_path, manifest = _ensure_synthetic(args, paths)
    sequence, masks_raw = _ensure_sequence_masks(args, paths, manifest)
    _clear_stale_outputs(paths)
    validation = _validate_masks(
        args,
        paths,
        sequence,
        masks_raw,
        manifest_path,
    )
    _reconstruct_targets(args, paths, manifest, validation)
    _evaluate(paths, manifest_path)
    print(f"wrote {paths.out}")


if __name__ == "__main__":
    main()
