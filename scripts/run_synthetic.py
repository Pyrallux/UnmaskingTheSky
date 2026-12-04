import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

from unmasking.pipeline import local_path


def script(name: str) -> list[str]:
    return ["-m", f"scripts.{name}"]


def run(command: list[str], root: str) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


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
    python = sys.executable
    data = os.path.abspath(os.path.join(root, args.data_dir))
    out = os.path.abspath(os.path.join(root, args.out_dir))
    frames = os.path.join(data, "frames")
    synthetic = os.path.join(data, "synthetic")
    os.makedirs(out, exist_ok=True)

    if args.download:
        run(
            [
                python,
                *script("download_ztf"),
                "--out",
                data,
                "--cutout-arcsec",
                "600",
                "--source",
                "irsa",
            ],
            root,
        )
    if not glob.glob(os.path.join(frames, "*.fits")):
        raise SystemExit(f"no frames in {frames}; rerun with --download")
    run([python, "normalize_shapes.py", "--frames-dir", frames], root)

    synthetic_manifest = os.path.join(synthetic, "manifest.json")
    rebuild = args.rebuild_synthetic or not os.path.exists(synthetic_manifest)
    if not rebuild:
        rebuild = "sequence" not in read_json(synthetic_manifest)
    if rebuild:
        run(
            [
                python,
                *script("make_synthetic"),
                "--frames-dir",
                frames,
                "--out-dir",
                synthetic,
                "--targets",
                str(args.targets),
                "--donors",
                str(args.donors),
                "--seed",
                str(args.seed),
            ],
            root,
        )

    manifest = read_json(synthetic_manifest)
    sequence = local_path(manifest["sequence"])
    sequence_masks_raw = os.path.join(synthetic, "sequence_masks_raw")
    if args.rebuild_synthetic or not glob.glob(
        os.path.join(sequence_masks_raw, "*.fits")
    ):
        run(
            [
                python,
                *script("make_masks"),
                "--frames-dir",
                sequence,
                "--out-dir",
                sequence_masks_raw,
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
            root,
        )
    validation_path = os.path.join(out, "mask_validation.json")
    for stale in ("success", "failures", "plots", "mask_overlays"):
        stale_dir = os.path.join(out, stale)
        if os.path.isdir(stale_dir):
            shutil.rmtree(stale_dir)
    run(
        [
            python,
            *script("validate_masks"),
            "--frames-dir",
            sequence,
            "--masks-dir",
            sequence_masks_raw,
            "--out-dir",
            os.path.join(synthetic, "masks_final"),
            "--target-manifest",
            synthetic_manifest,
            "--fallback",
            args.fallback,
            "--failures-dir",
            os.path.join(out, "failures"),
            "--success-dir",
            os.path.join(out, "success"),
            "--manifest-out",
            validation_path,
            "--truth-dir",
            os.path.join(synthetic, "truth_masks"),
            "--min-truth-recall",
            "0.70",
        ],
        root,
    )
    validation = read_json(validation_path)
    accepted = set(validation["accepted_targets"])
    targets_dir = os.path.join(out, "targets")
    if os.path.isdir(targets_dir):
        shutil.rmtree(targets_dir)
    for frame in manifest["targets"]:
        stem = frame["stem"]
        if stem not in accepted:
            print(f"skipping failed synthetic target {stem}")
            continue
        run(
            [
                python,
                *script("reconstruct"),
                "--frames-dir",
                frames,
                "--masks-dir",
                os.path.join(synthetic, "masks_final"),
                "--target",
                local_path(frame["damaged"]),
                "--target-mask",
                os.path.join(synthetic, "masks_final", stem + ".fits"),
                "--exclude-stem",
                stem,
                "--out-dir",
                os.path.join(out, "targets", stem),
                "--max-donors",
                str(args.donors),
                "--min-donors",
                "3",
                "--target-dilate",
                "2",
            ],
            root,
        )

    run(
        [
            python,
            *script("evaluate_synthetic"),
            "--manifest",
            synthetic_manifest,
            "--reconstructions-dir",
            os.path.join(out, "targets"),
            "--out-dir",
            out,
        ],
        root,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
