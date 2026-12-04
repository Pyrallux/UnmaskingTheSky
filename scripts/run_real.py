import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

from unmasking.pipeline import missing_mask_stems

FIELDS = {
    "382": {
        "ccd": 10,
        "qid": 3,
        "filter": "zr",
        "date": "2021-02-06",
        "ra": 266.750232,
        "dec": -8.990257,
        "target": "ztf_20210206553611.fits",
        "donors": 4,
        "scale": 0.25,
        "mask_threshold": 0.5,
        "line_complete": False,
    },
    "590": {
        "ccd": 5,
        "qid": 2,
        "filter": "zr",
        "date": "2020-06-20",
        "ra": 291.302847,
        "dec": 18.443268,
        "target": "ztf_20200620441331.fits",
        "donors": 30,
        "scale": 0.25,
        "mask_threshold": 0.5,
        "line_complete": False,
    },
}


def script(name: str) -> list[str]:
    return ["-m", f"scripts.{name}"]


def run(command: list[str], root: str) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _download_command(
    python: str,
    data: str,
    field: str,
    settings: dict,
) -> list[str]:
    command = [
        python,
        *script("download_ztf"),
        "--out",
        data,
        "--field",
        field,
        "--ccd",
        str(settings["ccd"]),
        "--qid",
        str(settings["qid"]),
        "--filter",
        settings["filter"],
        "--ra",
        str(settings["ra"]),
        "--dec",
        str(settings["dec"]),
        "--cutout-arcsec",
        "900",
        "--source",
        "irsa",
        "--date",
        settings["date"],
    ]
    return command


def _ensure_starlinc_masks(
    python: str,
    root: str,
    field: str,
    settings: dict,
    data: str,
    device: str,
    skip_masks: bool,
) -> str:
    frames = os.path.join(data, "frames")
    scale = float(settings["scale"])
    masks_raw = os.path.join(data, f"masks_raw_s{scale}")
    existing = os.path.join(data, "masks")
    if (
        scale == 1.0
        and not glob.glob(os.path.join(masks_raw, "*.fits"))
        and not missing_mask_stems(frames, existing)
    ):
        masks_raw = existing
    if missing_mask_stems(frames, masks_raw):
        if os.path.abspath(masks_raw) != os.path.abspath(existing):
            shutil.rmtree(masks_raw, ignore_errors=True)
        skip_masks = False
    if not skip_masks and missing_mask_stems(frames, masks_raw):
        run(
            [
                python,
                *script("make_masks"),
                "--frames-dir",
                frames,
                "--out-dir",
                masks_raw,
                "--backend",
                "starlinc",
                "--starlinc-dir",
                "STARLINC",
                "--group-size",
                "30",
                "--scale",
                str(scale),
                "--device",
                device,
            ],
            root,
        )
    missing_masks = missing_mask_stems(frames, masks_raw)
    if missing_masks:
        raise SystemExit(
            f"field {field}: missing {len(missing_masks)} masks after STARLINC"
        )
    return masks_raw


def _build_target_mask(
    python: str,
    root: str,
    settings: dict,
    frames: str,
    masks_raw: str,
    device: str,
    scale: float,
) -> None:
    target_command = [
        python,
        *script("make_target_mask"),
        "--frames-dir",
        frames,
        "--target",
        os.path.join(frames, settings["target"]),
        "--out-dir",
        masks_raw,
        "--scale",
        str(scale),
        "--threshold",
        str(settings["mask_threshold"]),
        "--neighbors",
        "4",
        "--starlinc-dir",
        "STARLINC",
        "--device",
        device,
    ]
    if settings["line_complete"]:
        target_command.append("--line-complete")
    run(target_command, root)


def _prepare_masks(
    python: str,
    root: str,
    field: str,
    settings: dict,
    data: str,
    field_out: str,
    device: str,
    skip_masks: bool,
) -> tuple[str, str]:
    frames = os.path.join(data, "frames")
    scale = float(settings["scale"])
    masks_raw = _ensure_starlinc_masks(
        python,
        root,
        field,
        settings,
        data,
        device,
        skip_masks,
    )
    _build_target_mask(
        python,
        root,
        settings,
        frames,
        masks_raw,
        device,
        scale,
    )
    masks_final = os.path.join(data, "masks_final")
    validation_path = os.path.join(field_out, "mask_validation.json")
    run(
        [
            python,
            *script("validate_masks"),
            "--frames-dir",
            frames,
            "--masks-dir",
            masks_raw,
            "--out-dir",
            masks_final,
            "--target",
            settings["target"],
            "--fallback",
            "hough",
            "--failures-dir",
            os.path.join(field_out, "failures"),
            "--manifest-out",
            validation_path,
        ],
        root,
    )
    return masks_final, validation_path


def _run_field(
    python: str,
    root: str,
    field: str,
    settings: dict,
    out: str,
    device: str,
    download: bool,
    skip_masks: bool,
    max_donors: int,
) -> dict | None:
    data = os.path.join(root, "data", f"ztf_trail_{field}")
    frames = os.path.join(data, "frames")
    field_out = os.path.join(out, f"field_{field}")
    os.makedirs(field_out, exist_ok=True)
    if download:
        run(_download_command(python, data, field, settings), root)
    frame_paths = glob.glob(os.path.join(frames, "*.fits"))
    if len(frame_paths) < 2:
        print(
            f"field {field}: fewer than 2 frames, skipping "
            f"(found {len(frame_paths)})"
        )
        return None
    run([python, "normalize_shapes.py", "--frames-dir", frames], root)
    masks_final, validation_path = _prepare_masks(
        python,
        root,
        field,
        settings,
        data,
        field_out,
        device,
        skip_masks,
    )
    validation = read_json(validation_path)
    target_stem = settings["target"].removesuffix(".fits")
    if target_stem in validation["failed_targets"]:
        print(f"field {field}: target mask failed validation")
        return None
    target_path = os.path.join(frames, settings["target"])
    reconstructions = os.path.join(field_out, "reconstruct")
    donor_limit = max_donors or settings["donors"]
    run(
        [
            python,
            *script("reconstruct"),
            "--frames-dir",
            frames,
            "--masks-dir",
            masks_final,
            "--target",
            target_path,
            "--out-dir",
            reconstructions,
            "--max-donors",
            str(donor_limit),
            "--min-donors",
            "3",
            "--target-dilate",
            "6",
        ],
        root,
    )
    return {
        "target": target_path,
        "mask": os.path.join(masks_final, target_stem + ".fits"),
        "frames": frames,
        "masks": masks_final,
        "reconstruction": reconstructions,
        "validation": validation_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--field",
        choices=("all", *FIELDS),
        default="all",
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", default="outputs/final/real")
    parser.add_argument("--max-donors", type=int, default=0)
    parser.add_argument("--skip-masks", action="store_true")
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    python = sys.executable
    out = os.path.abspath(os.path.join(root, args.out_dir))
    os.makedirs(out, exist_ok=True)
    selected = list(FIELDS) if args.field == "all" else [args.field]
    manifest = {"fields": {}}
    for field in selected:
        entry = _run_field(
            python,
            root,
            field,
            FIELDS[field],
            out,
            args.device,
            args.download,
            args.skip_masks,
            args.max_donors,
        )
        if entry is not None:
            manifest["fields"][field] = entry

    with open(
        os.path.join(out, "manifest.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, indent=2)
    if manifest["fields"]:
        run(
            [
                python,
                *script("evaluate_real"),
                "--manifest",
                os.path.join(out, "manifest.json"),
                "--out-dir",
                out,
            ],
            root,
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
