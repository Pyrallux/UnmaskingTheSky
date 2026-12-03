import argparse
import glob
import json
import os
import subprocess
import sys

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
    },
    "834": {
        "ccd": 13,
        "qid": 2,
        "filter": "zr",
        "date": "2020-07-10",
        "ra": 32.0616,
        "dec": 72.4073,
        "target": "ztf_20200710426285.fits",
        "donors": 0,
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
    },
    "420": {
        "ccd": 14,
        "qid": 1,
        "filter": "zg",
        "date": "",
        "ra": 172.45,
        "dec": 0.68,
        "target": "ztf_20191214545683.fits",
        "donors": 30,
        "exposures": (
            "20190628198808,20191030524606,20191117517789,"
            "20191127514687,20191211542731,20191214545683,"
            "20191220545845,20200102523518,20200105488009,"
            "20200116439294,20200125396053,20200128380891,"
            "20200131466134,20200206440208,20200213377755,"
            "20200226312836,20200229334016,20200401354479,"
            "20200402246678,20200416181146,20200424211111,"
            "20200424247361,20200427253958,20200505188171,"
            "20200508168993,20200511168600,20200517170139,"
            "20200524232164,20200527170799,20200605169306"
        ),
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
    ]
    if settings.get("exposures"):
        command.extend(["--exposures", settings["exposures"]])
    else:
        command.extend(["--date", settings["date"]])
    return command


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
    masks_raw = os.path.join(data, "masks_raw")
    masks_final = os.path.join(data, "masks_final")
    existing = os.path.join(data, "masks")
    if not glob.glob(os.path.join(masks_raw, "*.fits")) and glob.glob(
        os.path.join(existing, "*.fits")
    ):
        masks_raw = existing
    if not skip_masks and not glob.glob(os.path.join(masks_raw, "*.fits")):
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
                "--device",
                device,
            ],
            root,
        )
    if not glob.glob(os.path.join(masks_raw, "*.fits")):
        run(
            [
                python,
                *script("make_masks"),
                "--frames-dir",
                frames,
                "--out-dir",
                masks_raw,
                "--backend",
                "hough",
                "--hough-threshold",
                "4",
            ],
            root,
        )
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
    if not glob.glob(os.path.join(frames, "*.fits")):
        print(f"field {field}: no frames, skipping")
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
