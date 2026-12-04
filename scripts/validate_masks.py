import argparse
import fnmatch
import glob
import json
import os

import numpy as np

from unmasking.config import Config
from unmasking.fits_io import frame_stem, read_fits, read_mask, write_mask
from unmasking.masks import (
    MaskChoice,
    check_trail_mask,
    choose_trail_mask,
    truth_overlap,
)
from unmasking.plots import save_mask_overlay


def _matches(path: str, patterns: list[str]) -> bool:
    name = os.path.basename(path)
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _check_record(check) -> dict:
    return {
        "ok": check.ok,
        "reason": check.reason,
        "pixels": check.pixels,
        "components": check.components,
        "length": check.length,
        "coverage": check.coverage,
        "max_gap": check.max_gap,
        "band_fraction": check.band_fraction,
    }


def _truth_check(choice, stem: str, args) -> dict | None:
    if not args.truth_dir:
        return None
    truth_path = os.path.join(args.truth_dir, stem + ".fits")
    if not os.path.exists(truth_path):
        return None
    return truth_overlap(choice.mask, read_mask(truth_path))


def _target_failure(
    path: str,
    stem: str,
    image: np.ndarray,
    raw_mask: np.ndarray,
    choice: MaskChoice,
    truth: dict | None,
    truth_ok: bool,
    args,
    failures_dir: str,
) -> dict:
    reason = choice.check.reason
    if truth is not None and not truth_ok:
        reason = (
            f"truth coverage {truth['recall']:.3f} < "
            f"{args.min_truth_recall:.3f}"
        )
    failure = {
        "frame": path,
        "stem": stem,
        "reason": reason,
        "check": _check_record(choice.check),
    }
    if truth is not None:
        failure["truth"] = truth
    save_mask_overlay(
        image,
        raw_mask,
        os.path.join(failures_dir, stem + "_starlinc.png"),
        f"mask rejected: {reason}",
    )
    if choice.fallback_mask is not None:
        failure["fallback"] = (
            _check_record(choice.fallback_check)
            if choice.fallback_check is not None
            else None
        )
        save_mask_overlay(
            image,
            choice.fallback_mask,
            os.path.join(failures_dir, stem + "_hough.png"),
            "Hough fallback failed",
        )
    return failure


def _fallback_event(
    path: str,
    stem: str,
    image: np.ndarray,
    raw_mask: np.ndarray,
    choice: MaskChoice,
    config: Config,
    failures_dir: str,
) -> dict:
    raw_check = check_trail_mask(raw_mask, config)
    save_mask_overlay(
        image,
        raw_mask,
        os.path.join(failures_dir, stem + "_starlinc.png"),
        f"STARLINC rejected: {raw_check.reason}; Hough fallback accepted",
    )
    return {
        "frame": path,
        "stem": stem,
        "starlinc_reason": raw_check.reason,
        "starlinc": _check_record(raw_check),
        "hough": _check_record(choice.check),
    }


def _process_frame(
    path: str,
    args,
    config: Config,
    failures_dir: str,
    raw_sources: dict[str, str],
) -> tuple[dict, str, dict | None, dict | None]:
    stem = frame_stem(path)
    image, _ = read_fits(path)
    mask_path = os.path.join(args.masks_dir, stem + ".fits")
    if not os.path.exists(mask_path):
        raise SystemExit(f"missing mask for {path}")
    raw_mask = read_mask(mask_path)
    is_target = _matches(path, args.target)
    choice: MaskChoice = choose_trail_mask(
        raw_mask,
        image,
        config,
        allow_hough=args.fallback == "hough",
        hough_threshold=args.hough_threshold,
        hough_max_gap=args.hough_max_gap,
    )
    truth = _truth_check(choice, stem, args) if is_target else None
    truth_ok = truth is None or truth["recall"] >= args.min_truth_recall
    accepted = (choice.check.ok and truth_ok) or not is_target
    output = os.path.join(args.out_dir, stem + ".fits")
    write_mask(output, choice.mask)
    source = choice.source
    raw_source = raw_sources.get(stem, "")
    if source == "starlinc" and raw_source:
        source = raw_source
    record = {
        "frame": path,
        "mask": output,
        "target": is_target,
        "accepted": accepted,
        "source": source,
        "raw_source": raw_source,
        "check": _check_record(choice.check),
    }
    if is_target:
        target_dir = os.path.join(args.out_dir, "target_masks")
        os.makedirs(target_dir, exist_ok=True)
        raw_target = os.path.join(target_dir, stem + "_starlinc.fits")
        final_target = os.path.join(target_dir, stem + "_final.fits")
        write_mask(raw_target, raw_mask)
        write_mask(final_target, choice.mask)
        record["starlinc_mask"] = raw_target
        record["final_mask"] = final_target
        if accepted and args.success_dir and choice.source != "hough_fallback":
            save_mask_overlay(
                image,
                raw_mask,
                os.path.join(args.success_dir, stem + "_starlinc.png"),
                "STARLINC mask accepted",
            )
    fallback_event = None
    if is_target and choice.source == "hough_fallback":
        fallback_event = _fallback_event(
            path,
            stem,
            image,
            raw_mask,
            choice,
            config,
            failures_dir,
        )
    if truth is not None:
        record["truth"] = truth
    if choice.fallback_check is not None:
        record["fallback"] = _check_record(choice.fallback_check)
    failure = None
    if is_target and not accepted:
        failure = _target_failure(
            path,
            stem,
            image,
            raw_mask,
            choice,
            truth,
            truth_ok,
            args,
            failures_dir,
        )
    return record, stem, failure, fallback_event


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--target-manifest", default=None)
    parser.add_argument(
        "--fallback", choices=("none", "hough"), default="hough"
    )
    parser.add_argument("--hough-threshold", type=float, default=6.0)
    parser.add_argument("--hough-max-gap", type=int, default=12)
    parser.add_argument("--failures-dir", default=None)
    parser.add_argument("--success-dir", default=None)
    parser.add_argument("--manifest-out", default=None)
    parser.add_argument("--truth-dir", default=None)
    parser.add_argument("--min-truth-recall", type=float, default=0.0)
    parser.add_argument("--pattern", default="*.fits")
    args = parser.parse_args()

    if args.target_manifest:
        with open(args.target_manifest, encoding="utf-8") as handle:
            manifest = json.load(handle)
        args.target.extend(
            frame["stem"] + ".fits" for frame in manifest.get("targets", [])
        )
    paths = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not paths:
        raise SystemExit(f"no frames matching {args.pattern!r}")
    if args.target and not any(_matches(path, args.target) for path in paths):
        raise SystemExit("no frame matched a --target pattern")
    failures_dir = args.failures_dir or os.path.join(args.out_dir, "failures")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(failures_dir, exist_ok=True)
    config = Config()
    raw_sources = {}
    raw_manifest = os.path.join(args.masks_dir, "mask_manifest.json")
    if os.path.exists(raw_manifest):
        with open(raw_manifest, encoding="utf-8") as handle:
            for entry in json.load(handle).get("frames", []):
                raw_sources[frame_stem(entry["frame"])] = entry.get(
                    "source",
                    "",
                )
    records = []
    accepted_targets = []
    failed_targets = []
    failures = []
    fallback_events = []
    for path in paths:
        record, stem, failure, fallback_event = _process_frame(
            path,
            args,
            config,
            failures_dir,
            raw_sources,
        )
        records.append(record)
        if record["target"] and record["accepted"]:
            accepted_targets.append(stem)
        if failure is not None:
            failed_targets.append(stem)
            failures.append(failure)
        if fallback_event is not None:
            fallback_events.append(fallback_event)

    manifest = {
        "frames_dir": os.path.abspath(args.frames_dir),
        "masks_dir": os.path.abspath(args.masks_dir),
        "fallback": args.fallback,
        "records": records,
        "accepted_targets": accepted_targets,
        "failed_targets": failed_targets,
        "failures": failures,
        "fallback_events": fallback_events,
    }
    manifest_path = args.manifest_out or os.path.join(
        args.out_dir,
        "mask_validation.json",
    )
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=float)
    print(
        f"validated {len(records)} frames; "
        f"accepted targets {len(accepted_targets)}; "
        f"failed targets {len(failed_targets)}"
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
