import argparse
import fnmatch
import glob
import json
import os
from dataclasses import asdict, dataclass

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


@dataclass
class FrameValidation:
    record: dict
    stem: str
    failure: dict | None
    fallback_event: dict | None


def _matches(path: str, patterns: list[str]) -> bool:
    name = os.path.basename(path)
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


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
        "check": asdict(choice.check),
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
            asdict(choice.fallback_check)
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
        "starlinc": asdict(raw_check),
        "hough": asdict(choice.check),
    }


def _load_frame(path: str, args) -> tuple[str, np.ndarray, np.ndarray]:
    stem = frame_stem(path)
    image, _ = read_fits(path)
    mask_path = os.path.join(args.masks_dir, stem + ".fits")
    if not os.path.exists(mask_path):
        raise SystemExit(f"missing mask for {path}")
    return stem, image, read_mask(mask_path)


def _build_choice(
    raw_mask: np.ndarray,
    image: np.ndarray,
    args,
    config: Config,
) -> MaskChoice:
    return choose_trail_mask(
        raw_mask,
        image,
        config,
        allow_hough=args.fallback == "hough",
        hough_threshold=args.hough_threshold,
        hough_max_gap=args.hough_max_gap,
    )


def _write_final_mask(args, stem: str, choice: MaskChoice) -> str:
    output = os.path.join(args.out_dir, stem + ".fits")
    write_mask(output, choice.mask)
    return output


def _write_target_masks(
    args,
    stem: str,
    raw_mask: np.ndarray,
    choice: MaskChoice,
) -> tuple[str, str]:
    target_dir = os.path.join(args.out_dir, "target_masks")
    os.makedirs(target_dir, exist_ok=True)
    raw_target = os.path.join(target_dir, stem + "_starlinc.fits")
    final_target = os.path.join(target_dir, stem + "_final.fits")
    write_mask(raw_target, raw_mask)
    write_mask(final_target, choice.mask)
    return raw_target, final_target


def _write_success_overlay(
    args,
    stem: str,
    image: np.ndarray,
    raw_mask: np.ndarray,
) -> None:
    if not args.success_dir:
        return
    save_mask_overlay(
        image,
        raw_mask,
        os.path.join(args.success_dir, stem + "_starlinc.png"),
        "STARLINC mask accepted",
    )


def _build_record(
    path: str,
    output: str,
    is_target: bool,
    accepted: bool,
    choice: MaskChoice,
    raw_sources: dict[str, str],
    stem: str,
) -> dict:
    source = choice.source
    raw_source = raw_sources.get(stem, "")
    if source == "starlinc" and raw_source:
        source = raw_source
    return {
        "frame": path,
        "mask": output,
        "target": is_target,
        "accepted": accepted,
        "source": source,
        "raw_source": raw_source,
        "check": asdict(choice.check),
    }


def _record_target_outputs(
    args,
    stem: str,
    raw_mask: np.ndarray,
    choice: MaskChoice,
    image: np.ndarray,
    accepted: bool,
    record: dict,
) -> None:
    raw_target, final_target = _write_target_masks(
        args,
        stem,
        raw_mask,
        choice,
    )
    record["starlinc_mask"] = raw_target
    record["final_mask"] = final_target
    if accepted and choice.source != "hough_fallback":
        _write_success_overlay(args, stem, image, raw_mask)


def _fallback_event_for_target(
    is_target: bool,
    path: str,
    stem: str,
    image: np.ndarray,
    raw_mask: np.ndarray,
    choice: MaskChoice,
    config: Config,
    failures_dir: str,
) -> dict | None:
    if not is_target or choice.source != "hough_fallback":
        return None
    return _fallback_event(
        path,
        stem,
        image,
        raw_mask,
        choice,
        config,
        failures_dir,
    )


def _attach_validation_details(
    record: dict,
    truth: dict | None,
    choice: MaskChoice,
) -> None:
    if truth is not None:
        record["truth"] = truth
    if choice.fallback_check is not None:
        record["fallback"] = asdict(choice.fallback_check)


def _failure_for_target(
    is_target: bool,
    accepted: bool,
    path: str,
    stem: str,
    image: np.ndarray,
    raw_mask: np.ndarray,
    choice: MaskChoice,
    truth: dict | None,
    truth_ok: bool,
    args,
    failures_dir: str,
) -> dict | None:
    if not is_target or accepted:
        return None
    return _target_failure(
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


def _process_frame(
    path: str,
    args,
    config: Config,
    failures_dir: str,
    raw_sources: dict[str, str],
) -> FrameValidation:
    stem, image, raw_mask = _load_frame(path, args)
    is_target = _matches(path, args.target)
    choice = _build_choice(raw_mask, image, args, config)
    truth = _truth_check(choice, stem, args) if is_target else None
    truth_ok = truth is None or truth["recall"] >= args.min_truth_recall
    accepted = (choice.check.ok and truth_ok) or not is_target
    output = _write_final_mask(args, stem, choice)
    record = _build_record(
        path,
        output,
        is_target,
        accepted,
        choice,
        raw_sources,
        stem,
    )
    if is_target:
        _record_target_outputs(
            args,
            stem,
            raw_mask,
            choice,
            image,
            accepted,
            record,
        )
    fallback_event = _fallback_event_for_target(
        is_target,
        path,
        stem,
        image,
        raw_mask,
        choice,
        config,
        failures_dir,
    )
    _attach_validation_details(record, truth, choice)
    failure = _failure_for_target(
        is_target,
        accepted,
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
    return FrameValidation(record, stem, failure, fallback_event)


def _parse_args():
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
    return parser.parse_args()


def _load_target_patterns(args) -> None:
    if not args.target_manifest:
        return
    with open(args.target_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    args.target.extend(
        frame["stem"] + ".fits" for frame in manifest.get("targets", [])
    )


def _load_raw_sources(masks_dir: str) -> dict[str, str]:
    raw_sources = {}
    raw_manifest = os.path.join(masks_dir, "mask_manifest.json")
    if not os.path.exists(raw_manifest):
        return raw_sources
    with open(raw_manifest, encoding="utf-8") as handle:
        for entry in json.load(handle).get("frames", []):
            raw_sources[frame_stem(entry["frame"])] = entry.get("source", "")
    return raw_sources


def _validate_all(
    paths: list[str],
    args,
    config: Config,
    failures_dir: str,
    raw_sources: dict[str, str],
) -> tuple[list[dict], list[str], list[str], list[dict], list[dict]]:
    records = []
    accepted_targets = []
    failed_targets = []
    failures = []
    fallback_events = []
    for path in paths:
        result = _process_frame(
            path,
            args,
            config,
            failures_dir,
            raw_sources,
        )
        records.append(result.record)
        if result.record["target"] and result.record["accepted"]:
            accepted_targets.append(result.stem)
        if result.failure is not None:
            failed_targets.append(result.stem)
            failures.append(result.failure)
        if result.fallback_event is not None:
            fallback_events.append(result.fallback_event)
    return records, accepted_targets, failed_targets, failures, fallback_events


def _write_manifest(
    args,
    records: list[dict],
    accepted_targets: list[str],
    failed_targets: list[str],
    failures: list[dict],
    fallback_events: list[dict],
) -> None:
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


def main() -> None:
    args = _parse_args()
    _load_target_patterns(args)
    paths = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not paths:
        raise SystemExit(f"no frames matching {args.pattern!r}")
    if args.target and not any(_matches(path, args.target) for path in paths):
        raise SystemExit("no frame matched a --target pattern")
    failures_dir = args.failures_dir or os.path.join(args.out_dir, "failures")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(failures_dir, exist_ok=True)
    config = Config()
    raw_sources = _load_raw_sources(args.masks_dir)
    results = _validate_all(
        paths,
        args,
        config,
        failures_dir,
        raw_sources,
    )
    _write_manifest(args, *results)


if __name__ == "__main__":
    main()
