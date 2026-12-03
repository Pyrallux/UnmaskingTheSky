import csv
import json

import numpy as np

from .align import warp_to_target
from .config import Config
from .fits_io import read_fits, read_mask
from .masks import dilate


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=float)


def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: str, rows: list[dict], fields: list[str]) -> None:
    lines = [
        "| " + " | ".join(fields) + " |",
        "|" + "|".join(["---"] * len(fields)) + "|",
    ]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def summarize_rows(rows: list[dict], fields: list[str]) -> dict:
    summary = {"n_targets": len(rows)}
    for field in fields:
        values = np.asarray(
            [
                float(row[field])
                for row in rows
                if field != "target"
                and field in row
                and np.isfinite(float(row[field]))
            ],
            dtype=float,
        )
        if values.size == 0:
            continue
        summary[field] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
        }
    return summary


def used_donors(diagnostics: dict) -> list[dict]:
    records = []
    for donor in diagnostics.get("donors", []):
        if not donor.get("accepted"):
            continue
        if "used" in donor and not donor["used"]:
            continue
        records.append(donor)
    return records


def fusion_overlays(
    diagnostics: dict,
    shape: tuple[int, int],
    config: Config,
) -> list[tuple[str, np.ndarray]]:
    overlays = []
    donor_paths = diagnostics.get("donor_paths", [])
    donor_mask_paths = diagnostics.get("donor_mask_paths", [])
    for donor in used_donors(diagnostics):
        index = int(donor["index"])
        affine = donor.get("affine")
        if affine is None or index >= len(donor_paths):
            continue
        image, _ = read_fits(donor_paths[index])
        warped = warp_to_target(image, np.asarray(affine), shape)
        warped = warped * float(donor.get("scale", 1.0))
        valid = np.ones(shape, dtype=bool)
        if index < len(donor_mask_paths) and donor_mask_paths[index]:
            mask = read_mask(donor_mask_paths[index])
            mask = dilate(mask, config.donor_dilate)
            valid = (
                warp_to_target(
                    (~mask).astype(np.float32),
                    np.asarray(affine),
                    shape,
                    nearest=True,
                )
                > 0.5
            )
        overlays.append((f"donor {index}", np.where(valid, warped, np.nan)))
    return overlays
