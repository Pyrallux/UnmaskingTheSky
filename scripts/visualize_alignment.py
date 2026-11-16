#!/usr/bin/env python3
"""Visualize star-feature alignment and the reconstruction path.

Outputs, in --out-dir:
  01_star_matches.png       feature circles + RANSAC inlier lines (cv.drawMatches style)
  02_alignment_overlay.png  target/donor red-green overlay and difference
  03_reconstruction_path.png damaged -> donor -> warped donor -> repaired -> confidence
  04_star_zoom.png          zoom on a star crossed by the trail

For a self-contained demo, pass --inject-trail with a clean sequence.  For real
ZTF frames, pass --masks-dir and (optionally) --target.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.align import estimate_similarity, warp_to_target
from unmasking.config import Config
from unmasking.fits_io import read_fits
from unmasking.fuse import reconstruct
from unmasking.masks import dilate
from unmasking.metrics import select_crossed_stars
from unmasking.photometry import fit_scale
from unmasking.pipeline import load_sequence
from unmasking.stars import Stars, detect_stars
from unmasking.synthetic import inject_trail, line_through_point


def stretch_u8(
    image: np.ndarray, percentiles: tuple[float, float] = (0.5, 99.5)
) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, percentiles)
    if hi <= lo:
        hi = lo + 1.0
    scaled = (np.nan_to_num(image, nan=lo) - lo) / (hi - lo)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def evenly_spaced(values: list, maximum: int) -> list:
    if maximum <= 0 or len(values) <= maximum:
        return values
    picks = np.linspace(0, len(values) - 1, maximum).round().astype(int)
    return [values[i] for i in dict.fromkeys(picks.tolist())]


def match_panel(
    target_u8: np.ndarray,
    donor_u8: np.ndarray,
    target_stars,
    donor_stars,
    alignment,
    max_matches: int,
) -> np.ndarray:
    if alignment.src_indices is None or alignment.dst_indices is None:
        return np.hstack([target_u8, donor_u8])
    pairs = list(zip(alignment.dst_indices.tolist(), alignment.src_indices.tolist()))
    pairs = evenly_spaced(pairs, max_matches)
    keypoints_target = [cv.KeyPoint(float(x), float(y), 5) for x, y in target_stars.xy]
    keypoints_donor = [cv.KeyPoint(float(x), float(y), 5) for x, y in donor_stars.xy]
    matches = [cv.DMatch(int(dst), int(src), 0.0) for dst, src in pairs]
    drawn = cv.drawMatches(
        target_u8,
        keypoints_target,
        donor_u8,
        keypoints_donor,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 160, 0),
        flags=2,
    )
    if drawn.ndim == 3:
        drawn = cv.cvtColor(drawn, cv.COLOR_BGR2RGB)
    return drawn


def sift_match_panel(
    target: np.ndarray,
    donor: np.ndarray,
    max_matches: int,
) -> tuple[np.ndarray | None, dict]:
    """The course SIFT/FLANN/RANSAC comparison panel."""
    target_u8 = stretch_u8(target)
    donor_u8 = stretch_u8(donor)
    sift = cv.SIFT_create()
    keypoints_target, descriptors_target = sift.detectAndCompute(target_u8, None)
    keypoints_donor, descriptors_donor = sift.detectAndCompute(donor_u8, None)
    if descriptors_target is None or descriptors_donor is None:
        return None, {"error": "no SIFT descriptors"}
    flann = cv.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    knn = flann.knnMatch(descriptors_target, descriptors_donor, k=2)
    good = [match for match, other in knn if match.distance < 0.7 * other.distance]
    if len(good) < 4:
        return None, {"good_matches": len(good), "error": "too few good matches"}
    source = np.float32([keypoints_target[m.queryIdx].pt for m in good]).reshape(
        -1, 1, 2
    )
    destination = np.float32([keypoints_donor[m.trainIdx].pt for m in good]).reshape(
        -1, 1, 2
    )
    affine, inliers = cv.estimateAffinePartial2D(
        source,
        destination,
        method=cv.RANSAC,
        ransacReprojThreshold=3.0,
    )
    if affine is None or inliers is None:
        return None, {"good_matches": len(good), "error": "RANSAC failed"}
    mask = inliers.ravel().astype(bool)
    inlier_matches = [match for match, keep in zip(good, mask) if keep]
    inlier_matches = evenly_spaced(inlier_matches, max_matches)
    drawn = cv.drawMatches(
        target_u8,
        keypoints_target,
        donor_u8,
        keypoints_donor,
        inlier_matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 160, 0),
        flags=2,
    )
    if drawn.ndim == 3:
        drawn = cv.cvtColor(drawn, cv.COLOR_BGR2RGB)
    predicted = source[mask] @ affine[:, :2].T + affine[:, 2]
    residual = float(np.median(np.linalg.norm(predicted - destination[mask], axis=2)))
    return drawn, {
        "keypoints_target": len(keypoints_target),
        "keypoints_donor": len(keypoints_donor),
        "good_matches": len(good),
        "inliers": int(mask.sum()),
        "residual": residual,
    }


def overlay_rgb(target: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """Target in red, warped donor in green; aligned flux is yellow."""
    both = np.concatenate(
        [
            target[np.isfinite(target)].ravel(),
            donor[np.isfinite(donor)].ravel(),
        ]
    )
    lo, hi = np.percentile(both, [0.5, 99.5]) if both.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0

    def scale(image: np.ndarray) -> np.ndarray:
        return np.clip(
            (np.nan_to_num(image, nan=lo) - lo) / (hi - lo) * 255.0, 0, 255
        ).astype(np.uint8)

    return np.dstack(
        [scale(target), scale(donor), np.zeros(target.shape, dtype=np.uint8)]
    )


def crop(
    image: np.ndarray, x: float, y: float, radius: int
) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image.shape
    x0 = max(0, round(x) - radius)
    x1 = min(width, round(x) + radius + 1)
    y0 = max(0, round(y) - radius)
    y1 = min(height, round(y) + radius + 1)
    return image[y0:y1, x0:x1], (x0, y0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--masks-dir", default=None)
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--target", default=None, help="target FITS path")
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument(
        "--clean", default=None, help="optional clean target for residual/zoom"
    )
    parser.add_argument("--out-dir", default="outputs/visualizations")
    parser.add_argument(
        "--donors", type=int, default=3, help="donors shown in match/overlay panels"
    )
    parser.add_argument("--max-matches", type=int, default=30)
    parser.add_argument(
        "--max-donors", type=int, default=0, help="donors used for the repair; 0 = all"
    )
    parser.add_argument("--zoom-radius", type=int, default=36)
    parser.add_argument(
        "--inject-trail", action="store_true", help="inject a synthetic trail (demo)"
    )
    parser.add_argument(
        "--sift", action="store_true", help="also draw a SIFT/FLANN comparison panel"
    )
    parser.add_argument("--trail-peak", type=float, default=15000.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    cfg = Config()
    paths, images, masks = load_sequence(
        args.frames_dir,
        args.masks_dir,
        args.pattern,
        require_masks=bool(args.masks_dir),
    )
    if args.target:
        target_index = next(
            (
                i
                for i, path in enumerate(paths)
                if os.path.abspath(path) == os.path.abspath(args.target)
            ),
            None,
        )
        if target_index is None:
            raise SystemExit(f"target not found in frames-dir: {args.target}")
    else:
        target_index = args.target_index
    if not 0 <= target_index < len(images):
        raise SystemExit(f"target-index {target_index} outside 0..{len(images) - 1}")

    clean = None
    if args.inject_trail:
        clean = images[target_index]
        rng = np.random.default_rng(args.seed)
        stars = detect_stars(clean, cfg)
        if len(stars) == 0:
            raise SystemExit("no stars detected in the injection target")
        # Pick the brightest star that is comfortably inside the frame.
        order = np.argsort(stars.flux)[::-1]
        point = None
        for index in order:
            x, y = stars.xy[index]
            if (
                cfg.star_edge_margin < x < clean.shape[1] - cfg.star_edge_margin
                and cfg.star_edge_margin < y < clean.shape[0] - cfg.star_edge_margin
            ):
                point = (float(x), float(y))
                break
        if point is None:
            raise SystemExit("no suitable star for trail injection")
        angle = float(rng.uniform(0.15, 1.2))
        p0, p1 = line_through_point(clean.shape, point, angle)
        target, target_mask, _ = inject_trail(
            clean, p0, p1, args.trail_peak, psf_sigma=1.1, mask_radius=3.0
        )
        print(
            f"injected trail through star at ({point[0]:.1f}, {point[1]:.1f}), angle {angle:.2f} rad"
        )
    else:
        target = images[target_index]
        target_mask = (
            masks[target_index]
            if args.masks_dir
            else np.zeros(target.shape, dtype=bool)
        )
        if args.clean:
            clean, _ = read_fits(args.clean)

    hole = dilate(target_mask, cfg.target_dilate)
    target_stars = detect_stars(target, cfg, exclude=hole if hole.any() else None)
    target_for_match = target_stars.head(cfg.align_max_stars)
    if len(target_for_match) < 3:
        raise SystemExit("not enough target stars for alignment")

    donor_indices = [i for i in range(len(images)) if i != target_index]
    display_indices = evenly_spaced(donor_indices, args.donors)
    [masks[i] for i in donor_indices]
    [images[i] for i in donor_indices]

    records = []
    for index in display_indices:
        donor = images[index]
        donor_mask = (
            masks[index] if args.masks_dir else np.zeros(donor.shape, dtype=bool)
        )
        donor_stars = detect_stars(
            donor,
            cfg,
            max_stars=cfg.align_max_stars,
            exclude=donor_mask if donor_mask.any() else None,
        )
        alignment = estimate_similarity(donor_stars.xy, target_for_match.xy, cfg)
        warped = None
        scale_value = 1.0
        if alignment.ok:
            warped_raw = warp_to_target(donor, alignment.affine, target.shape)
            valid_base = ~dilate(donor_mask, cfg.donor_dilate)
            warped_valid = (
                warp_to_target(
                    valid_base.astype(np.float32),
                    alignment.affine,
                    target.shape,
                    nearest=True,
                )
                > 0.5
            )
            scale = fit_scale(
                target, warped_raw, target_stars, hole, ~warped_valid, cfg
            )
            if scale.ok:
                scale_value = scale.scale
            warped = warped_raw * scale_value
        records.append(
            {
                "index": index,
                "path": paths[index],
                "alignment": alignment,
                "warped": warped,
                "scale": scale_value,
                "donor_stars": donor_stars,
                "donor_mask": donor_mask,
            }
        )
        print(
            f"donor {index}: inliers={alignment.n_inliers}, residual={alignment.residual:.3f}, "
            f"scale={scale_value:.4f}, ok={alignment.ok}"
        )

    accepted = [record for record in records if record["alignment"].ok]
    if not accepted:
        raise SystemExit("no donor aligned; nothing to visualize")

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Match figure, one row per displayed donor that aligned.
    rows = []
    for record in accepted:
        row = match_panel(
            stretch_u8(target),
            stretch_u8(images[record["index"]]),
            target_for_match,
            record["donor_stars"],
            record["alignment"],
            args.max_matches,
        )
        rows.append((row, record))
    fig, axes = plt.subplots(len(rows), 1, figsize=(16, 4.8 * len(rows)), dpi=args.dpi)
    if len(rows) == 1:
        axes = [axes]
    for axis, (row, record) in zip(axes, rows):
        axis.imshow(row)
        axis.set_title(
            f"target ↔ donor {record['index']}: {record['alignment'].n_inliers} star matches, "
            f"median residual {record['alignment'].residual:.3f} px, scale {record['scale']:.4f}",
            fontsize=11,
        )
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "01_star_matches.png"), bbox_inches="tight")
    plt.close(fig)

    # Optional course-style SIFT/FLANN comparison.
    sift_rows = []
    if args.sift:
        for record in accepted:
            panel, stats = sift_match_panel(
                target, images[record["index"]], args.max_matches
            )
            record["sift"] = stats
            if panel is not None:
                sift_rows.append((panel, record, stats))
        if sift_rows:
            fig, axes = plt.subplots(
                len(sift_rows), 1, figsize=(16, 4.8 * len(sift_rows)), dpi=args.dpi
            )
            if len(sift_rows) == 1:
                axes = [axes]
            for axis, (panel, record, stats) in zip(axes, sift_rows):
                axis.imshow(panel)
                axis.set_title(
                    f"SIFT target ↔ donor {record['index']}: "
                    f"{stats.get('inliers', 0)} RANSAC inliers of {stats.get('good_matches', 0)} good matches",
                    fontsize=11,
                )
                axis.axis("off")
            fig.tight_layout()
            fig.savefig(
                os.path.join(args.out_dir, "00_sift_matches.png"), bbox_inches="tight"
            )
            plt.close(fig)

    # 2. Red-green alignment overlay and difference.
    fig, axes = plt.subplots(
        len(accepted), 2, figsize=(14, 5.0 * len(accepted)), dpi=args.dpi
    )
    if len(accepted) == 1:
        axes = np.array([axes])
    for row, record in enumerate(accepted):
        warped = record["warped"]
        axes[row, 0].imshow(overlay_rgb(target, warped))
        axes[row, 0].set_title(f"target (red) / donor {record['index']} (green)")
        difference = np.where(hole, warped - target, 0.0)
        limit = np.percentile(np.abs(difference[hole]), 99) if hole.any() else 1.0
        if hole.any():
            ys, xs = np.nonzero(hole)
            margin = 20
            y0, y1 = (
                max(0, int(ys.min()) - margin),
                min(hole.shape[0], int(ys.max()) + margin),
            )
            x0, x1 = (
                max(0, int(xs.min()) - margin),
                min(hole.shape[1], int(xs.max()) + margin),
            )
            difference = difference[y0:y1, x0:x1]
        axes[row, 1].imshow(difference, cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[row, 1].set_title("warped donor − target inside the hole")
        for axis in axes[row]:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(
        os.path.join(args.out_dir, "02_alignment_overlay.png"), bbox_inches="tight"
    )
    plt.close(fig)

    # 3. Reconstruction path.
    repair_indices = donor_indices
    if args.max_donors > 0:
        repair_indices = evenly_spaced(repair_indices, args.max_donors)
    result = reconstruct(
        target,
        target_mask,
        [images[i] for i in repair_indices],
        [masks[i] for i in repair_indices] if args.masks_dir else None,
        cfg,
        target_stars=target_stars,
    )
    first = accepted[0]
    panels = [
        (target, "damaged target + hole", "gray", None),
        (images[first["index"]], f"donor {first['index']}", "gray", None),
        (first["warped"], "donor warped to target", "gray", None),
        (result.image, "repaired", "gray", None),
        (result.confidence, "confidence", "viridis", (0, 1)),
    ]
    if clean is not None:
        residual = np.where(result.hole, result.image - clean, 0.0)
        limit = (
            np.percentile(np.abs(residual[result.hole]), 99)
            if result.hole.any()
            else 1.0
        )
        panels.append((residual, "repaired − clean", "coolwarm", (-limit, limit)))
    else:
        panels.append((result.n_donors, "surviving donors", "magma", None))
    lo, hi = np.percentile(target, [0.5, 99.5])
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=args.dpi)
    for axis, (image, title, cmap, limits) in zip(axes.ravel(), panels):
        if limits is not None:
            im = axis.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1])
        elif cmap == "gray":
            im = axis.imshow(image, cmap=cmap, vmin=lo, vmax=hi)
        else:
            im = axis.imshow(image, cmap=cmap)
        axis.set_title(title)
        axis.axis("off")
        fig.colorbar(im, ax=axis, fraction=0.046)
    # Outline the hole on the repaired panel.
    contours, _ = cv.findContours(
        hole.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        if len(contour) > 2:
            axes[1, 0].plot(
                contour[:, 0, 0], contour[:, 0, 1], color="tab:red", linewidth=0.8
            )
    fig.tight_layout()
    fig.savefig(
        os.path.join(args.out_dir, "03_reconstruction_path.png"), bbox_inches="tight"
    )
    plt.close(fig)

    # 4. Zoom on a crossed star.  The trail hides the very stars we want to show,
    # so use the clean target when available, otherwise a clean donor transformed
    # into the target frame.
    if clean is not None:
        zoom_catalog = detect_stars(clean, cfg)
    elif accepted:
        donor_record = accepted[0]
        affine = donor_record["alignment"].affine
        xy = donor_record["donor_stars"].xy @ affine[:, :2].T + affine[:, 2]
        inside = (
            (xy[:, 0] >= 0)
            & (xy[:, 0] < target.shape[1])
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < target.shape[0])
        )
        zoom_catalog = Stars(
            xy[inside, 0],
            xy[inside, 1],
            donor_record["donor_stars"].peak[inside],
            donor_record["donor_stars"].flux[inside],
        )
    else:
        zoom_catalog = target_stars
    crossed = select_crossed_stars(zoom_catalog, target_mask, cfg)
    zoom_saved = False
    if crossed:
        best = max(crossed, key=lambda i: zoom_catalog.flux[i])
        x, y = zoom_catalog.xy[best]
        sky = (
            float(np.median(target[~hole])) if hole.any() else float(np.median(target))
        )
        mask_only = np.where(hole, sky, target)
        crops = []
        if clean is not None:
            crops.append((clean, "clean"))
        crops += [
            (target, "damaged"),
            (mask_only, "mask-only"),
            (result.image, "repaired"),
        ]
        crops.append((result.confidence, "confidence"))
        fig, axes = plt.subplots(
            1, len(crops), figsize=(3.6 * len(crops), 3.8), dpi=args.dpi
        )
        for axis, (image, title) in zip(axes, crops):
            patch, (x0, y0) = crop(image, x, y, args.zoom_radius)
            if title == "confidence":
                axis.imshow(patch, cmap="viridis", vmin=0, vmax=1)
            else:
                axis.imshow(patch, cmap="gray", vmin=lo, vmax=hi)
            axis.add_patch(
                Circle(
                    (x - x0, y - y0),
                    cfg.aperture_radius,
                    fill=False,
                    color="tab:cyan",
                    linewidth=1.0,
                )
            )
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"star at ({x:.1f}, {y:.1f}), detection flux {zoom_catalog.flux[best]:.0f} ADU",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "04_star_zoom.png"), bbox_inches="tight")
        plt.close(fig)
        zoom_saved = True

    summary = {
        "target_index": target_index,
        "target": paths[target_index],
        "injected_trail": args.inject_trail,
        "hole_pixels": int(hole.sum()),
        "filled_fraction": result.coverage,
        "accepted_donors": sum(1 for donor in result.donors if donor.accepted),
        "total_repair_donors": len(result.donors),
        "shown_donors": [
            {
                "index": record["index"],
                "inliers": record["alignment"].n_inliers,
                "matches": record["alignment"].n_matches,
                "residual": record["alignment"].residual,
                "scale": record["scale"],
                "sift": record.get("sift"),
            }
            for record in accepted
        ],
        "zoom_star": None
        if not crossed
        else {"x": float(x), "y": float(y), "index": int(best)},
        "outputs": (
            (["00_sift_matches.png"] if args.sift and sift_rows else [])
            + [
                "01_star_matches.png",
                "02_alignment_overlay.png",
                "03_reconstruction_path.png",
            ]
            + (["04_star_zoom.png"] if zoom_saved else [])
        ),
    }

    with open(
        os.path.join(args.out_dir, "visualization.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, default=float)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
