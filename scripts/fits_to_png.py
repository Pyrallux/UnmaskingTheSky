#!/usr/bin/env python3
"""Render a FITS frame or trail mask to PNG with an astronomy-friendly stretch.

Examples:
    python scripts/fits_to_png.py data/ztf/frames/ztf_20190529405336.fits
    python scripts/fits_to_png.py data/ztf/frames/ --out outputs/preview --stretch asinh
    python scripts/fits_to_png.py frame.fits --mask mask.fits --out damaged_with_mask.png
    python scripts/fits_to_png.py mask.fits --binary --out mask.png
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.fits_io import frame_stem, read_fits, read_mask


def stretch_limits(data: np.ndarray, stretch: str, percentiles: tuple[float, float]):
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0, 1.0
    if stretch == "zscale":
        from astropy.visualization import ZScaleInterval

        return ZScaleInterval().get_limits(finite)
    lo, hi = np.percentile(finite, percentiles)
    if lo == hi:
        hi = lo + 1.0
    return float(lo), float(hi)


def render(
    image: np.ndarray,
    output: str,
    stretch: str,
    percentiles: tuple[float, float],
    cmap: str,
    mask: np.ndarray | None,
    binary: bool,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if binary:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = stretch_limits(image, stretch, percentiles)

    if stretch == "asinh" and not binary:
        from astropy.visualization import AsinhStretch, ImageNormalize

        norm = ImageNormalize(image, vmin=vmin, vmax=vmax, stretch=AsinhStretch(a=0.1))
    elif stretch == "log" and not binary:
        from astropy.visualization import ImageNormalize, LogStretch

        norm = ImageNormalize(image, vmin=vmin, vmax=vmax, stretch=LogStretch())
    else:
        norm = None

    height, width = image.shape
    figsize = (8.0, max(4.0, 8.0 * height / width))
    fig, axis = plt.subplots(figsize=figsize, dpi=dpi)
    axis.imshow(
        image,
        cmap="gray" if binary else cmap,
        vmin=None if norm is not None else vmin,
        vmax=None if norm is not None else vmax,
        norm=norm,
        origin="lower",
        interpolation="nearest",
    )
    if mask is not None:
        overlay = np.ma.masked_where(~mask, mask.astype(float))
        axis.imshow(
            overlay,
            cmap="autumn",
            vmin=0,
            vmax=1,
            alpha=0.55,
            origin="lower",
            interpolation="nearest",
        )
    axis.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(output, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def output_path(input_path: str, out: str | None, single: bool) -> str:
    stem = frame_stem(input_path)
    if out is None:
        return os.path.join("outputs", "fits_preview", stem + ".png")
    if single and out.lower().endswith(".png"):
        return out
    return os.path.join(out, stem + ".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="FITS file or directory")
    parser.add_argument(
        "--out", default=None, help="PNG file (single input) or output directory"
    )
    parser.add_argument("--pattern", default="*.fits")
    parser.add_argument("--hdu", type=int, default=0)
    parser.add_argument(
        "--stretch",
        choices=("percentile", "zscale", "asinh", "log", "linear"),
        default="percentile",
    )
    parser.add_argument(
        "--percentiles",
        nargs=2,
        type=float,
        default=(0.5, 99.5),
        metavar=("LOW", "HIGH"),
        help="percentiles for the percentile stretch",
    )
    parser.add_argument("--cmap", default="gray")
    parser.add_argument(
        "--mask", default=None, help="optional mask FITS/PNG to overlay in red"
    )
    parser.add_argument(
        "--binary", action="store_true", help="render a 0/1 mask as black/white"
    )
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    if os.path.isdir(args.input):
        paths = sorted(glob.glob(os.path.join(args.input, args.pattern)))
    else:
        paths = [args.input]
    if not paths:
        raise SystemExit(f"no FITS files found in {args.input}")
    single = not os.path.isdir(args.input)

    mask = read_mask(args.mask) if args.mask else None
    for path in paths:
        image, _ = read_fits(path, args.hdu)
        if image.ndim != 2:
            raise SystemExit(f"{path}: expected a 2D image, got shape {image.shape}")
        if mask is not None and mask.shape != image.shape:
            raise SystemExit(f"mask shape {mask.shape} != image shape {image.shape}")
        output = output_path(path, args.out, single)
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        render(
            image,
            output,
            args.stretch,
            tuple(args.percentiles),
            args.cmap,
            mask,
            args.binary,
            args.dpi,
        )
        print(f"{path} -> {output}")


if __name__ == "__main__":
    main()
