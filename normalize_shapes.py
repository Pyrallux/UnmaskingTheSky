import argparse
import glob
import os

import numpy as np
from astropy.io import fits


def normalize(frames_dir: str, pattern: str = "*.fits") -> None:
    frames = sorted(glob.glob(os.path.join(frames_dir, pattern)))
    if not frames:
        raise SystemExit(f"no frames matching {pattern!r} in {frames_dir}")
    max_height = 0
    max_width = 0
    for path in frames:
        with fits.open(path, memmap=False) as hdu_list:
            height, width = hdu_list[0].data.shape
        max_height = max(max_height, height)
        max_width = max(max_width, width)

    print(f"Padding all frames to {max_height}x{max_width} float32")
    for path in frames:
        with fits.open(path, memmap=False) as hdu_list:
            data = np.asarray(hdu_list[0].data, dtype=np.float32)
            header = hdu_list[0].header.copy()
        height, width = data.shape
        if height < max_height or width < max_width:
            finite = data[np.isfinite(data)]
            sky = float(np.median(finite)) if finite.size else 0.0
            data = np.pad(
                data,
                ((0, max_height - height), (0, max_width - width)),
                mode="constant",
                constant_values=np.float32(sky),
            )
            fits.writeto(path, data, header, overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", default="data/ztf_20190529/frames")
    parser.add_argument("--pattern", default="*.fits")
    args = parser.parse_args()
    normalize(args.frames_dir, args.pattern)


if __name__ == "__main__":
    main()
