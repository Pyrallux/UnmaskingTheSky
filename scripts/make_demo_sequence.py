#!/usr/bin/env python3
"""Generate a small offline FITS sequence for demos and tests (no network)."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmasking.synthetic import make_demo_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/demo", help="output directory")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--stars", type=int, default=220)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    manifest = make_demo_sequence(
        args.out,
        n_frames=args.frames,
        size=args.size,
        seed=args.seed,
        n_stars=args.stars,
    )
    print(f"wrote {manifest['n_frames']} frames to {os.path.join(args.out, 'frames')}")
    print(f"empty donor masks in {os.path.join(args.out, 'masks')}")


if __name__ == "__main__":
    main()
