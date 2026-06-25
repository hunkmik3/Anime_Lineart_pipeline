"""
Make HED lineart THIN + SHARP: crush the soft halo to white, keep only dark line cores.
Deterministic & temporally stable. Input/Output = black-on-white grayscale PNGs.

Usage: python sharpen_lines.py <in_dir> <out_dir> [--black 70] [--white 145]
  lower black  -> thinner/sharper (keeps only darkest cores)
  higher white -> lighter overall
"""
import os
import argparse
import numpy as np
import cv2


def levels(g, black, white):
    x = (g.astype(np.float32) - black) / max(1, (white - black))
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--black", type=int, default=70)
    ap.add_argument("--white", type=int, default=145)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith(".png"))
    bad = 0
    for fn in files:
        g = cv2.imread(os.path.join(args.in_dir, fn), cv2.IMREAD_GRAYSCALE)
        if g is None:
            bad += 1
            continue
        cv2.imwrite(os.path.join(args.out_dir, fn), levels(g, args.black, args.white))
    print(f"[done] {len(files)-bad} frames black={args.black} white={args.white} -> {args.out_dir}"
          + (f" ({bad} skipped)" if bad else ""))


if __name__ == "__main__":
    main()
