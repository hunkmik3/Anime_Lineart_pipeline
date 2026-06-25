"""
Apply a line-weight adjustment to a folder of (raw HED) black-on-white lineart frames.
weight<1 = lighter; gamma>1 = thinner halo; thin = white-dilate to shrink dark lines.

Usage: python apply_lineweight.py <in_dir> <out_dir> --weight 0.7 [--gamma 1.0] [--thin 0]
"""
import os
import sys
import argparse
import numpy as np
import cv2


def adjust(img, weight=1.0, gamma=1.0, thin=0):
    sig = (255.0 - img.astype(np.float32))
    if gamma != 1.0:
        sig = 255.0 * (np.clip(sig / 255.0, 0, 1) ** gamma)
    sig = sig * weight
    out = (255.0 - np.clip(sig, 0, 255)).astype(np.uint8)
    if thin:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin))
        out = cv2.dilate(out, k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--weight", type=float, default=0.7)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--thin", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith(".png"))
    bad = 0
    for fn in files:
        img = cv2.imread(os.path.join(args.in_dir, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  [skip] unreadable: {fn}")
            bad += 1
            continue
        cv2.imwrite(os.path.join(args.out_dir, fn), adjust(img, args.weight, args.gamma, args.thin))
    if bad:
        print(f"  [warn] {bad} unreadable frames skipped")
    print(f"[done] {len(files)} frames weight={args.weight} gamma={args.gamma} thin={args.thin} -> {args.out_dir}")


if __name__ == "__main__":
    main()
