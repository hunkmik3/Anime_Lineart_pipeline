"""
Graphite-pencil tone for WIP/genga look: gray-charcoal lines on slightly cream paper,
with a static (temporally-stable) paper grain.

Input = soft HED black-on-white lineart frames. Output = color (BGR) PNG.

Usage:
    python graphite_tone.py <in_dir> <out_dir> [--gain 0.9] [--grain 3] [--names f1.png,f2.png]
"""
import os
import argparse
import numpy as np
import cv2

# colors in BGR
PAPER = np.array([236, 242, 246], dtype=np.float32)     # warm off-white (RGB ~246,242,236)
GRAPHITE = np.array([62, 56, 52], dtype=np.float32)      # cool dark gray (RGB ~52,56,62)


def make_grain(h, w, amp, seed=12345):
    """one fixed grain field, reused for every frame -> no flicker."""
    rng = np.random.RandomState(seed)
    g = rng.randn(h, w).astype(np.float32) * amp
    g = cv2.GaussianBlur(g, (0, 0), 0.7)
    return g[..., None]


def graphite(hed, gain, grain):
    sig = np.clip((255.0 - hed.astype(np.float32)) / 255.0 * gain, 0, 1)[..., None]
    out = PAPER * (1 - sig) + GRAPHITE * sig            # blend line over paper
    out = out + grain * (1 - sig)                        # grain only on paper, not on lines
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--gain", type=float, default=0.9)
    ap.add_argument("--grain", type=float, default=3.0)
    ap.add_argument("--names", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.names:
        files = [n for n in args.names.split(",") if n]
    else:
        files = sorted(f for f in os.listdir(args.in_dir) if f.endswith(".png"))

    grain = None
    n = 0
    for fn in files:
        hed = cv2.imread(os.path.join(args.in_dir, fn), cv2.IMREAD_GRAYSCALE)
        if hed is None:
            print(f"  [skip] {fn}")
            continue
        if grain is None or grain.shape[:2] != hed.shape[:2]:
            grain = make_grain(hed.shape[0], hed.shape[1], args.grain)
        cv2.imwrite(os.path.join(args.out_dir, fn), graphite(hed, args.gain, grain))
        n += 1
    print(f"[done] {n} graphite frames -> {args.out_dir}")


if __name__ == "__main__":
    main()
