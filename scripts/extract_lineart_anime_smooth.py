"""
Smooth CLEAN lineart via LineartAnime (generative -> smooth continuous strokes, not sketchy).
Pre-lift shadows in input to kill dark-region dither; boost contrast for bold confident lines.

Usage: python extract_lineart_anime_smooth.py <in_folder> <out_folder>
         [--res 1536] [--gamma 0.6] [--floor 10] [--gain 2.4] [--skip-existing]
Output = black-on-white grayscale PNG.
"""
import os
import time
import argparse
import numpy as np
import cv2
import torch
from controlnet_aux import LineartAnimeDetector

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def lift_shadows(bgr, gamma):
    return (np.power(bgr.astype(np.float32) / 255.0, gamma) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_folder")
    ap.add_argument("out_folder")
    ap.add_argument("--res", type=int, default=1536)
    ap.add_argument("--gamma", type=float, default=0.6, help="input shadow-lift (<1 brightens; kills dither)")
    ap.add_argument("--floor", type=float, default=10.0, help="line-signal noise floor removed before boost")
    ap.add_argument("--gain", type=float, default=2.4, help="line boldness multiplier")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_folder, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device} res={args.res} gamma={args.gamma} gain={args.gain}")
    det = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(device)
    print("[model] LineartAnime loaded")

    files = sorted(f for f in os.listdir(args.in_folder) if f.lower().endswith(IMG_EXT))
    if args.skip_existing:
        have = set(os.listdir(args.out_folder))
        files = [f for f in files if os.path.splitext(f)[0] + ".png" not in have]
    print(f"[input] {len(files)} frames")

    t0 = time.time()
    for i, name in enumerate(files, 1):
        bgr = cv2.imread(os.path.join(args.in_folder, name), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(lift_shadows(bgr, args.gamma), cv2.COLOR_BGR2RGB)
        out = det(rgb, detect_resolution=args.res, image_resolution=args.res, output_type="np")
        g = 255 - out[:, :, 0].astype(np.uint8)
        s = np.clip((255.0 - g.astype(np.float32) - args.floor) * args.gain, 0, 255)
        line = (255 - s).astype(np.uint8)
        if line.shape[:2] != (h, w):
            line = cv2.resize(line, (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.out_folder, os.path.splitext(name)[0] + ".png"), line)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")
    print(f"[done] {len(files)} frames in {time.time()-t0:.1f}s -> {args.out_folder}")


if __name__ == "__main__":
    main()
