"""
Extract clean THIN+SHARP anime lineart with AnylineDetector (MTEED) from controlnet_aux.
Best quality: clean continuous thin lines, no dither (unlike LineartAnime), no blobs (unlike HED).

Usage: python extract_lineart_anyline.py <in_folder> <out_folder> [--res 1536]
Output = black-on-white grayscale PNG.
"""
import os
import sys
import time
import argparse
import numpy as np
import cv2
import torch
from controlnet_aux import AnylineDetector

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_folder")
    ap.add_argument("out_folder")
    ap.add_argument("--res", type=int, default=1536)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_folder, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}  res={args.res}")
    det = AnylineDetector.from_pretrained(
        "TheMistoAI/MistoLine", filename="MTEED.pth", subfolder="Anyline").to(device)
    print("[model] Anyline (MTEED) loaded")

    files = sorted(f for f in os.listdir(args.in_folder) if f.lower().endswith(IMG_EXT))
    if args.skip_existing:
        have = set(os.listdir(args.out_folder))
        files = [f for f in files if os.path.splitext(f)[0] + ".png" not in have]
    print(f"[input] {len(files)} frames")

    t0 = time.time()
    for i, name in enumerate(files, 1):
        bgr = cv2.imread(os.path.join(args.in_folder, name), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  [skip] unreadable {name}")
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = det(rgb, detect_resolution=args.res)
        a = np.asarray(out)
        if a.ndim == 3:
            a = a[:, :, 0]
        line = 255 - a.astype(np.uint8)            # white-on-black -> black-on-white
        if line.shape[:2] != (h, w):
            line = cv2.resize(line, (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.out_folder, os.path.splitext(name)[0] + ".png"), line)
        if i % 25 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")
    print(f"[done] {len(files)} frames in {time.time()-t0:.1f}s -> {args.out_folder}")


if __name__ == "__main__":
    main()
