"""
Extract anime lineart from a folder of frames using HED (HEDdetector, controlnet_aux).
HED captures the MOST complete lines (incl. tattoos / patterns / shading edges).

Deterministic: fixed weights + fixed resolution for every frame.

Usage:
    python extract_lineart_hed.py <in_folder> <out_folder> [--res 1280] [--safe]

- Input read as RGB (HED expects RGB, NOT BGR).
- Output normalized to BLACK lines on WHITE background (controlnet_aux returns white-on-black, so we invert).
- --safe applies HED's safe_step quantization (slightly cleaner / less banding, marginally less detail).
"""
import os
import sys
import time
import argparse

import numpy as np
import cv2
import torch
from controlnet_aux import HEDdetector

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_images(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)]
    files.sort()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_folder")
    ap.add_argument("out_folder")
    ap.add_argument("--res", type=int, default=1280, help="detect/image resolution (long side)")
    ap.add_argument("--safe", action="store_true", help="apply HED safe_step quantization")
    args = ap.parse_args()

    os.makedirs(args.out_folder, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}  res={args.res}  safe={args.safe}")
    if device == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    det = HEDdetector.from_pretrained("lllyasviel/Annotators").to(device)
    print("[model] HED loaded (lllyasviel/Annotators, ControlNetHED.pth)")

    files = list_images(args.in_folder)
    print(f"[input] {len(files)} frames in {args.in_folder}")

    t0 = time.time()
    for i, name in enumerate(files, 1):
        bgr = cv2.imread(os.path.join(args.in_folder, name), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        out = det(rgb, detect_resolution=args.res, image_resolution=args.res,
                  safe=args.safe, scribble=False, output_type="np")
        # out: HWC3 uint8, WHITE lines on BLACK -> invert to BLACK-on-WHITE, take 1 channel
        gray = out[:, :, 0] if out.ndim == 3 else out
        line = 255 - gray.astype(np.uint8)
        if line.shape[:2] != (h, w):
            line = cv2.resize(line, (w, h), interpolation=cv2.INTER_AREA)

        out_name = os.path.splitext(name)[0] + ".png"
        cv2.imwrite(os.path.join(args.out_folder, out_name), line)
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")

    print(f"[done] {len(files)} frames in {time.time()-t0:.1f}s -> {args.out_folder}")


if __name__ == "__main__":
    main()
