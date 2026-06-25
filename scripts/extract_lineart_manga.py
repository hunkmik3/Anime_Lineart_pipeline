"""
Extract anime/manga lineart from a folder of frames using MangaLineExtraction_PyTorch (res_skip / erika.pth).

Deterministic: fixed weights + fixed preprocessing for every frame, so results are consistent
across the whole video (the foundation for temporal consistency before deflicker).

Usage:
    python extract_lineart_manga.py <in_folder> <out_folder> [--weights PATH] [--invert]

Notes:
- Input is read as GRAYSCALE, kept in 0..255 range (NOT normalized) as the model expects.
- Image is padded UP to a multiple of 16 on H and W, then cropped back after inference.
- Output is the raw model lineart, clamped to 0..255 and written as 8-bit PNG.
  MangaLine outputs black lines on white background by default; pass --invert if you want
  white-on-black.
"""
import os
import sys
import argparse
import time

import numpy as np
import cv2
import torch

# import the model definition from the cloned repo
REPO = r"C:\Users\khoat\anime_lineart_pipeline\repos\MangaLineExtraction_PyTorch"
sys.path.insert(0, REPO)
from model_torch import res_skip  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_images(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)]
    files.sort()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_folder")
    ap.add_argument("out_folder")
    ap.add_argument("--weights", default=r"C:\Users\khoat\anime_lineart_pipeline\models\erika.pth")
    ap.add_argument("--invert", action="store_true", help="invert output (white lines on black)")
    args = ap.parse_args()

    os.makedirs(args.out_folder, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")
    if device == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    model = res_skip()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[model] loaded weights from {args.weights}")

    files = list_images(args.in_folder)
    print(f"[input] {len(files)} frames in {args.in_folder}")

    vmin, vmax = 1e9, -1e9
    t0 = time.time()
    with torch.no_grad():
        for i, name in enumerate(files, 1):
            src = cv2.imread(os.path.join(args.in_folder, name), cv2.IMREAD_GRAYSCALE)
            h, w = src.shape
            rows = int(np.ceil(h / 16)) * 16
            cols = int(np.ceil(w / 16)) * 16

            patch = np.ones((1, 1, rows, cols), dtype="float32")
            patch[0, 0, :h, :w] = src

            tensor = torch.from_numpy(patch).to(device)
            y = model(tensor)

            yc = y.cpu().numpy()[0, 0, :h, :w]
            vmin, vmax = min(vmin, float(yc.min())), max(vmax, float(yc.max()))
            yc = np.clip(yc, 0, 255).astype("uint8")
            if args.invert:
                yc = 255 - yc

            out_name = os.path.splitext(name)[0] + ".png"
            cv2.imwrite(os.path.join(args.out_folder, out_name), yc)
            if i % 10 == 0 or i == len(files):
                print(f"  {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")

    dt = time.time() - t0
    print(f"[done] {len(files)} frames in {dt:.1f}s -> {args.out_folder}")
    print(f"[raw output value range across all frames] min={vmin:.1f} max={vmax:.1f}")


if __name__ == "__main__":
    main()
