"""Resume HED extraction: process only frames in <frames_dir> that are missing in <hed_dir>."""
import os
import sys
import time
import argparse
import numpy as np
import cv2
import torch
from controlnet_aux import HEDdetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("hed_dir")
    ap.add_argument("--res", type=int, default=1920)
    args = ap.parse_args()
    os.makedirs(args.hed_dir, exist_ok=True)

    have = set(os.listdir(args.hed_dir))
    todo = [f for f in sorted(os.listdir(args.frames_dir))
            if f.endswith(".png") and f not in have]
    print(f"[resume] {len(todo)} missing frames to process")
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = HEDdetector.from_pretrained("lllyasviel/Annotators").to(device)
    t0 = time.time()
    for i, fn in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(args.frames_dir, fn), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = det(rgb, detect_resolution=args.res, image_resolution=args.res,
                  safe=False, scribble=False, output_type="np")
        line = 255 - (out[:, :, 0] if out.ndim == 3 else out).astype(np.uint8)
        if line.shape[:2] != (h, w):
            line = cv2.resize(line, (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.hed_dir, fn), line)
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")
    print(f"[done] {len(todo)} frames in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
