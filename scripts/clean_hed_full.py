"""
Apply CLEAN post-process to all HED frames (no re-extraction). Produces two styles:
  C1 "bold-AA"  : levels (bold black lines, clean white bg, keep anti-aliasing) + despeckle
  C2 "pure-ink" : hard binarize + despeckle
Outputs: work/ref01/clean_c1/ and work/ref01/clean_c2/
"""
import os
import sys
import time
import numpy as np
import cv2

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
HED_DIR = os.path.join(BASE, r"work\ref01\lineart_hed")
C1 = os.path.join(BASE, r"work\ref01\clean_c1")
C2 = os.path.join(BASE, r"work\ref01\clean_c2")
os.makedirs(C1, exist_ok=True)
os.makedirs(C2, exist_ok=True)


def levels(g, black=60, white=185, gamma=1.0):
    x = (g.astype(np.float32) - black) / max(1, (white - black))
    x = np.clip(x, 0, 1) ** (1.0 / gamma)
    return (x * 255).astype(np.uint8)


def despeckle(g, min_area=6, thr=128):
    mask = (g < thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 1
    return np.where(keep == 1, g, 255).astype(np.uint8)


def c1_bold(hed):
    return despeckle(levels(hed, black=60, white=185), 6, 150)


def c2_ink(hed):
    b = np.where(hed < 165, 0, 255).astype(np.uint8)
    return despeckle(b, 6, 128)


files = sorted(f for f in os.listdir(HED_DIR) if f.endswith(".png"))
t0 = time.time()
for i, fn in enumerate(files, 1):
    hed = cv2.imread(os.path.join(HED_DIR, fn), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(os.path.join(C1, fn), c1_bold(hed))
    cv2.imwrite(os.path.join(C2, fn), c2_ink(hed))
    if i % 25 == 0 or i == len(files):
        print(f"  {i}/{len(files)}")
print(f"[done] {len(files)} frames -> clean_c1 + clean_c2 in {time.time()-t0:.1f}s")
