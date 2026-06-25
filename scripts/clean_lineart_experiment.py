"""
Tune LineartAnime toward a CLEAN inked-manga style (uniform confident black lines, white bg,
tattoo kept as clean linework). Tests resolution + despeckle + levels(clean bg) + binarize.

Output: work/ref01/clean_experiment/<variant>.png + montage.png
All black-on-white.
"""
import os
import numpy as np
import cv2
import torch
from controlnet_aux import LineartAnimeDetector

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
FRAME = os.path.join(BASE, r"work\ref01\frames_orig\f00072.png")
OUT = os.path.join(BASE, r"work\ref01\clean_experiment")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

bgr = cv2.imread(FRAME, cv2.IMREAD_COLOR)
H, W = bgr.shape[:2]
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

det = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
print("[model] LineartAnime loaded")


def run_la(res):
    out = det(rgb, detect_resolution=res, image_resolution=res, output_type="np")
    g = 255 - out[:, :, 0].astype(np.uint8)        # black-on-white
    if g.shape[:2] != (H, W):
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    return g


def despeckle(g, min_area=8):
    """remove tiny isolated dark blobs (the dark-region dither dots)."""
    mask = (g < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 1
    out = np.full_like(g, 255)
    out[keep == 1] = g[keep == 1]
    return out


def levels(g, black=30, white=205, gamma=1.0):
    """clean the background haze: faint gray -> white, keep dark lines."""
    x = g.astype(np.float32)
    x = (x - black) / max(1, (white - black))
    x = np.clip(x, 0, 1) ** (1.0 / gamma)
    return (x * 255).astype(np.uint8)


def binarize(g, t=140):
    return np.where(g < t, 0, 255).astype(np.uint8)


variants = {}
print("[run] LineartAnime @1280 / @1536")
la1280 = run_la(1280)
la1536 = run_la(1536)

variants["A_LA1280_raw"] = la1280
variants["B_LA1536_raw"] = la1536
variants["C_LA1536_despeckle+levels"] = levels(despeckle(la1536, 8), 30, 205)
variants["D_LA1536_despeckle+levels+binarize"] = binarize(levels(despeckle(la1536, 8), 30, 205), 150)
variants["E_LA1536_despeckle12+levels(strong)"] = levels(despeckle(la1536, 12), 40, 190)

for k, v in variants.items():
    cv2.imwrite(os.path.join(OUT, k + ".png"), v)

# montage
panels = [("ORIGINAL", bgr)] + [(k, cv2.cvtColor(variants[k], cv2.COLOR_GRAY2BGR)) for k in variants]
TH = 640
cells = []
for label, img in panels:
    h, w = img.shape[:2]
    nw = int(w * TH / h)
    cell = cv2.resize(img, (nw, TH))
    cv2.rectangle(cell, (0, 0), (nw - 1, 30), (40, 40, 40), -1)
    cv2.putText(cell, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cells.append(cell); cells.append(np.full((TH, 3, 3), 128, np.uint8))
strip = np.hstack(cells[:-1])
cv2.imwrite(os.path.join(OUT, "montage.png"), strip)
print(f"[done] -> {OUT}  ({strip.shape[1]}x{strip.shape[0]})")
