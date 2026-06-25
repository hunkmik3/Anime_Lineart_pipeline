"""
LineartAnime -> CLEAN BOLD inked-manga lineart (v2).
Lines from LineartAnime are faint/gray; dark flat regions get dither dots.
Fix: median(kill isolated dither dots) + contrast boost(make lines bold black) + despeckle.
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

out = det(rgb, detect_resolution=1536, image_resolution=1536, output_type="np")
g = 255 - out[:, :, 0].astype(np.uint8)
g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)

# ---- stats ----
sig = 255 - g.astype(np.float32)   # line signal: 0=bg, high=line
print("[raw g] min/med/max:", int(g.min()), int(np.median(g)), int(g.max()))
for p in (50, 80, 90, 95, 99, 99.9):
    print(f"  signal pct {p}: {np.percentile(sig, p):.0f}")


def bolden(g, floor=18, gain=3.2, med=3, despeckle_area=10):
    s = 255.0 - g.astype(np.float32)
    if med:
        s = cv2.medianBlur(s.astype(np.uint8), med).astype(np.float32)  # kill dither dots
    s = np.clip((s - floor) * gain, 0, 255)                            # boost faint lines -> bold
    res = (255 - s).astype(np.uint8)
    if despeckle_area:
        mask = (res < 180).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= despeckle_area:
                keep[labels == i] = 1
        res = np.where(keep == 1, res, 255).astype(np.uint8)
    return res


variants = {
    "F_bold_g3.2": bolden(g, floor=18, gain=3.2, med=3, despeckle_area=10),
    "G_bold_g2.4_soft": bolden(g, floor=12, gain=2.4, med=3, despeckle_area=8),
    "H_bold_g4_binary": np.where(bolden(g, 18, 3.2, 3, 10) < 150, 0, 255).astype(np.uint8),
    "I_bold_nomed": bolden(g, floor=18, gain=3.2, med=0, despeckle_area=10),
}
for k, v in variants.items():
    cv2.imwrite(os.path.join(OUT, k + ".png"), v)

panels = [("ORIGINAL", bgr)] + [(k, cv2.cvtColor(variants[k], cv2.COLOR_GRAY2BGR)) for k in variants]
TH = 720
cells = []
for label, img in panels:
    h, w = img.shape[:2]
    nw = int(w * TH / h)
    cell = cv2.resize(img, (nw, TH))
    cv2.rectangle(cell, (0, 0), (nw - 1, 30), (40, 40, 40), -1)
    cv2.putText(cell, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cells.append(cell); cells.append(np.full((TH, 3, 3), 128, np.uint8))
cv2.imwrite(os.path.join(OUT, "montage_v2.png"), np.hstack(cells[:-1]))
print("[done] montage_v2.png")
