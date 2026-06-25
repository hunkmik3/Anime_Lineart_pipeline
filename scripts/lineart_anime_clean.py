"""
Smooth CLEAN confident lineart via LineartAnime (generative -> smooth continuous lines,
unlike Anyline's sketchy edge map). Fix its 2 issues: faintness (contrast boost) and
dark-region dither (lift shadows in INPUT so model doesn't see flat black).
Compare on f00087 (angry old man) vs current Anyline.
"""
import os
import numpy as np
import cv2
import torch
from controlnet_aux import LineartAnimeDetector

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
ORIG = os.path.join(BASE, r"work\ref01\frames_orig")
ANY = os.path.join(BASE, r"work\ref01\lineart_anyline")
OUT = os.path.join(BASE, r"work\ref01\smooth_test")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAME = "f00087"
RES = 1536

bgr = cv2.imread(os.path.join(ORIG, FRAME + ".png"), cv2.IMREAD_COLOR)
H, W = bgr.shape[:2]
det = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)


def lift_shadows(bgr, gamma=0.6):
    f = bgr.astype(np.float32) / 255.0
    return (np.power(f, gamma) * 255).astype(np.uint8)


def run_la(bgr_in):
    rgb = cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB)
    out = det(rgb, detect_resolution=RES, image_resolution=RES, output_type="np")
    g = 255 - out[:, :, 0].astype(np.uint8)
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)


def bolden(g, floor=10, gain=2.2):
    s = np.clip((255.0 - g.astype(np.float32) - floor) * gain, 0, 255)
    return (255 - s).astype(np.uint8)


def despeckle(g, min_area=10, thr=170):
    mask = (g < thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 1
    return np.where(keep == 1, g, 255).astype(np.uint8)


variants = {}
variants["0_Anyline_current"] = cv2.imread(os.path.join(ANY, FRAME + ".png"), cv2.IMREAD_GRAYSCALE)
la_raw = run_la(bgr)
variants["1_LA_bold"] = bolden(la_raw)
la_lift = run_la(lift_shadows(bgr, 0.6))
variants["2_LA_shadowlift_bold"] = bolden(la_lift)
variants["3_LA_shadowlift_bold_despeckle"] = despeckle(bolden(la_lift), 10, 170)

for k, v in variants.items():
    cv2.imwrite(os.path.join(OUT, f"{FRAME}_{k}.png"), v)

# montage
TH = 760
cells = []
panels = [("ORIG", bgr)] + [(k, cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)) for k, v in variants.items()]
for label, img in panels:
    h, w = img.shape[:2]
    nw = int(w * TH / h)
    c = cv2.resize(img, (nw, TH))
    cv2.rectangle(c, (0, 0), (nw - 1, 28), (40, 40, 40), -1)
    cv2.putText(c, label, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
cv2.imwrite(os.path.join(OUT, "montage.png"), np.hstack(cells[:-1]))
print("[done]", list(variants.keys()))
