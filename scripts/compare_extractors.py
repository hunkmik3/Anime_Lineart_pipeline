"""
Compare multiple line extractors on ONE frame to find the one that captures MORE complete lines
(MangaLine erases the body tattoo because it is a structural-line model; we want detail-preserving).

Outputs:
  work/ref01/extractor_compare/<method>.png   (each, black-on-white uint8)
  work/ref01/extractor_compare/montage.png     (labeled grid for visual judgement)

All methods are normalized to BLACK lines on WHITE background.
"""
import os
import sys
import gc
import numpy as np
import cv2
import torch
from PIL import Image

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
FRAME = os.path.join(BASE, r"work\ref01\frames_orig\f00072.png")
OUT = os.path.join(BASE, r"work\ref01\extractor_compare")
MANGA_PRE = os.path.join(BASE, r"work\ref01\lineart_manga\f00072.png")  # reuse already-extracted MangaLine
os.makedirs(OUT, exist_ok=True)

RES = 1280  # run detectors near native long-side to preserve detail (frame is 720x1280)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[device] {DEVICE}  res={RES}")

bgr = cv2.imread(FRAME, cv2.IMREAD_COLOR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
H, W = gray.shape
print(f"[frame] {FRAME}  {W}x{H}")

results = {}  # name -> uint8 black-on-white array (H,W)


def to_black_on_white(arr):
    """controlnet_aux detectors output WHITE lines on BLACK -> invert to black-on-white; force gray uint8."""
    a = np.asarray(arr)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    a = a.astype(np.uint8)
    return 255 - a


def fit(arr):
    """resize a result back to native frame size for fair montage."""
    if arr.shape[:2] != (H, W):
        arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA)
    return arr


def free():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ---------- 0. MangaLine baseline (already black-on-white) ----------
if os.path.exists(MANGA_PRE):
    results["0_MangaLine(erika)"] = cv2.imread(MANGA_PRE, cv2.IMREAD_GRAYSCALE)
    print("[ok] MangaLine baseline (reused)")

# ---------- controlnet_aux NN detectors ----------
from controlnet_aux import (
    LineartAnimeDetector, LineartDetector, HEDdetector, PidiNetDetector,
)

def run_cnaux(name, det, **kw):
    try:
        out = det(rgb, detect_resolution=RES, image_resolution=RES, output_type="np", **kw)
        results[name] = fit(to_black_on_white(out))
        print(f"[ok] {name}")
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
    finally:
        free()

try:
    d = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
    run_cnaux("1_LineartAnime", d)
    del d; free()
except Exception as e:
    print(f"[FAIL] LineartAnime load: {e}")

try:
    d = LineartDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
    run_cnaux("2_Lineart_detailed", d, coarse=False)
    run_cnaux("3_Lineart_coarse", d, coarse=True)
    del d; free()
except Exception as e:
    print(f"[FAIL] Lineart load: {e}")

try:
    d = HEDdetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
    run_cnaux("4_HED", d)
    run_cnaux("5_HED_scribble", d, scribble=True)
    del d; free()
except Exception as e:
    print(f"[FAIL] HED load: {e}")

try:
    d = PidiNetDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
    run_cnaux("6_PidiNet", d, apply_filter=True)
    del d; free()
except Exception as e:
    print(f"[FAIL] PidiNet load: {e}")

# ---------- XDoG (classical, deterministic, tunable; captures texture/tattoo) ----------
def xdog(img_gray, sigma=0.8, k=1.6, p=20.0, eps=-0.1, phi=10.0):
    g = img_gray.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
    dog = (1 + p) * g1 - p * g2          # sharpened DoG
    out = np.where(dog >= eps, 1.0, 1.0 + np.tanh(phi * (dog - eps)))
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8)   # already black-on-white

results["7_XDoG"] = xdog(gray)
print("[ok] XDoG")

# ---------- Fusion: darken-blend MangaLine structure + XDoG texture ----------
if "0_MangaLine(erika)" in results:
    fused = np.minimum(results["0_MangaLine(erika)"], results["7_XDoG"])
    results["8_Fusion(Manga+XDoG)"] = fused
    print("[ok] Fusion Manga+XDoG")
if "1_LineartAnime" in results:
    fused2 = np.minimum(results["1_LineartAnime"], results["7_XDoG"])
    results["9_Fusion(Anime+XDoG)"] = fused2
    print("[ok] Fusion Anime+XDoG")

# ---------- save individual + montage ----------
for name, arr in results.items():
    cv2.imwrite(os.path.join(OUT, name + ".png"), arr)

# montage: include original first
panels = [("orig", gray if False else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))]
panels = [("ORIGINAL", bgr)]
for name in sorted(results.keys()):
    a = results[name]
    panels.append((name, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)))

TH = 520
cols = 3
cells = []
for label, img in panels:
    h, w = img.shape[:2]
    nw = int(w * TH / h)
    cell = cv2.resize(img, (nw, TH))
    cv2.rectangle(cell, (0, 0), (nw - 1, 34), (40, 40, 40), -1)
    cv2.putText(cell, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cells.append(cell)

cell_w = max(c.shape[1] for c in cells)
cells = [cv2.copyMakeBorder(c, 0, 0, 0, cell_w - c.shape[1], cv2.BORDER_CONSTANT, value=(180, 180, 180)) for c in cells]
while len(cells) % cols != 0:
    cells.append(np.full((TH, cell_w, 3), 180, np.uint8))
rows = []
for i in range(0, len(cells), cols):
    rows.append(np.hstack(cells[i:i + cols]))
montage = np.vstack(rows)
cv2.imwrite(os.path.join(OUT, "montage.png"), montage)
print(f"[done] {len(results)} methods -> {OUT}\\montage.png  ({montage.shape[1]}x{montage.shape[0]})")
