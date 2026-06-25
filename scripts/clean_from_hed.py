"""
Turn already-computed HED frames into CLEAN inked lineart (no re-extraction).
H1 = bold binary; H2 = thin uniform (skeleton + slight thicken).
Builds per-frame montages original | H1 | H2 for chosen sample frames.
"""
import os
import numpy as np
import cv2
from skimage.morphology import skeletonize

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
HED_DIR = os.path.join(BASE, r"work\ref01\lineart_hed")
ORIG_DIR = os.path.join(BASE, r"work\ref01\frames_orig")
OUT = os.path.join(BASE, r"work\ref01\clean_experiment")
os.makedirs(OUT, exist_ok=True)


def h1_bold(hed, t=170):
    return np.where(hed < t, 0, 255).astype(np.uint8)


def h2_thin(hed, t=170, thicken=2):
    binary = np.where(hed < t, 0, 255).astype(np.uint8)
    sk = skeletonize(binary < 128)
    out = np.where(sk, 0, 255).astype(np.uint8)
    if thicken:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thicken, thicken))
        out = cv2.erode(out, k)
    return out


frames = ["f00001", "f00020", "f00050", "f00090"]
rows = []
TH = 470
for fn in frames:
    hed = cv2.imread(os.path.join(HED_DIR, fn + ".png"), cv2.IMREAD_GRAYSCALE)
    orig = cv2.imread(os.path.join(ORIG_DIR, fn + ".png"), cv2.IMREAD_COLOR)
    if hed is None or orig is None:
        continue
    h1 = cv2.cvtColor(h1_bold(hed), cv2.COLOR_GRAY2BGR)
    h2 = cv2.cvtColor(h2_thin(hed), cv2.COLOR_GRAY2BGR)
    cells = []
    for label, img in [(fn + " ORIG", orig), ("H1 bold", h1), ("H2 thin", h2)]:
        h, w = img.shape[:2]
        nw = int(w * TH / h)
        c = cv2.resize(img, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 26), (40, 40, 40), -1)
        cv2.putText(c, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    rows.append(np.hstack(cells[:-1]))

maxw = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, maxw - r.shape[1], cv2.BORDER_CONSTANT, value=(128, 128, 128)) for r in rows]
gap = np.full((5, maxw, 3), 128, np.uint8)
m = rows[0]
for r in rows[1:]:
    m = np.vstack([m, gap, r])
cv2.imwrite(os.path.join(OUT, "hed_clean_samples.png"), m)
print("[done] hed_clean_samples.png", m.shape)
