"""
Bold CLEAN inked-manga lineart candidates on the tattoo frame.
Focus: XDoG (clean, no dither, tunable boldness) + HED->binarize->thin, vs Lineart-realistic.
"""
import os
import numpy as np
import cv2
import torch
from skimage.morphology import skeletonize
from controlnet_aux import LineartDetector

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
FRAME = os.path.join(BASE, r"work\ref01\frames_orig\f00072.png")
HED = os.path.join(BASE, r"work\ref01\lineart_hed\f00072.png")
OUT = os.path.join(BASE, r"work\ref01\clean_experiment")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

bgr = cv2.imread(FRAME, cv2.IMREAD_COLOR)
H, W = bgr.shape[:2]
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def xdog_thresh(g, sigma=1.1, k=1.6, tau=0.985, eps=0.0, phi=12.0, thicken=0):
    """thresholded XDoG -> clean bold black-on-white lines."""
    f = g.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(f, (0, 0), sigma)
    g2 = cv2.GaussianBlur(f, (0, 0), sigma * k)
    dog = g1 - tau * g2
    e = np.where(dog >= eps, 1.0, 1.0 + np.tanh(phi * (dog - eps)))
    line = (np.clip(e, 0, 1) * 255).astype(np.uint8)   # black-on-white
    if thicken:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thicken, thicken))
        line = cv2.erode(line, kernel)  # erode on black-on-white = thicken dark lines
    return line


def hed_clean(hed_bow, t=160, thin=False, thicken=0):
    """HED soft -> binarize bold; optional skeleton-thin then thicken for uniform width."""
    binary = np.where(hed_bow < t, 0, 255).astype(np.uint8)
    if thin:
        sk = skeletonize(binary < 128)            # bool skeleton of lines
        out = np.where(sk, 0, 255).astype(np.uint8)
        if thicken:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thicken, thicken))
            out = cv2.erode(out, k)
        return out
    return binary


variants = {}
variants["X1_XDoG_thin"] = xdog_thresh(gray, sigma=0.9, phi=14, thicken=0)
variants["X2_XDoG_med"] = xdog_thresh(gray, sigma=1.1, phi=12, thicken=2)
variants["X3_XDoG_bold"] = xdog_thresh(gray, sigma=1.4, phi=10, thicken=3)

hed = cv2.imread(HED, cv2.IMREAD_GRAYSCALE)
variants["H1_HED_binary"] = hed_clean(hed, t=170)
variants["H2_HED_thin+thick"] = hed_clean(hed, t=170, thin=True, thicken=2)

ld = LineartDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)
out = ld(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), coarse=False, detect_resolution=1536, image_resolution=1536, output_type="np")
la_real = 255 - out[:, :, 0].astype(np.uint8)
la_real = cv2.resize(la_real, (W, H), interpolation=cv2.INTER_AREA)
# bolden lineart-realistic
s = np.clip((255.0 - la_real - 12) * 3.0, 0, 255)
variants["L_LineartReal_bold"] = (255 - s).astype(np.uint8)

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
cv2.imwrite(os.path.join(OUT, "montage_v3.png"), np.hstack(cells[:-1]))
print("[done] montage_v3.png with", list(variants.keys()))
