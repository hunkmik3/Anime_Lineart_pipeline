"""
Find SMOOTH + DETAILED lineart (keep tattoo, but not sketchy).
A) LineartAnime at full detail (little/no shadow-lift) + selective dither removal (flat-dark only)
B) Anyline + morphological smoothing (connect broken sketchy strokes)
Compare on tattoo frame f00072 + f00087.
"""
import os
import numpy as np
import cv2
import torch
from controlnet_aux import LineartAnimeDetector

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
ORIG = os.path.join(BASE, r"work\ref01\frames_orig")
ANY = os.path.join(BASE, r"work\ref01\lineart_anyline")
OUT = os.path.join(BASE, r"work\ref01\detail_smooth")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RES = 1536
det = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)


def lift(bgr, gamma):
    return (np.power(bgr.astype(np.float32) / 255.0, gamma) * 255).astype(np.uint8)


def run_la(bgr_in):
    rgb = cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB)
    out = det(rgb, detect_resolution=RES, image_resolution=RES, output_type="np")
    return 255 - out[:, :, 0].astype(np.uint8)


def bolden(g, floor=8, gain=2.4):
    s = np.clip((255.0 - g.astype(np.float32) - floor) * gain, 0, 255)
    return (255 - s).astype(np.uint8)


def flatdark_mask(bgr):
    """flat & dark regions (clothing fills) where LineartAnime puts dither -> whiten there."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), 3)
    var = cv2.GaussianBlur((g - blur) ** 2, (0, 0), 3)
    m = ((g < 55) & (var < 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return m


def morph_smooth(any_bow, k=2):
    """connect Anyline's broken sketchy strokes via morphological closing of dark pixels."""
    mask = (any_bow < 150).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    # keep grayscale where closed, else white
    out = np.where(closed == 1, np.minimum(any_bow, 60), 255).astype(np.uint8)
    return out


for FRAME in ["f00072", "f00087"]:
    bgr = cv2.imread(os.path.join(ORIG, FRAME + ".png"), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    anyl = cv2.imread(os.path.join(ANY, FRAME + ".png"), cv2.IMREAD_GRAYSCALE)

    la_full = bolden(cv2.resize(run_la(bgr), (W, H), interpolation=cv2.INTER_AREA))           # gamma 1.0
    la_mid = bolden(cv2.resize(run_la(lift(bgr, 0.8)), (W, H), interpolation=cv2.INTER_AREA))  # gamma 0.8
    mask = flatdark_mask(bgr)
    la_full_masked = np.where(mask == 1, 255, la_full).astype(np.uint8)

    variants = {
        "0_Anyline": anyl,
        "A1_LA_full(g1.0)": la_full,
        "A2_LA_g0.8": la_mid,
        "A3_LA_full+dithermask": la_full_masked,
        "B_Anyline_smoothed": morph_smooth(anyl, 2),
    }
    for k, v in variants.items():
        cv2.imwrite(os.path.join(OUT, f"{FRAME}_{k}.png"), v)
    TH = 700
    cells = []
    panels = [("ORIG", bgr)] + [(k, cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)) for k, v in variants.items()]
    for label, img in panels:
        h, w = img.shape[:2]
        nw = int(w * TH / h)
        c = cv2.resize(img, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 26), (40, 40, 40), -1)
        cv2.putText(c, label, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    cv2.imwrite(os.path.join(OUT, f"montage_{FRAME}.png"), np.hstack(cells[:-1]))
    print(f"[done] {FRAME}")
print("[all]", OUT)
