"""
Find a THIN + SHARP lineart (match a clean reference): thin/sharpen HED vs native-thin LineartAnime.
Compares several methods on tattoo frame (f00072) and sharp close-up (f00020).
"""
import os
import numpy as np
import cv2
import torch
from skimage.morphology import skeletonize
from controlnet_aux import LineartAnimeDetector

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
HED_DIR = os.path.join(BASE, r"work\ref01\lineart_hed")
ORIG_DIR = os.path.join(BASE, r"work\ref01\frames_orig")
OUT = os.path.join(BASE, r"work\ref01\thin_sharp")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

la = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators").to(DEVICE)


def levels(g, black, white):
    x = (g.astype(np.float32) - black) / max(1, (white - black))
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def hed_thin_sharp(hed):
    # crush soft halo to white, keep dark cores -> thin + sharp, keeps a little AA
    return levels(hed, 70, 145)


def hed_binary_thin(hed, t=95):
    return np.where(hed < t, 0, 255).astype(np.uint8)


def hed_skeleton(hed, t=150):
    sk = skeletonize(np.where(hed < t, 0, 255).astype(np.uint8) < 128)
    return np.where(sk, 0, 255).astype(np.uint8)


def lineart_anime(bgr, res=1536):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = la(rgb, detect_resolution=res, image_resolution=res, output_type="np")
    g = 255 - out[:, :, 0].astype(np.uint8)
    h, w = bgr.shape[:2]
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)


def la_sharp(bgr, res=1536):
    g = lineart_anime(bgr, res)
    # darken cores + crush faint halo (thin), then despeckle dither dots in dark flats
    s = levels(g, 165, 235)
    mask = (s < 160).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 6:
            keep[labels == i] = 1
    return np.where(keep == 1, s, 255).astype(np.uint8)


for frame in ["f00072", "f00020"]:
    bgr = cv2.imread(os.path.join(ORIG_DIR, frame + ".png"), cv2.IMREAD_COLOR)
    hed = cv2.imread(os.path.join(HED_DIR, frame + ".png"), cv2.IMREAD_GRAYSCALE)
    variants = {
        "0_HED_raw": hed,
        "1_HED_thin_sharp": hed_thin_sharp(hed),
        "2_HED_binary_thin": hed_binary_thin(hed),
        "3_HED_skeleton": hed_skeleton(hed),
        "4_LineartAnime_raw": lineart_anime(bgr),
        "5_LineartAnime_sharp": la_sharp(bgr),
    }
    cells = []
    TH = 640
    panels = [("ORIG", bgr)] + [(k, cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)) for k, v in variants.items()]
    for label, img in panels:
        h, w = img.shape[:2]
        nw = int(w * TH / h)
        c = cv2.resize(img, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 26), (40, 40, 40), -1)
        cv2.putText(c, label, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    cv2.imwrite(os.path.join(OUT, f"montage_{frame}.png"), np.hstack(cells[:-1]))
    for k, v in variants.items():
        cv2.imwrite(os.path.join(OUT, f"{frame}_{k}.png"), v)
    print(f"[done] {frame}")
print("[all done]", OUT)
