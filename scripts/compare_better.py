"""
Try higher-quality clean-line detectors (Anyline / TEED / LineartStandard) vs current HED+sharp,
to see if any matches a clean thin-sharp reference better. Tests on sharp frame + tattoo frame.
"""
import os
import traceback
import numpy as np
import cv2
import torch

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
ORIG = os.path.join(BASE, r"work\ref01\frames_orig")
HED_DIR = os.path.join(BASE, r"work\ref01\lineart_hed")
OUT = os.path.join(BASE, r"work\ref01\better")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RES = 1536


def bow(out):
    a = np.asarray(out)            # handles PIL or ndarray
    if a.ndim == 3:
        a = a[:, :, 0]
    return 255 - a.astype(np.uint8)


def fit(a, w, h):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if a.shape[:2] != (h, w) else a


import controlnet_aux as ca

frames = {f: cv2.imread(os.path.join(ORIG, f + ".png"), cv2.IMREAD_COLOR) for f in ["f00020", "f00072"]}

results = {f: {} for f in frames}

# baseline: HED + sharp levels
for f, bgr in frames.items():
    hed = cv2.imread(os.path.join(HED_DIR, f + ".png"), cv2.IMREAD_GRAYSCALE)
    x = (hed.astype(np.float32) - 70) / 75.0
    results[f]["0_HED_sharp"] = (np.clip(x, 0, 1) * 255).astype(np.uint8)


def try_detector(name, build, call):
    try:
        det = build()
        for f, bgr in frames.items():
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out = call(det, rgb)
            results[f][name] = fit(bow(out), w, h)
        print(f"[ok] {name}")
        del det
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc()


# Anyline (MTEED-based, high quality detailed lines)
try_detector(
    "1_Anyline",
    lambda: ca.AnylineDetector.from_pretrained("TheMistoAI/MistoLine", filename="MTEED.pth", subfolder="Anyline").to(DEVICE),
    lambda d, rgb: d(rgb, detect_resolution=RES),
)

# TEED
try_detector(
    "2_TEED",
    lambda: ca.TEEDdetector.from_pretrained("fal-ai/teed", filename="5_model.pth").to(DEVICE),
    lambda d, rgb: d(rgb, detect_resolution=RES),
)

# LineartStandard (XDoG-like, thin)
try_detector(
    "3_LineartStd",
    lambda: ca.LineartStandardDetector(),
    lambda d, rgb: d(rgb, detect_resolution=RES),
)

# montage per frame
for f in frames:
    panels = [("ORIG", frames[f])]
    for k in sorted(results[f].keys()):
        panels.append((k, cv2.cvtColor(results[f][k], cv2.COLOR_GRAY2BGR)))
        cv2.imwrite(os.path.join(OUT, f"{f}_{k}.png"), results[f][k])
    TH = 700
    cells = []
    for label, img in panels:
        h, w = img.shape[:2]
        nw = int(w * TH / h)
        c = cv2.resize(img, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 28), (40, 40, 40), -1)
        cv2.putText(c, label, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    cv2.imwrite(os.path.join(OUT, f"montage_{f}.png"), np.hstack(cells[:-1]))
    print(f"[montage] {f}: {sorted(results[f].keys())}")
print("[done]", OUT)
