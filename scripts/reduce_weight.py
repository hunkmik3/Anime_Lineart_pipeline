"""
Make HED lines LIGHTER / THINNER (user likes raw HED look but wants less bold).
weight<1 = lighter lines; gamma>1 = suppress faint halo (thinner look); thin = white-dilate to shrink dark lines.
Builds a montage on sharp + tattoo frames so user can pick the exact level.
"""
import os
import numpy as np
import cv2

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
HED_DIR = os.path.join(BASE, r"work\ref01\lineart_hed")
OUT = os.path.join(BASE, r"work\ref01\weight_experiment")
os.makedirs(OUT, exist_ok=True)


def adjust(hed, weight=1.0, gamma=1.0, thin=0):
    sig = (255.0 - hed.astype(np.float32))
    if gamma != 1.0:
        sig = 255.0 * (np.clip(sig / 255.0, 0, 1) ** gamma)
    sig = sig * weight
    out = (255.0 - np.clip(sig, 0, 255)).astype(np.uint8)
    if thin:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin))
        out = cv2.dilate(out, k)   # brighten -> shrink dark lines
    return out


levels = [
    ("RAW", dict(weight=1.0)),
    ("W0.80", dict(weight=0.80)),
    ("W0.65", dict(weight=0.65)),
    ("W0.50", dict(weight=0.50)),
    ("W0.65+thin", dict(weight=0.65, gamma=1.3)),
]

for frame in ["f00020", "f00072"]:
    hed = cv2.imread(os.path.join(HED_DIR, frame + ".png"), cv2.IMREAD_GRAYSCALE)
    for label, kw in levels:
        cv2.imwrite(os.path.join(OUT, f"{frame}_{label}.png"), adjust(hed, **kw))

# montage rows per frame
TH = 560
rows = []
for frame in ["f00020", "f00072"]:
    cells = []
    for label, kw in levels:
        img = cv2.cvtColor(cv2.imread(os.path.join(OUT, f"{frame}_{label}.png"), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        nw = int(w * TH / h)
        c = cv2.resize(img, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 26), (40, 40, 40), -1)
        cv2.putText(c, f"{frame} {label}", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    rows.append(np.hstack(cells[:-1]))
maxw = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, maxw - r.shape[1], cv2.BORDER_CONSTANT, value=(128, 128, 128)) for r in rows]
m = np.vstack([rows[0], np.full((5, maxw, 3), 128, np.uint8), rows[1]])
cv2.imwrite(os.path.join(OUT, "montage.png"), m)
print("[done] montage.png", m.shape)
