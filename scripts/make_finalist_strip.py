"""Horizontal strip of the realistic finalist extractors for the user to choose from."""
import os
import cv2
import numpy as np

BASE = r"C:\Users\khoat\anime_lineart_pipeline"
CMP = os.path.join(BASE, r"work\ref01\extractor_compare")
ORIG = os.path.join(BASE, r"work\ref01\frames_orig\f00072.png")
OUT = os.path.join(CMP, "finalists.png")

panels = [
    ("ORIGINAL", cv2.imread(ORIG, cv2.IMREAD_COLOR)),
    ("MangaLine (current)", cv2.imread(os.path.join(CMP, "0_MangaLine(erika).png"), cv2.IMREAD_GRAYSCALE)),
    ("XDoG", cv2.imread(os.path.join(CMP, "7_XDoG.png"), cv2.IMREAD_GRAYSCALE)),
    ("Fusion Manga+XDoG  <= REC", cv2.imread(os.path.join(CMP, "8_Fusion(Manga+XDoG).png"), cv2.IMREAD_GRAYSCALE)),
    ("HED (max detail)", cv2.imread(os.path.join(CMP, "4_HED.png"), cv2.IMREAD_GRAYSCALE)),
]

TH = 900
cells = []
for label, img in panels:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    nw = int(w * TH / h)
    cell = cv2.resize(img, (nw, TH))
    cv2.rectangle(cell, (0, 0), (nw - 1, 40), (40, 40, 40), -1)
    cv2.putText(cell, label, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cells.append(cell)
    cells.append(np.full((TH, 4, 3), 128, np.uint8))
strip = np.hstack(cells[:-1])
cv2.imwrite(OUT, strip)
print("WROTE", OUT, strip.shape)
