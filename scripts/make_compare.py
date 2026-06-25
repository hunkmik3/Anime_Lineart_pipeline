"""Build a side-by-side comparison montage: original | lineart for a few sample frames."""
import os
import sys
import numpy as np
import cv2

base = r"C:\Users\khoat\anime_lineart_pipeline\work\ref01\test"
orig_dir = os.path.join(base, "frames_orig")
line_dir = os.path.join(base, "lineart_manga")
out = os.path.join(base, "compare.png")

files = sorted(f for f in os.listdir(line_dir) if f.endswith(".png"))
# pick start / quarter / mid / end
idx = [0, len(files)//4, len(files)//2, len(files)-1]
picks = [files[i] for i in idx]

rows = []
TARGET_H = 480
for name in picks:
    o = cv2.imread(os.path.join(orig_dir, name), cv2.IMREAD_COLOR)
    l = cv2.imread(os.path.join(line_dir, name), cv2.IMREAD_GRAYSCALE)
    l = cv2.cvtColor(l, cv2.COLOR_GRAY2BGR)
    # resize to common height
    def rz(img):
        h, w = img.shape[:2]
        nw = int(w * TARGET_H / h)
        return cv2.resize(img, (nw, TARGET_H))
    o, l = rz(o), rz(l)
    sep = np.full((TARGET_H, 4, 3), 0, dtype=np.uint8)
    row = np.hstack([o, sep, l])
    # label
    cv2.putText(row, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    rows.append(row)

# pad rows to same width
maxw = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, maxw - r.shape[1], cv2.BORDER_CONSTANT, value=(128, 128, 128)) for r in rows]
gap = np.full((6, maxw, 3), 128, dtype=np.uint8)
montage = rows[0]
for r in rows[1:]:
    montage = np.vstack([montage, gap, r])

cv2.imwrite(out, montage)
print("WROTE", out, montage.shape)
