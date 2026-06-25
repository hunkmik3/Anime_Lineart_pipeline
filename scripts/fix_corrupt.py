"""Find & delete corrupt/0-byte PNGs in a folder (so resume can regenerate them)."""
import os
import sys
import cv2

d = sys.argv[1]
bad = []
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".png"):
        continue
    p = os.path.join(d, fn)
    if os.path.getsize(p) == 0 or cv2.imread(p, cv2.IMREAD_GRAYSCALE) is None:
        bad.append(fn)
        os.remove(p)
print(f"deleted {len(bad)} corrupt: {bad}")
