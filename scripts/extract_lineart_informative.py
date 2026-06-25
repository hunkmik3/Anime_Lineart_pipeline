"""
Clean SMOOTH + UNIFORM + DETAILED lineart via Informative-Drawings 'anime_style'
(carolineec/informative-drawings) + uniform-weight normalization.
Best match to the user's reference: uniform line weight, full tattoo detail, smooth continuous strokes.

Usage: python extract_lineart_informative.py <in_folder> <out_folder>
         [--res 0] [--lo 14] [--hi 55] [--skip-existing]
  --res 0 = native resolution (pad to /4). Else long-side resized to --res.
  --lo/--hi = uniform-weight normalize band (lower lo = bolder/darker; default 14/55 = bold uniform).
Output = black-on-white grayscale PNG.
"""
import os
import sys
import time
import argparse
import numpy as np
import cv2
import torch

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repos", "informative-drawings")
CKPT = os.path.join(REPO, "checkpoints_hf", "model.pth")   # model.pth = anime_style (style 1)
sys.path.insert(0, REPO)
from model import Generator  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def uniform_norm(gray, lo, hi):
    sig = 255.0 - gray.astype(np.float32)
    out = 255.0 - 255.0 * np.clip((sig - lo) / max(1, (hi - lo)), 0, 1)
    return out.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_folder")
    ap.add_argument("out_folder")
    ap.add_argument("--res", type=int, default=0, help="0=native; else resize long side to this")
    ap.add_argument("--lo", type=float, default=34.0)
    ap.add_argument("--hi", type=float, default=70.0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_folder, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device} res={args.res or 'native'} lo={args.lo} hi={args.hi}")
    net = Generator(3, 1, 3)
    net.load_state_dict(torch.load(CKPT, map_location="cpu"))
    net.eval().to(device)
    print(f"[model] Informative-Drawings anime_style loaded ({CKPT})")

    files = sorted(f for f in os.listdir(args.in_folder) if f.lower().endswith(IMG_EXT))
    if args.skip_existing:
        have = set(os.listdir(args.out_folder))
        files = [f for f in files if os.path.splitext(f)[0] + ".png" not in have]
    print(f"[input] {len(files)} frames")

    t0 = time.time()
    for i, name in enumerate(files, 1):
        bgr = cv2.imread(os.path.join(args.in_folder, name), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if args.res and max(H, W) != args.res:
            s = args.res / max(H, W)
            rgb = cv2.resize(rgb, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
        rgb_p = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        x = torch.from_numpy(rgb_p).permute(2, 0, 1).unsqueeze(0).float().div(255).to(device)
        with torch.no_grad():
            y = net(x)[0, 0].cpu().numpy()
        gray = (np.clip(y, 0, 1) * 255).astype(np.uint8)[:h, :w]   # black-on-white
        gray = uniform_norm(gray, args.lo, args.hi)
        if gray.shape[:2] != (H, W):
            gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.out_folder, os.path.splitext(name)[0] + ".png"), gray)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")
    print(f"[done] {len(files)} frames in {time.time()-t0:.1f}s -> {args.out_folder}")


if __name__ == "__main__":
    main()
