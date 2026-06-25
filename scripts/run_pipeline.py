"""
End-to-end anime-lineart pipeline.
Extractor: Informative-Drawings 'anime_style' (smooth, uniform, detailed) + uniform-weight normalize.

  video --> [ffmpeg extract] --> [Informative lineart + uniform-norm] --> [finish] --> [ffmpeg assemble @ correct fps]

Usage:
    python run_pipeline.py "<input_video>" --name <slug>
            [--res 0] [--lo 14] [--hi 55] [--finish raw|graphite] [--grain 3]

  --res 0 = native (pad /4); else resize long side.
  --lo/--hi = uniform-weight band: lower lo = bolder/darker lines (more uniform).
  --finish graphite = pencil-gray lines on cream paper (WIP look).

Outputs under work/<slug>/ : frames_orig/  lineart_info/  final_<finish>/  <slug>_<finish>.mp4  <slug>_compare.mp4
ffmpeg/ffprobe must be on PATH.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import cv2
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(BASE, "repos", "informative-drawings")
CKPT = os.path.join(REPO, "checkpoints_hf", "model.pth")   # anime_style
sys.path.insert(0, REPO)
from model import Generator  # noqa: E402


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit(f"command failed: {cmd[0]} (exit {p.returncode})")
    return p.stdout


def probe_duration(video):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=noprint_wrappers=1:nokey=1", video]).strip())


def extract_frames(video, frames_dir):
    os.makedirs(frames_dir, exist_ok=True)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", video,
         "-start_number", "1", os.path.join(frames_dir, "f%05d.png")])
    return sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))


def uniform_norm(gray, lo, hi):
    sig = 255.0 - gray.astype(np.float32)
    return (255.0 - 255.0 * np.clip((sig - lo) / max(1, (hi - lo)), 0, 1)).astype(np.uint8)


_GRAIN = {}
def finish_graphite(g, grain_amp=3.0):
    PAPER = np.array([236, 242, 246], np.float32)
    GRAPHITE = np.array([62, 56, 52], np.float32)
    h, w = g.shape[:2]
    key = (h, w, grain_amp)
    if key not in _GRAIN:
        rng = np.random.RandomState(12345)
        gr = cv2.GaussianBlur(rng.randn(h, w).astype(np.float32) * grain_amp, (0, 0), 0.7)
        _GRAIN[key] = gr[..., None]
    sig = np.clip((255.0 - g.astype(np.float32)) / 255.0 * 0.9, 0, 1)[..., None]
    out = PAPER * (1 - sig) + GRAPHITE * sig + _GRAIN[key] * (1 - sig)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--name", required=True)
    ap.add_argument("--res", type=int, default=0)
    ap.add_argument("--lo", type=float, default=34.0)
    ap.add_argument("--hi", type=float, default=70.0)
    ap.add_argument("--finish", choices=["raw", "graphite"], default="raw")
    ap.add_argument("--grain", type=float, default=3.0)
    args = ap.parse_args()

    work = os.path.join(BASE, "work", args.name)
    frames_dir = os.path.join(work, "frames_orig")
    line_dir = os.path.join(work, "lineart_info")
    final_dir = os.path.join(work, f"final_{args.finish}")
    for d in (frames_dir, line_dir, final_dir):
        os.makedirs(d, exist_ok=True)

    duration = probe_duration(args.video)
    print("[1/4] extracting frames...")
    files = extract_frames(args.video, frames_dir)
    fps = round(len(files) / duration, 3) if duration > 0 else 24.0
    print(f"      {len(files)} frames, {duration:.2f}s -> fps {fps}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/4] Informative anime_style on {device} ...")
    net = Generator(3, 1, 3)
    net.load_state_dict(torch.load(CKPT, map_location="cpu"))
    net.eval().to(device)
    fin = (lambda g: finish_graphite(g, args.grain)) if args.finish == "graphite" else (lambda g: g)

    t0 = time.time()
    for i, fn in enumerate(files, 1):
        bgr = cv2.imread(os.path.join(frames_dir, fn), cv2.IMREAD_COLOR)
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
        gray = uniform_norm((np.clip(y, 0, 1) * 255).astype(np.uint8)[:h, :w], args.lo, args.hi)
        if gray.shape[:2] != (H, W):
            gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(line_dir, fn), gray)
        cv2.imwrite(os.path.join(final_dir, fn), fin(gray))
        if i % 50 == 0 or i == len(files):
            print(f"      {i}/{len(files)}  ({(time.time()-t0)/i*1000:.0f} ms/frame)")
    print(f"[3/4] lineart done in {time.time()-t0:.1f}s")

    print("[4/4] assembling...")
    out_video = os.path.join(work, f"{args.name}_{args.finish}.mp4")
    run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
         "-i", os.path.join(final_dir, "f%05d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", out_video])
    cmp_video = os.path.join(work, f"{args.name}_compare.mp4")
    run(["ffmpeg", "-y", "-loglevel", "error",
         "-framerate", str(fps), "-start_number", "1", "-i", os.path.join(frames_dir, "f%05d.png"),
         "-framerate", str(fps), "-start_number", "1", "-i", os.path.join(final_dir, "f%05d.png"),
         "-filter_complex", "[0:v][1:v]hstack=inputs=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", cmp_video])
    print(f"[done] -> {out_video}")
    print(f"[done] -> {cmp_video}")


if __name__ == "__main__":
    main()
