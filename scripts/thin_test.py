"""Quick thin-test: Informative anime_style on f00087/f00072 at several --lo values to pick ~10% thinner."""
import os, sys
import numpy as np, cv2, torch
REPO = r"C:\Users\khoat\anime_lineart_pipeline\repos\informative-drawings"
sys.path.insert(0, REPO)
from model import Generator
ORIG = r"C:\Users\khoat\anime_lineart_pipeline\work\ref01\frames_orig"
OUT = r"C:\Users\khoat\anime_lineart_pipeline\work\ref01\thin_test"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = Generator(3, 1, 3); net.load_state_dict(torch.load(os.path.join(REPO, "checkpoints_hf", "model.pth"), map_location="cpu")); net.eval().to(dev)

def raw(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]
    ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
    rgbp = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    x = torch.from_numpy(rgbp).permute(2, 0, 1).unsqueeze(0).float().div(255).to(dev)
    with torch.no_grad(): y = net(x)[0, 0].cpu().numpy()
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)[:h, :w]

def norm(g, lo, hi=70):
    sig = 255.0 - g.astype(np.float32)
    return (255.0 - 255.0 * np.clip((sig - lo) / (hi - lo), 0, 1)).astype(np.uint8)

los = [22, 28, 34, 40]
for FR in ["f00087", "f00072"]:
    bgr = cv2.imread(os.path.join(ORIG, FR + ".png")); g = raw(bgr)
    panels = []
    for lo in los:
        im = norm(g, lo); cv2.imwrite(os.path.join(OUT, f"{FR}_lo{lo}.png"), im)
        panels.append((f"lo={lo}" + (" (current)" if lo == 22 else ""), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)))
    TH = 760; cells = []
    for lbl, im in panels:
        h, w = im.shape[:2]; nw = int(w * TH / h); c = cv2.resize(im, (nw, TH))
        cv2.rectangle(c, (0, 0), (nw - 1, 28), (40, 40, 40), -1)
        cv2.putText(c, lbl, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cells.append(c); cells.append(np.full((TH, 3, 3), 128, np.uint8))
    cv2.imwrite(os.path.join(OUT, f"montage_{FR}.png"), np.hstack(cells[:-1]))
    print("done", FR)
