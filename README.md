# Anime Lineart Pipeline

Trích **lineart (nét vẽ) sạch, mảnh, sắc** từ video anime — chạy local trên GPU (RTX 3070 Ti, 8GB).
Mỗi frame trích bằng một model xác định (deterministic) với weights+tham số cố định cho cả video → trung thực và ổn định, không bịa lại như cách vẽ-lại bằng AI sinh ảnh (vốn gây flicker/boiling).

## Cài đặt (Setup)

> Repo chỉ chứa **code**. `.venv/`, `work/` (frame+video), `models/` (weights), `repos/` (clone bên thứ 3) bị `.gitignore` — cần dựng lại theo các bước sau.

1. **Tooling**: cài `ffmpeg` + `git` (trên Windows: `winget install Gyan.FFmpeg Git.Git`), Python 3.11.
2. **venv + PyTorch (CUDA 12.4)**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Model extractor mặc định (Informative-Drawings `anime_style`)** — clone repo + tải weights vào `repos/`:
   ```powershell
   git clone https://github.com/carolineec/informative-drawings repos\informative-drawings
   # weights anime_style (model.pth) lấy từ HF Space carolineec/informativedrawings -> đặt vào:
   #   repos\informative-drawings\checkpoints_hf\model.pth
   ```
   (Các extractor cũ tùy chọn: MangaLine `erika.pth` -> `models/`, ComfyUI-fastblend, v.v. — xem mục Scripts.)

## Chạy 1 lệnh (cho video bất kỳ)

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py "C:\duong_dan\video.mp4" --name tenclip
```

Kết quả ở `work\tenclip\`:
- `tenclip_raw.mp4` — video lineart hoàn chỉnh (đúng fps gốc)
- `tenclip_compare.mp4` — gốc | lineart cạnh nhau
- `frames_orig\`, `lineart_anyline\`, `final_raw\` — các frame trung gian

### Tham số

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--finish` | `raw` | `raw` = đen/trắng sạch · `graphite` = nét chì xám trên giấy ngà (kiểu WIP/genga) |
| `--lo` / `--hi` | `34` / `70` | dải chuẩn hóa "nét đều": `--lo` lớn hơn = nét **mảnh/thanh** hơn; nhỏ hơn = đậm/dày hơn |
| `--res` | `0` (native) | `0` = giữ độ phân giải gốc; hoặc đặt số để resize cạnh dài |
| `--grain` | `3` | (với `graphite`) độ hạt giấy |

## Cách hoạt động

1. **ffmpeg** tách frame (giữ đúng fps gốc; ghép lại theo `framecount/duration` nên đúng cả video 60fps/VFR).
2. **Informative-Drawings `anime_style`** trích nét — model sinh nét cho ra nét **mượt, liền, đều, đủ chi tiết**; + chuẩn hóa "nét đều" (lo/hi) để mọi nét cùng độ đậm (hết chỗ đậm chỗ nhạt).
3. **Finish** tùy chọn (raw / graphite).
4. **ffmpeg** ghép lại đúng fps.

## Ghi chú

- Frame **chuyển động nhanh / mờ động** ở nguồn sẽ ra nét kém sắc hơn — giới hạn của chất lượng nguồn, không phải pipeline.
- ~0.85–1.2s/frame trên 3070 Ti tùy độ phân giải.
- Đã thử & loại: vẽ-lại bằng AI sinh ảnh (flicker), MangaLine (mất hình xăm/texture), HED (mềm/vón/dày), Anyline (chi tiết nhưng nét sần/gãy), LineartAnime (mượt nhưng mất chi tiết + nhiễu hạt vùng tối). **Informative anime_style thắng** vì đạt đồng thời: nét đều + chi tiết + mượt.
- Deflicker FastBlend cần `cupy` nhưng đang bị **Windows Smart App Control** chặn — chưa bật; Anyline vốn khá ổn định theo thời gian nên hiện chưa cần.

## Scripts chính

- `scripts/run_pipeline.py` — pipeline đầy đủ (1 lệnh), dùng Informative anime_style.
- `scripts/extract_lineart_informative.py` — chỉ trích Informative anime_style cho 1 thư mục frame.
- `scripts/graphite_tone.py`, `apply_lineweight.py` — các bước finish rời (tông chì / chỉnh đậm-nhạt).
- `scripts/fix_corrupt.py` — tiện ích (xóa frame hỏng để chạy lại).
- (cũ, vẫn giữ) `extract_lineart_anyline.py`, `extract_lineart_hed.py`, `sharpen_lines.py` — các extractor đã thử.
