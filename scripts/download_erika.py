"""Download MangaLineExtraction weight (erika.pth) from HuggingFace lllyasviel/Annotators."""
import os
from huggingface_hub import hf_hub_download

DEST = r"C:\Users\khoat\anime_lineart_pipeline\models"
os.makedirs(DEST, exist_ok=True)

path = hf_hub_download(
    repo_id="lllyasviel/Annotators",
    filename="erika.pth",
    local_dir=DEST,
)
print("DOWNLOADED:", path)
print("SIZE MB:", round(os.path.getsize(path) / 1024 / 1024, 1))
