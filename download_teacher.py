"""Download public model files only; never upload reviews or read account tokens."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / ".model-cache-forza"
os.environ["HF_HOME"] = str(CACHE)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "45"
from huggingface_hub import snapshot_download

path = snapshot_download(
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    token=False,
    revision="3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
    cache_dir=str(CACHE),
    allow_patterns=[
        "config.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "pytorch_model.bin",
        "README.md",
    ],
    max_workers=3,
)
(ROOT / "data/teacher_model_path.txt").write_text(path, encoding="utf-8")
print("Downloaded teacher model:", path)
