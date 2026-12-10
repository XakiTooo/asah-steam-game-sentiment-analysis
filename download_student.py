"""Download the unfine-tuned DistilBERT base for an independent student model."""

import json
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
    "distilbert/distilbert-base-uncased",
    revision="12040accade4e8a0f71eabdb258fecc2e7e948be",
    token=False,
    cache_dir=str(CACHE),
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "model.safetensors",
        "README.md",
    ],
    max_workers=3,
)
(ROOT / "data/student_model_path.txt").write_text(path, encoding="utf-8")
(ROOT / "data/student_model_provenance.json").write_text(
    json.dumps(
        {
            "model_id": "distilbert/distilbert-base-uncased",
            "revision": Path(path).name,
            "purpose": "pretrained language representation; new randomly initialized 3-class head, not the teacher sentiment head",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("Downloaded base student:", path)
