"""Categorical inference from the student chosen using validation macro F1."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import torch

from prepare_data import clean
from train_context import TextCNN, cnn_predict, bert_predict

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"


def predict_sentiment(texts):
    texts = [clean(t) for t in texts]
    if not texts or any(not t for t in texts):
        raise ValueError("Input text must not be empty")
    selected = json.loads((OUT / "status.json").read_text())[
        "selected_by_validation_macro_f1"
    ]
    if selected in {
        "SVM_word_tfidf",
        "LogReg_word_char_tfidf",
        "SVM_word_char_tfidf",
    }:
        return joblib.load(OUT / f"{selected}.joblib").predict(texts).tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame = pd.DataFrame(
        {"clean_text": texts, "label": ["netral"] * len(texts)}
    )
    if selected == "TextCNN_embedding":
        state = torch.load(
            OUT / "TextCNN_best.pt",
            map_location="cpu",
            weights_only=True,
        )
        model = TextCNN(len(state["vocab"]))
        model.load_state_dict(state["state_dict"])
        model.to(device).eval()
        return cnn_predict(
            model,
            frame,
            state["vocab"],
            device,
        )
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = OUT / "DistilBERT_best"
    if not (path / "model.safetensors").exists():
        raise FileNotFoundError(
            "Selected DistilBERT weights are stored locally, excluded from the compact ZIP. Rerun training to recreate them."
        )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
        )
        .to(device)
        .eval()
    )
    return bert_predict(
        model,
        frame,
        tokenizer,
        device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(predict_sentiment([args.text])[0])
