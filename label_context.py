"""Context-aware weak labels from a local pretrained RoBERTa sentiment model.

The model is a labeler, not the evaluated student. Confidence never filters test
data. Chunk conflict and long-text coverage are retained for auditing.
"""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LABELS = ["negatif", "netral", "positif"]
MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def load_teacher():
    path = (
        (ROOT / "data/teacher_model_path.txt")
        .read_text(encoding="utf-8")
        .strip()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        weights_only=True,
        use_safetensors=False,
    )
    names = [model.config.id2label[i].lower() for i in range(3)]
    assert names == ["negative", "neutral", "positive"], names
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return tokenizer, model, device, Path(path).name


def predict_reviews(texts, tokenizer, model, device, max_chunks=4):
    features, owners, weights, coverage = [], [], [], []
    for index, text in enumerate(texts):
        encoded = tokenizer(
            str(text),
            max_length=256,
            truncation=True,
            stride=32,
            return_overflowing_tokens=True,
            padding=False,
        )
        windows = encoded["input_ids"]
        chosen = np.unique(
            np.linspace(
                0,
                len(windows) - 1,
                min(max_chunks, len(windows)),
                dtype=int,
            )
        )
        coverage.append(
            {
                "total_windows": len(windows),
                "used_windows": len(chosen),
                "partial_coverage": len(windows) > len(chosen),
            }
        )
        for j in chosen:
            features.append(
                {
                    "input_ids": windows[j],
                    "attention_mask": encoded["attention_mask"][j],
                }
            )
            owners.append(index)
            weights.append(max(1, len(windows[j]) - 2))
    all_probs = []
    with torch.inference_mode():
        for start in range(
            0,
            len(features),
            16,
        ):
            batch = tokenizer.pad(
                features[start : start + 16],
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if device == "cuda"
                else nullcontext()
            )
            with context:
                logits = model(**batch).logits
            all_probs.extend(
                torch.softmax(logits.float(), dim=-1).cpu().numpy()
            )
    results = []
    owners, weights, all_probs = (
        np.asarray(owners),
        np.asarray(weights),
        np.asarray(all_probs),
    )
    for i in range(len(texts)):
        mask = owners == i
        probs = np.average(
            all_probs[mask],
            axis=0,
            weights=weights[mask],
        )
        ranks = np.argsort(probs)
        chunk_classes = set(all_probs[mask].argmax(axis=1).tolist())
        results.append(
            {
                "label": LABELS[int(ranks[-1])],
                "p_negatif": float(probs[0]),
                "p_netral": float(probs[1]),
                "p_positif": float(probs[2]),
                "confidence": float(probs.max()),
                "margin": float(probs[ranks[-1]] - probs[ranks[-2]]),
                "positive_negative_chunk_conflict": 0 in chunk_classes
                and 2 in chunk_classes,
                **coverage[i],
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stop-at-utc",
        help="Optional ISO UTC deadline; default runtime limit is one hour",
    )
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    deadline = (
        datetime.fromisoformat(args.stop_at_utc).timestamp()
        if args.stop_at_utc
        else time.time() + 3600
    )
    torch.set_num_threads(4)
    out = ROOT / "outputs_context"
    out.mkdir(exist_ok=True)
    tokenizer, model, device, revision = load_teacher()
    print(
        "Teacher device:",
        device,
        "revision:",
        revision,
        flush=True,
    )
    smoke = [
        "FC11 crashes all the time",
        "Game is in Japan",
        "What's next?",
        "i crashed in the tree 10/10",
        "Beautiful graphics, but the constant crashes ruin the experience.",
        "Great racing physics and a beautiful map. I love this game!",
    ]
    smoke_df = pd.DataFrame(
        predict_reviews(
            smoke,
            tokenizer,
            model,
            device,
        )
    )
    smoke_df.insert(
        0,
        "text",
        smoke,
    )
    smoke_df.to_csv(out / "teacher_smoke.csv", index=False)
    print(
        smoke_df[["text", "label", "confidence"]].to_string(index=False),
        flush=True,
    )
    if args.smoke_only:
        return
    df = pd.read_csv(ROOT / "dataset.csv", dtype={"recommendationid": str})
    source_sha = hashlib.sha256(
        (ROOT / "dataset.csv").read_bytes()
    ).hexdigest()
    metadata = {
        "model_id": MODEL_ID,
        "revision": revision,
        "source_sha256": source_sha,
        "max_tokens_per_window": 256,
        "max_windows_per_review": 4,
        "aggregation": "token-count-weighted mean window probabilities",
        "device": device,
    }
    meta_path = out / "labeling_metadata.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for key in [
            "model_id",
            "revision",
            "source_sha256",
            "max_tokens_per_window",
            "max_windows_per_review",
        ]:
            assert metadata[key] == old[key], f"Cannot resume mismatched {key}"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    checkpoint = out / "labels_checkpoint.jsonl"
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["recommendationid"]] = row
    remaining = df.loc[~df.recommendationid.isin(done)].copy()
    started = time.monotonic()
    with checkpoint.open("a", encoding="utf-8") as handle:
        for start in range(
            0,
            len(remaining),
            32,
        ):
            if time.time() >= deadline:
                print(
                    "STOP: labeling time limit reached; checkpoint saved.",
                    flush=True,
                )
                break
            part = remaining.iloc[start : start + 32]
            predictions = predict_reviews(
                part.clean_text.tolist(),
                tokenizer,
                model,
                device,
            )
            for review_id, prediction in zip(
                part.recommendationid, predictions
            ):
                row = {"recommendationid": str(review_id), **prediction}
                handle.write(json.dumps(row) + "\n")
                done[str(review_id)] = row
            handle.flush()
            if (start // 32) % 4 == 0:
                print(
                    f"Labeled {len(done)}/{len(df)}; elapsed={time.monotonic()-started:.1f}s",
                    flush=True,
                )
    if len(done) != len(df):
        (out / "labeling_status.json").write_text(
            json.dumps(
                {"complete": False, "labeled": len(done), "required": len(df)},
                indent=2,
            )
        )
        return
    labels = pd.DataFrame(list(done.values()))
    merged = df.merge(
        labels,
        on="recommendationid",
        validate="one_to_one",
    )
    if (ROOT / "dataset_tiga_kelas.csv").exists():
        vader = pd.read_csv(
            ROOT / "dataset_tiga_kelas.csv", dtype={"recommendationid": str}
        )
    else:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        analyzer = SentimentIntensityAnalyzer()
        vader = df[["recommendationid"]].copy()
        vader["label_text"] = df.clean_text.map(
            lambda text: analyzer.polarity_scores(text)["compound"]
        ).map(
            lambda score: (
                "positif"
                if score >= 0.05
                else "negatif" if score <= -0.05 else "netral"
            )
        )
    merged = merged.merge(
        vader[["recommendationid", "label_text"]].rename(
            columns={"label_text": "label_vader"}
        ),
        on="recommendationid",
        validate="one_to_one",
    )
    merged["label_source"] = "local_roberta_weak_label_pending_audit"
    merged["needs_review"] = (
        merged.confidence.lt(0.60)
        | merged.margin.lt(0.20)
        | merged.partial_coverage
        | merged.positive_negative_chunk_conflict
    )
    merged["assistant_review_label"] = ""
    merged["human_review_label"] = ""
    merged.to_csv(
        ROOT / "dataset_context.csv",
        index=False,
        encoding="utf-8-sig",
    )
    samples = pd.concat(
        [
            g.sample(min(40, len(g)), random_state=42)
            for _, g in merged.groupby("label")
        ]
    )
    samples.to_csv(
        out / "audit_sample.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        **metadata,
        "complete": True,
        "samples": len(merged),
        "label_counts": merged.label.value_counts().to_dict(),
        "flagged_for_review": int(merged.needs_review.sum()),
        "partial_text_coverage": int(merged.partial_coverage.sum()),
        "vader_disagreements": int(merged.label.ne(merged.label_vader).sum()),
        "human_audit_completed": False,
        "warning": "Teacher-generated labels remain weak labels; test agreement is not human-validated accuracy.",
    }
    (out / "labeling_status.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
