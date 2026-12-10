"""Independent student models trained only on self-scraped review text.

Three schemes: word TF-IDF/SVM, word+character TF-IDF/LogReg, learned
embedding/TextCNN. Teacher scores and Steam recommendations are NEVER features.
Validation selects CNN epoch; final test is evaluated after all configurations
are fixed. Labels are model-generated and still require human validation.
"""

import argparse
import copy
import hashlib
import json
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"
CLASSES = ["negatif", "netral", "positif"]
SEED = 42
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]", re.I)


def tokens(text):
    return TOKEN_RE.findall(str(text).lower())


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_splits():
    data_path = ROOT / "dataset_context.csv"
    data = pd.read_csv(data_path, dtype={"recommendationid": str})
    assert data.recommendationid.is_unique and data.dedup_key.is_unique
    assert set(data.label) == set(CLASSES)
    sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    split_path = OUT / "split_manifest.csv"
    meta_path = OUT / "split_metadata.json"
    if split_path.exists():
        assert (
            json.loads(meta_path.read_text())["dataset_sha256"] == sha
        ), "Dataset changed; preserve old experiment before creating new splits"
        manifest = pd.read_csv(split_path, dtype={"recommendationid": str})
        data = data.merge(
            manifest[["recommendationid", "subset"]],
            on="recommendationid",
            validate="one_to_one",
        )
    else:
        trainval, test = train_test_split(
            data,
            test_size=0.2,
            stratify=data.label,
            random_state=SEED,
        )
        train, val = train_test_split(
            trainval,
            test_size=0.125,
            stratify=trainval.label,
            random_state=SEED,
        )
        data = pd.concat(
            [
                train.assign(subset="train"),
                val.assign(subset="validation"),
                test.assign(subset="test"),
            ]
        )
        data[["recommendationid", "label", "subset"]].to_csv(
            split_path, index=False
        )
        save_json(
            meta_path,
            {
                "dataset_sha256": sha,
                "seed": SEED,
                "fractions": {"train": 0.7, "validation": 0.1, "test": 0.2},
                "features": "clean_text only; no recommendation, confidence, teacher probabilities, IDs, or metadata",
            },
        )
    parts = {
        name: data.loc[data.subset.eq(name)].copy()
        for name in ["train", "validation", "test"]
    }
    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        assert not (set(parts[a].dedup_key) & set(parts[b].dedup_key))
        assert not (
            set(parts[a].recommendationid) & set(parts[b].recommendationid)
        )
    return data, parts


def classical_models():
    return {
        "SVM_word_tfidf": Pipeline(
            [
                (
                    "features",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=40000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "LogReg_word_char_tfidf": Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    max_features=25000,
                                    min_df=2,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    max_features=30000,
                                    min_df=3,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=4.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


class ReviewDataset(Dataset):
    def __init__(self, frame, vocab, max_words=384):
        self.ids = []
        for text in frame.clean_text:
            words = tokens(text)
            if len(words) > max_words:
                words = words[: max_words // 2] + words[-max_words // 2 :]
            self.ids.append([vocab.get(w, 1) for w in words] or [1])
        self.y = [CLASSES.index(label) for label in frame.label]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.ids[index], self.y[index]


def collate(batch):
    lengths = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    padded = torch.zeros(
        (len(batch), max(5, int(lengths.max()))), dtype=torch.long
    )
    for i, (seq, _) in enumerate(batch):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return (
        padded,
        lengths,
        torch.tensor([x[1] for x in batch], dtype=torch.long),
    )


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size,
            128,
            padding_idx=0,
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    128,
                    96,
                    k,
                )
                for k in [3, 4, 5]
            ]
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(288, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, ids, lengths):
        emb = self.embedding(ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            hidden = torch.relu(conv(emb))
            valid = (lengths - conv.kernel_size[0] + 1).clamp(min=1)
            mask = (
                torch.arange(hidden.shape[-1], device=hidden.device)[None, :]
                >= valid[:, None]
            )
            hidden = hidden.masked_fill(mask[:, None, :], -1e4)
            pooled.append(hidden.max(dim=-1).values)
        return self.head(torch.cat(pooled, dim=1))


def cnn_predict(model, frame, vocab, device):
    loader = DataLoader(
        ReviewDataset(frame, vocab),
        batch_size=64,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )
    model.eval()
    pred = []
    with torch.inference_mode():
        for ids, lengths, _ in loader:
            logits = model(ids.to(device), lengths.to(device))
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
    return [CLASSES[i] for i in pred]


def train_cnn(parts, deadline):
    counts = Counter(
        w for text in parts["train"].clean_text for w in tokens(text)
    )
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, count in counts.most_common(25000):
        if count >= 2:
            vocab[word] = len(vocab)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TextCNN(len(vocab)).to(device)
    loader = DataLoader(
        ReviewDataset(parts["train"], vocab),
        batch_size=64,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )
    freq = parts["train"].label.value_counts()
    weights = torch.tensor(
        [len(parts["train"]) / (3 * freq[label]) for label in CLASSES],
        device=device,
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0015,
        weight_decay=0.001,
    )
    best_f1 = -1.0
    stale = 0
    history = []
    for epoch in range(1, 13):
        model.train()
        total_loss = 0.0
        seen = 0
        for ids, lengths, y in loader:
            if time.time() >= deadline:
                print(
                    "STOP: training deadline reached; best completed epoch remains saved",
                    flush=True,
                )
                return history
            ids, lengths, y = ids.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids, lengths), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            seen += len(y)
        pred = cnn_predict(
            model,
            parts["validation"],
            vocab,
            device,
        )
        val_f1 = float(
            f1_score(
                parts["validation"].label,
                pred,
                average="macro",
            )
        )
        val_acc = float(accuracy_score(parts["validation"].label, pred))
        row = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "validation_accuracy": val_acc,
            "validation_macro_f1": val_f1,
        }
        history.append(row)
        save_json(OUT / "cnn_history.json", history)
        print(
            "CNN",
            json.dumps(row),
            flush=True,
        )
        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            stale = 0
            cpu_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    "state_dict": cpu_state,
                    "vocab": vocab,
                    "epoch": epoch,
                    "validation_macro_f1": val_f1,
                    "architecture": "Embedding128-Conv96x(3,4,5)-Dense128-Dense64-Softmax3",
                },
                OUT / "TextCNN_best.pt",
            )
        else:
            stale += 1
            if stale >= 4:
                break
    return history


def metric_row(truth, pred):
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(
            f1_score(
                truth,
                pred,
                average="macro",
            )
        ),
        "classification_report": classification_report(
            truth,
            pred,
            labels=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            truth,
            pred,
            labels=CLASSES,
        ).tolist(),
    }


class BertReviewDataset(Dataset):
    def __init__(self, frame, tokenizer, max_tokens=192):
        self.rows = []
        for row in frame.itertuples():
            ids = tokenizer.encode(
                str(row.clean_text),
                add_special_tokens=False,
                verbose=False,
            )
            available = max_tokens - 2
            if len(ids) > available:
                ids = (
                    ids[: available // 2]
                    + ids[-(available - available // 2) :]
                )
            ids = tokenizer.build_inputs_with_special_tokens(ids)
            assert len(ids) <= max_tokens
            self.rows.append(
                {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": CLASSES.index(row.label),
                }
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def bert_predict(model, frame, tokenizer, device):
    from transformers import DataCollatorWithPadding

    loader = DataLoader(
        BertReviewDataset(frame, tokenizer),
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
    )
    model.eval()
    pred = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=device == "cuda",
            ):
                logits = model(**batch).logits
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
    return [CLASSES[i] for i in pred]


def train_distilbert(parts, deadline):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )
    import math

    path_file = ROOT / "data/student_model_path.txt"
    if not path_file.exists():
        print(
            "Optional DistilBERT skipped: base weights not downloaded",
            flush=True,
        )
        return
    # Leave enough time to finish at least one epoch and preserve checkpoints.
    if deadline - time.time() < 900:
        print(
            "Optional DistilBERT skipped: less than 15 minutes remain",
            flush=True,
        )
        return
    path = path_file.read_text(encoding="utf-8").strip()
    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=3,
        id2label=dict(enumerate(CLASSES)),
        label2id={v: k for k, v in enumerate(CLASSES)},
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    # Freeze early language layers to respect this laptop's compute/time budget.
    # This choice is based on hardware timing, not on held-out test scores.
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False
    for layer in model.distilbert.transformer.layer[-2:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    loader = DataLoader(
        BertReviewDataset(parts["train"], tokenizer),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
    )
    freq = parts["train"].label.value_counts()
    weights = torch.tensor(
        [len(parts["train"]) / (3 * freq[c]) for c in CLASSES],
        device=device,
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=2e-5,
        weight_decay=0.01,
    )
    print(
        "DistilBERT trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        flush=True,
    )
    epochs = 2
    accumulation = 1
    total_steps = math.ceil(len(loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(0.1 * total_steps),
        total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            if time.time() >= deadline:
                print(
                    "STOP: DistilBERT deadline reached; best completed epoch is preserved",
                    flush=True,
                )
                return history
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=device == "cuda",
            ):
                logits = model(**batch).logits
            loss = criterion(logits.float(), y)
            group_size = min(
                accumulation,
                len(loader) - (step // accumulation) * accumulation,
            )
            scaler.scale(loss / group_size).backward()
            loss_sum += float(loss.detach()) * len(y)
            seen += len(y)
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0:
                save_json(
                    OUT / "distilbert_progress.json",
                    {
                        "epoch": epoch,
                        "batch": step + 1,
                        "batches": len(loader),
                        "loss": loss_sum / seen,
                    },
                )
                print(
                    f"DistilBERT epoch={epoch} batch={step+1}/{len(loader)} loss={loss_sum/seen:.4f}",
                    flush=True,
                )
        pred = bert_predict(
            model,
            parts["validation"],
            tokenizer,
            device,
        )
        val_f1 = float(
            f1_score(
                parts["validation"].label,
                pred,
                average="macro",
            )
        )
        val_acc = float(accuracy_score(parts["validation"].label, pred))
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "validation_accuracy": val_acc,
            "validation_macro_f1": val_f1,
        }
        history.append(row)
        save_json(OUT / "distilbert_history.json", history)
        print(
            "DistilBERT validation",
            json.dumps(row),
            flush=True,
        )
        if val_f1 > best:
            best = val_f1
            model.save_pretrained(
                OUT / "DistilBERT_best", safe_serialization=True
            )
            tokenizer.save_pretrained(OUT / "DistilBERT_best")
            save_json(
                OUT / "DistilBERT_best/training_selection.json",
                {
                    "epoch": epoch,
                    "validation_macro_f1": val_f1,
                    "features": "review text only; head-tail max192 WordPiece tokens",
                    "base": "distilbert/distilbert-base-uncased",
                    "trainable": "last two transformer blocks and new classification head; earlier layers frozen",
                },
            )
    return history


def train(parts, deadline):
    progress = {}
    search_rows = []
    selections = {}
    for name, model in classical_models().items():
        if time.time() >= deadline:
            break
        best_model = None
        best_score = (-1.0, -1.0)
        values = [0.5, 1.0, 2.0] if name.startswith("SVM") else [1.0, 4.0]
        for c in values:
            for weighting in ["balanced", None]:
                if time.time() >= deadline:
                    break
                candidate = clone(model).set_params(
                    classifier__C=c, classifier__class_weight=weighting
                )
                print(
                    "Fitting",
                    name,
                    "C=",
                    c,
                    "class_weight=",
                    weighting,
                    flush=True,
                )
                candidate.fit(parts["train"].clean_text, parts["train"].label)
                measured = metric_row(
                    parts["validation"].label,
                    candidate.predict(parts["validation"].clean_text),
                )
                row = {
                    "scheme": name,
                    "C": c,
                    "class_weight": weighting or "none",
                    "validation_accuracy": measured["accuracy"],
                    "validation_macro_f1": measured["macro_f1"],
                }
                search_rows.append(row)
                pd.DataFrame(search_rows).to_csv(
                    OUT / "validation_search.csv", index=False
                )
                print(
                    "Validation candidate",
                    json.dumps(row),
                    flush=True,
                )
                score = (measured["macro_f1"], measured["accuracy"])
                if score > best_score:
                    best_score = score
                    best_model = candidate
                    progress[name] = measured
                    selections[name] = {
                        "C": c,
                        "class_weight": weighting,
                        "selected_on": "validation_macro_f1_then_accuracy",
                    }
        if best_model is None:
            break
        joblib.dump(best_model, OUT / f"{name}.joblib")
        save_json(OUT / "validation_progress.json", progress)
        save_json(OUT / "validation_selection.json", selections)
        print(
            "Validation",
            name,
            progress[name]["accuracy"],
            progress[name]["macro_f1"],
            flush=True,
        )
    if time.time() < deadline:
        train_cnn(parts, deadline)
    if time.time() < deadline:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        train_distilbert(parts, deadline)


def evaluate(parts):
    models = {
        name: joblib.load(OUT / f"{name}.joblib")
        for name in classical_models()
        if (OUT / f"{name}.joblib").exists()
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = OUT / "TextCNN_best.pt"
    if checkpoint.exists():
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        cnn = TextCNN(len(state["vocab"]))
        cnn.load_state_dict(state["state_dict"])
        cnn.to(device).eval()
    has_bert = (OUT / "DistilBERT_best/model.safetensors").exists()
    if has_bert:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        bert_tokenizer = AutoTokenizer.from_pretrained(
            OUT / "DistilBERT_best", local_files_only=True
        )
        bert = (
            AutoModelForSequenceClassification.from_pretrained(
                OUT / "DistilBERT_best",
                local_files_only=True,
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
    results = {}
    predictions = []
    names = (
        list(models)
        + (["TextCNN_embedding"] if checkpoint.exists() else [])
        + (["DistilBERT_finetuned"] if has_bert else [])
    )
    for name in names:
        results[name] = {}
        for subset, frame in parts.items():
            pred = (
                cnn_predict(
                    cnn,
                    frame,
                    state["vocab"],
                    device,
                )
                if name == "TextCNN_embedding"
                else (
                    bert_predict(
                        bert,
                        frame,
                        bert_tokenizer,
                        device,
                    )
                    if name == "DistilBERT_finetuned"
                    else models[name].predict(frame.clean_text)
                )
            )
            results[name][subset] = metric_row(frame.label, pred)
            rows = frame[["recommendationid", "label"]].copy()
            rows["predicted_label"], rows["subset"], rows["scheme"] = (
                pred,
                subset,
                name,
            )
            predictions.append(rows)
        print(
            "Measured",
            name,
            {s: round(m["accuracy"], 4) for s, m in results[name].items()},
            flush=True,
        )
    save_json(OUT / "metrics.json", results)
    pd.concat(predictions).to_csv(OUT / "predictions.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "scheme": name,
                **{
                    f"{s}_{k}": v[k]
                    for s, v in scores.items()
                    for k in ["accuracy", "macro_f1"]
                },
            }
            for name, scores in results.items()
        ]
    )
    summary.to_csv(OUT / "experiment_summary.csv", index=False)
    chosen = max(results, key=lambda n: results[n]["validation"]["macro_f1"])
    sample_texts = [
        "Great racing physics and a beautiful map. I love this game!",
        "FC11 crashes all the time",
        "Game is in Japan",
        "What's next?",
        "Beautiful graphics, but the constant crashes ruin the experience.",
    ]
    frame = pd.DataFrame(
        {"clean_text": sample_texts, "label": ["netral"] * len(sample_texts)}
    )
    inference = (
        cnn_predict(
            cnn,
            frame,
            state["vocab"],
            device,
        )
        if chosen == "TextCNN_embedding"
        else (
            bert_predict(
                bert,
                frame,
                bert_tokenizer,
                device,
            )
            if chosen == "DistilBERT_finetuned"
            else models[chosen].predict(sample_texts)
        )
    )
    pd.DataFrame({"text": sample_texts, "predicted_class": inference}).to_csv(
        OUT / "inference.csv", index=False
    )
    status = {
        "status": "EXPERIMENT_WITH_CONTEXT_WEAK_LABELS",
        "samples": sum(len(x) for x in parts.values()),
        "schemes": len(results),
        "selected_by_validation_macro_f1": chosen,
        "all_three_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).sum() >= 3
        ),
        "at_least_three_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).sum() >= 3
        ),
        "test_85_scheme_count": int((summary.test_accuracy >= 0.85).sum()),
        "at_least_one_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).any()
        ),
        "one_train_and_test_above_92": bool(
            (
                (summary.train_accuracy > 0.92)
                & (summary.test_accuracy > 0.92)
            ).any()
        ),
        "majority_baseline_test_accuracy": float(
            parts["test"].label.eq(parts["train"].label.mode()[0]).mean()
        ),
        "human_validated": False,
        "limitation": "Metrics measure agreement with a pretrained labeler, not independently human-validated sentiment accuracy.",
    }
    save_json(OUT / "status.json", status)
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(status, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["train", "evaluate", "all"],
        default="all",
    )
    parser.add_argument(
        "--stop-at-utc",
        help="Optional ISO UTC deadline; default runtime limit is one hour",
    )
    args = parser.parse_args()
    deadline = (
        datetime.fromisoformat(args.stop_at_utc).timestamp()
        if args.stop_at_utc
        else time.time() + 3600
    )
    OUT.mkdir(exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    _, parts = load_splits()
    if args.stage in ["train", "all"]:
        train(parts, deadline)
    if args.stage in ["evaluate", "all"] and time.time() < deadline:
        evaluate(parts)


if __name__ == "__main__":
    main()
