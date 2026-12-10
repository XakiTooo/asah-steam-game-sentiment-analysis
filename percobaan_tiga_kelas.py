"""Pilot: three provisional text-polarity labels and one measured baseline.

Native Steam recommendations are preserved, never used as input features.
Accuracy against VADER labels is not accuracy against human ground truth.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent
CLASSES = ["negatif", "netral", "positif"]


def main():
    out = ROOT / "outputs_tiga_kelas"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "dataset.csv", dtype={"recommendationid": str})
    analyzer = SentimentIntensityAnalyzer()
    scores = pd.DataFrame(
        df.clean_text.map(analyzer.polarity_scores).tolist(), index=df.index
    )
    for col in ["neg", "neu", "pos", "compound"]:
        df[f"vader_{col}"] = scores[col]
    df["label_text"] = scores.compound.map(
        lambda x: (
            "positif" if x >= 0.05 else "negatif" if x <= -0.05 else "netral"
        )
    )
    df["label_text_source"] = "VADER_weak_label_pending_audit"
    df["mixed_signal_flag"] = scores.pos.ge(0.15) & scores.neg.ge(0.15)
    df["human_label"] = ""
    df["review_status"] = "pending"
    df.to_csv(
        ROOT / "dataset_tiga_kelas.csv",
        index=False,
        encoding="utf-8-sig",
    )
    samples = pd.concat(
        [
            g.sample(min(40, len(g)), random_state=42)
            for _, g in df.groupby("label_text")
        ]
    )
    samples[
        [
            "recommendationid",
            "clean_text",
            "label_native",
            "label_text",
            "vader_compound",
            "mixed_signal_flag",
            "human_label",
            "review_status",
        ]
    ].to_csv(
        out / "sampel_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    trainval, test = train_test_split(
        df,
        test_size=0.20,
        stratify=df.label_text,
        random_state=42,
    )
    train, val = train_test_split(
        trainval,
        test_size=0.125,
        stratify=trainval.label_text,
        random_state=42,
    )
    for left, right in [(train, val), (train, test), (val, test)]:
        assert not (set(left.dedup_key) & set(right.dedup_key))
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=25000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=700,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(train.clean_text, train.label_text)
    metrics = {}
    predictions = []
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        pred = model.predict(part.clean_text)
        metrics[name] = {
            "samples": len(part),
            "accuracy": float(accuracy_score(part.label_text, pred)),
            "macro_f1": float(
                f1_score(
                    part.label_text,
                    pred,
                    average="macro",
                )
            ),
            "classification_report": classification_report(
                part.label_text,
                pred,
                labels=CLASSES,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                part.label_text,
                pred,
                labels=CLASSES,
            ).tolist(),
        }
        rows = part[["recommendationid", "label_text"]].copy()
        rows["prediction"], rows["subset"] = pred, name
        predictions.append(rows)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    joblib.dump(model, out / "baseline_model.joblib")
    examples = [
        "Great driving physics and a beautiful map, I love this game!",
        "The game keeps crashing and the servers are terrible.",
        "The download size is 167 GB.",
        "Beautiful graphics, but the constant crashes ruin the experience.",
    ]
    pd.DataFrame(
        {"text": examples, "prediction": model.predict(examples)}
    ).to_csv(out / "inference.csv", index=False)
    report = {
        "status": "PILOT_WEAK_LABELS_NOT_SUBMISSION_READY",
        "samples": len(df),
        "label_counts": df.label_text.value_counts().to_dict(),
        "thresholds": {
            "positive_compound_min": 0.05,
            "negative_compound_max": -0.05,
        },
        "mixed_signal_flag_count": int(df.mixed_signal_flag.sum()),
        "neutral_with_mixed_signals": int(
            (df.label_text.eq("netral") & df.mixed_signal_flag).sum()
        ),
        "native_vs_text_crosstab": pd.crosstab(
            df.label_native, df.label_text
        ).to_dict(),
        "majority_baseline_test_accuracy": float(
            test.label_text.eq(train.label_text.mode()[0]).mean()
        ),
        "metrics": metrics,
        "limitations": [
            "VADER labels are provisional text polarity, not human ground truth.",
            "Low compound can include mixed sentiment; Mixed Steam summary is not used as a label.",
            "Language follows Steam metadata and needs sample audit.",
            "One baseline only; three experiments and deep learning are not done in this pilot.",
            "Do not treat agreement with automated labels as independently validated sentiment accuracy.",
        ],
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "samples": len(df),
                "label_counts": report["label_counts"],
                "mixed_signal_flag_count": report["mixed_signal_flag_count"],
                "metrics": {
                    k: {m: v[m] for m in ["accuracy", "macro_f1"]}
                    for k, v in metrics.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
