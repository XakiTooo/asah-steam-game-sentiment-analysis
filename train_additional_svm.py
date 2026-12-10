"""Prospective feature ablation, decided from validation before test inspection."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from train_context import load_splits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"
NAME = "SVM_word_char_tfidf"
GRID = [0.1, 0.5, 1.0, 2.0]


def fit_additional():
    plan_path = OUT / "additional_svm_plan.json"
    if not plan_path.exists():
        assert not (
            OUT / "metrics.json"
        ).exists(), "Register this experiment before test results exist"
        plan = {
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "scheme": NAME,
            "reason": "Word-only SVM validation underperforms word+character Logistic Regression; test the feature extraction effect using the same SVM algorithm.",
            "C_grid": GRID,
            "class_weight_grid": ["balanced", None],
            "selection": "validation macro F1, then validation accuracy",
            "test_metrics_file_existed_at_registration": False,
            "test_data_used_for_parameter_selection": False,
        }
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    else:
        plan = json.loads(plan_path.read_text())
        assert plan["C_grid"] == GRID
    _, parts = load_splits()
    # These exact feature transformers were fitted on TRAIN only by the original
    # Logistic Regression experiment, before any test evaluation.
    features = joblib.load(OUT / "LogReg_word_char_tfidf.joblib").named_steps[
        "features"
    ]
    x_train = features.transform(parts["train"].clean_text)
    x_val = features.transform(parts["validation"].clean_text)
    best = None
    best_score = (-1.0, -1.0)
    rows = []
    chosen = None
    for c in GRID:
        for weighting in ["balanced", None]:
            classifier = LinearSVC(
                C=c,
                class_weight=weighting,
                random_state=42,
            )
            classifier.fit(x_train, parts["train"].label)
            prediction = classifier.predict(x_val)
            f1 = float(
                f1_score(
                    parts["validation"].label,
                    prediction,
                    average="macro",
                )
            )
            acc = float(accuracy_score(parts["validation"].label, prediction))
            row = {
                "C": c,
                "class_weight": weighting or "none",
                "validation_accuracy": acc,
                "validation_macro_f1": f1,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if (f1, acc) > best_score:
                best_score = (f1, acc)
                best = classifier
                chosen = row
    model = Pipeline([("features", features), ("classifier", best)])
    joblib.dump(model, OUT / f"{NAME}.joblib")
    pd.DataFrame(rows).to_csv(
        OUT / "additional_svm_validation_search.csv", index=False
    )
    (OUT / "additional_svm_selection.json").write_text(
        json.dumps(chosen, indent=2), encoding="utf-8"
    )
    print(
        "Selected from validation only:",
        json.dumps(chosen),
        flush=True,
    )
    return model, parts


if __name__ == "__main__":
    fit_additional()
