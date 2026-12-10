"""Evaluate the new ablation and reuse verified, unchanged base predictions.

Avoid a second expensive transformer pass. Reuse is allowed only when data,
split, model timestamps, prediction coverage, truth labels, and scores match.
A clean rerun that refits base models recomputes their predictions first.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import train_context as tc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"
NAME = "SVM_word_char_tfidf"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_paths():
    paths = {name: OUT / f"{name}.joblib" for name in tc.classical_models()}
    if (OUT / "TextCNN_best.pt").exists():
        paths["TextCNN_embedding"] = OUT / "TextCNN_best.pt"
    if (OUT / "DistilBERT_best/model.safetensors").exists():
        paths["DistilBERT_finetuned"] = (
            OUT / "DistilBERT_best/model.safetensors"
        )
    return paths


def cache_valid(parts, paths, require_fingerprint=True):
    files = [
        OUT / "metrics.json",
        OUT / "predictions.csv",
        OUT / "status.json",
    ]
    if not all(p.exists() for p in files):
        return False
    if require_fingerprint:
        verification = OUT / "verification.json"
        if not verification.exists():
            return False
        checked = json.loads(verification.read_text())
        if not checked.get("all_integrity_checks_pass"):
            return False
        if checked.get("dataset_sha256") != digest(
            ROOT / "dataset_context.csv"
        ):
            return False
        if checked.get("metrics_sha256") != digest(OUT / "metrics.json"):
            return False
        if checked.get("predictions_sha256") != digest(
            OUT / "predictions.csv"
        ):
            return False
        if any(
            checked.get("model_artifact_sha256", {}).get(name) != digest(path)
            for name, path in paths.items()
        ):
            return False
    stamp = (OUT / "metrics.json").stat().st_mtime
    if any(path.stat().st_mtime > stamp for path in paths.values()):
        return False
    metrics = json.loads((OUT / "metrics.json").read_text())
    predictions = pd.read_csv(
        OUT / "predictions.csv", dtype={"recommendationid": str}
    )
    full = pd.concat(
        [frame.assign(subset=subset) for subset, frame in parts.items()]
    )
    truth = full.set_index("recommendationid").label
    split = full.set_index("recommendationid").subset
    for name in paths:
        if name not in metrics:
            return False
        rows = predictions[predictions.scheme.eq(name)]
        if not rows.recommendationid.is_unique or set(
            rows.recommendationid
        ) != set(truth.index):
            return False
        if not rows.label.eq(rows.recommendationid.map(truth)).all():
            return False
        if not rows.subset.eq(rows.recommendationid.map(split)).all():
            return False
        for subset, part in rows.groupby("subset"):
            if (
                abs(
                    accuracy_score(part.label, part.predicted_label)
                    - metrics[name][subset]["accuracy"]
                )
                > 1e-10
            ):
                return False
            if (
                abs(
                    f1_score(
                        part.label,
                        part.predicted_label,
                        average="macro",
                    )
                    - metrics[name][subset]["macro_f1"]
                )
                > 1e-10
            ):
                return False
    return True


def evaluate_additional(model, parts):
    # load_splits already checked the exact dataset SHA against split metadata.
    paths = base_paths()
    reused = cache_valid(parts, paths)
    if not reused:
        print(
            "Base model artifacts changed or cache absent: recomputing base evaluation.",
            flush=True,
        )
        tc.evaluate(parts)
        assert cache_valid(
            parts,
            paths,
            require_fingerprint=False,
        )
    else:
        print(
            "Reusing verified predictions from unchanged base models:",
            list(paths),
            flush=True,
        )
    original_metrics = json.loads((OUT / "metrics.json").read_text())
    old_status = json.loads((OUT / "status.json").read_text())
    all_predictions = pd.read_csv(
        OUT / "predictions.csv", dtype={"recommendationid": str}
    )
    metrics = {name: original_metrics[name] for name in paths}
    base_predictions = all_predictions[
        all_predictions.scheme.isin(paths)
    ].copy()
    backup = OUT / "base_evaluation"
    backup.mkdir(exist_ok=True)
    (backup / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    base_predictions.to_csv(backup / "predictions.csv", index=False)
    provenance = {
        "verified_cache_reused": reused,
        "base_model_sha256": {n: digest(p) for n, p in paths.items()},
        "dataset_sha256": digest(ROOT / "dataset_context.csv"),
        "base_metrics_sha256": digest(backup / "metrics.json"),
        "base_predictions_sha256": digest(backup / "predictions.csv"),
        "checks": "unchanged model artifacts, exact split/truth/coverage, saved accuracy and macro F1 recomputed",
        "note": "Only new SVM predictions are computed when base cache checks pass; no scores are invented.",
    }
    (OUT / "reuse_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    additions = []
    metrics[NAME] = {}
    for subset, frame in parts.items():
        pred = model.predict(frame.clean_text)
        metrics[NAME][subset] = tc.metric_row(frame.label, pred)
        rows = frame[["recommendationid", "label"]].copy()
        rows["predicted_label"], rows["subset"], rows["scheme"] = (
            pred,
            subset,
            NAME,
        )
        additions.append(rows)
    predictions = pd.concat([base_predictions, *additions])
    predictions.to_csv(OUT / "predictions.csv", index=False)
    tc.save_json(OUT / "metrics.json", metrics)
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
            for name, scores in metrics.items()
        ]
    )
    summary.to_csv(OUT / "experiment_summary.csv", index=False)
    selected = max(metrics, key=lambda n: metrics[n]["validation"]["macro_f1"])
    status = {
        **old_status,
        "schemes": len(metrics),
        "selected_by_validation_macro_f1": selected,
        "all_three_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).sum() >= 3
        ),
        "at_least_three_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).sum() >= 3
        ),
        "at_least_one_test_at_least_85": bool(
            (summary.test_accuracy >= 0.85).any()
        ),
        "test_85_scheme_count": int((summary.test_accuracy >= 0.85).sum()),
        "one_train_and_test_above_92": bool(
            (
                (summary.train_accuracy > 0.92)
                & (summary.test_accuracy > 0.92)
            ).any()
        ),
    }
    tc.save_json(OUT / "status.json", status)
    if selected == NAME:
        inference = pd.read_csv(OUT / "inference.csv")
        inference["predicted_class"] = model.predict(inference.text)
        inference.to_csv(OUT / "inference.csv", index=False)
    else:
        assert selected == old_status["selected_by_validation_macro_f1"]
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(status, indent=2), flush=True)
    return summary
