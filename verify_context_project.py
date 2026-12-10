"""Check data/model/notebook consistency separately from grading targets."""

import hashlib
import json
import math
from pathlib import Path

import nbformat
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"
CLASSES = {"negatif", "netral", "positif"}


def main():
    checks = {}
    df = pd.read_csv(
        ROOT / "dataset_context.csv", dtype={"recommendationid": str}
    )
    original = pd.read_csv(
        ROOT / "dataset.csv", dtype={"recommendationid": str}
    )
    raw = pd.read_csv(
        ROOT / "data/reviews_raw.csv", dtype={"recommendationid": str}
    )
    checks["unique_ids"] = df.recommendationid.is_unique
    checks["unique_normalized_texts"] = df.dedup_key.is_unique
    checks["three_classes"] = set(df.label) == CLASSES
    checks["nonempty_text"] = bool(
        df.clean_text.notna().all() and df.clean_text.str.strip().ne("").all()
    )
    checks["all_ids_from_self_scraping"] = set(df.recommendationid) <= set(
        raw.recommendationid
    )
    checks["base_source_retained"] = set(df.recommendationid) <= set(
        original.recommendationid
    )
    meta = json.loads((OUT / "split_metadata.json").read_text())
    sha = hashlib.sha256(
        (ROOT / "dataset_context.csv").read_bytes()
    ).hexdigest()
    checks["dataset_hash_matches_training"] = sha == meta["dataset_sha256"]
    manifest = pd.read_csv(OUT / "split_manifest.csv", dtype=str)
    checks["split_covers_each_id_once"] = (
        manifest.recommendationid.is_unique
        and set(manifest.recommendationid) == set(df.recommendationid)
    )
    joined = df[["recommendationid", "dedup_key"]].merge(
        manifest,
        on="recommendationid",
        validate="one_to_one",
    )
    checks["no_normalized_text_crosses_subsets"] = bool(
        joined.groupby("dedup_key").subset.nunique().max() == 1
    )
    predictions = pd.read_csv(
        OUT / "predictions.csv", dtype={"recommendationid": str}
    )
    metrics = json.loads((OUT / "metrics.json").read_text())
    scores_ok = True
    coverage_ok = True
    truth_ok = True
    true = df.set_index("recommendationid").label
    splits = manifest.set_index("recommendationid").subset
    for scheme, rows in predictions.groupby("scheme"):
        coverage_ok &= rows.recommendationid.is_unique and set(
            rows.recommendationid
        ) == set(df.recommendationid)
        truth_ok &= bool(rows.label.eq(rows.recommendationid.map(true)).all())
        truth_ok &= bool(
            rows.subset.eq(rows.recommendationid.map(splits)).all()
        )
        for subset, part in rows.groupby("subset"):
            scores_ok &= math.isclose(
                accuracy_score(part.label, part.predicted_label),
                metrics[scheme][subset]["accuracy"],
                abs_tol=1e-10,
            )
            scores_ok &= math.isclose(
                f1_score(
                    part.label,
                    part.predicted_label,
                    average="macro",
                ),
                metrics[scheme][subset]["macro_f1"],
                abs_tol=1e-10,
            )
    checks["all_models_predict_same_split_rows"] = bool(coverage_ok)
    checks["prediction_truth_matches_saved_labels"] = bool(truth_ok)
    checks["metrics_match_predictions"] = bool(scores_ok)
    nb = nbformat.read(ROOT / "pelatihan_forza_tiga_kelas.ipynb", 4)
    nbformat.validate(nb)
    codes = [c for c in nb.cells if c.cell_type == "code"]
    checks["all_code_cells_executed"] = all(
        c.execution_count is not None for c in codes
    )
    checks["notebook_has_no_error_outputs"] = not any(
        o.output_type == "error" for c in codes for o in c.outputs
    )
    inference = pd.read_csv(OUT / "inference.csv")
    checks["categorical_inference_saved"] = bool(
        len(inference) > 0 and inference.predicted_class.isin(CLASSES).all()
    )
    status = json.loads((OUT / "status.json").read_text())
    model_hashes = {}
    for name in metrics:
        artifact = (
            OUT / "TextCNN_best.pt"
            if name == "TextCNN_embedding"
            else (
                OUT / "DistilBERT_best/model.safetensors"
                if name == "DistilBERT_finetuned"
                else OUT / f"{name}.joblib"
            )
        )
        if artifact.exists():
            model_hashes[name] = hashlib.sha256(
                artifact.read_bytes()
            ).hexdigest()
    checks["status_matches_dataset_count"] = status["samples"] == len(df)
    checks["status_matches_scheme_count"] = (
        status["schemes"] == predictions.scheme.nunique()
    )
    checks["selected_using_validation"] = status[
        "selected_by_validation_macro_f1"
    ] == max(metrics, key=lambda n: metrics[n]["validation"]["macro_f1"])
    report = {
        "integrity_checks": {k: bool(v) for k, v in checks.items()},
        "all_integrity_checks_pass": all(checks.values()),
        "dataset_sha256": sha,
        "samples": len(df),
        "raw_samples": len(raw),
        "model_artifact_sha256": model_hashes,
        "metrics_sha256": hashlib.sha256(
            (OUT / "metrics.json").read_bytes()
        ).hexdigest(),
        "predictions_sha256": hashlib.sha256(
            (OUT / "predictions.csv").read_bytes()
        ).hexdigest(),
        "minimum_3000": len(df) >= 3000,
        "minimum_10000": len(df) >= 10000,
        "measured_status": status,
        "warning": "Integrity and teacher-label test scores do not certify human label correctness or a reviewer grade.",
    }
    (OUT / "verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
