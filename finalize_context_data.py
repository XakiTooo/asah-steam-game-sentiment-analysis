"""Apply label-independent language/quality checks before any student split."""

import json
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_context"


def quality_flags(text):
    compact = "".join(str(text).split())
    latin = sum(
        c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in compact
    )
    alpha = sum(c.isalpha() for c in compact)
    flags = []
    if alpha > 30 and latin / alpha < 0.5:
        flags.append("mostly_non_latin_text")
    if len(compact) > 80 and alpha / max(1, len(compact)) < 0.25:
        flags.append("mostly_symbols")
    if (
        len(compact) > 30
        and max(compact.count(c) for c in set(compact)) / len(compact) > 0.8
    ):
        flags.append("character_repetition")
    return ";".join(flags)


def main():
    status = json.loads((OUT / "labeling_status.json").read_text())
    assert status["complete"], "Labeling is not complete"
    original = OUT / "all_labeled_context.csv"
    if original.exists():
        full = pd.read_csv(
            original,
            dtype={"recommendationid": str},
            float_precision="round_trip",
        )
    else:
        full = pd.read_csv(
            ROOT / "dataset_context.csv",
            dtype={"recommendationid": str},
            float_precision="round_trip",
        )
        full.to_csv(
            original,
            index=False,
            encoding="utf-8-sig",
        )
    full["text_quality_flags"] = full.clean_text.map(quality_flags)
    excluded = full.text_quality_flags.str.contains(
        "mostly_non_latin_text", regex=False
    )
    full.loc[excluded].to_csv(
        OUT / "excluded_non_english_script.csv",
        index=False,
        encoding="utf-8-sig",
    )
    final = full.loc[~excluded].copy()
    # Preserve expressive repetition and English opinions accompanied by art.
    # These are review flags, not exclusions chosen by accuracy or teacher score.
    final["needs_review"] = final.needs_review | final.text_quality_flags.ne(
        ""
    )
    final.to_csv(
        ROOT / "dataset_context.csv",
        index=False,
        encoding="utf-8-sig",
    )
    samples = pd.concat(
        [
            g.sample(min(40, len(g)), random_state=42)
            for _, g in final.groupby("label")
        ]
    )
    samples.to_csv(
        OUT / "audit_sample.csv",
        index=False,
        encoding="utf-8-sig",
    )
    status.update(
        {
            "source_labeled_samples": len(full),
            "samples": len(final),
            "excluded_obvious_non_english_script": int(excluded.sum()),
            "label_counts": final.label.value_counts().to_dict(),
            "flagged_for_review": int(final.needs_review.sum()),
            "partial_text_coverage": int(final.partial_coverage.sum()),
            "vader_disagreements": int(
                final.label.ne(final.label_vader).sum()
            ),
            "secondary_cleaning": "Before splits; exclude Unicode-letter ratio >50% non-Latin script with >30 alphabetic characters. Symbol/art/repetition flags retained for review.",
            "language_limit": "Steam metadata plus script check is not exhaustive language verification, especially for Latin-script languages.",
        }
    )
    (OUT / "labeling_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: status[k]
                for k in [
                    "samples",
                    "source_labeled_samples",
                    "excluded_obvious_non_english_script",
                    "label_counts",
                    "flagged_for_review",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
