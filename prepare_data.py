"""Prepare review text and native recommendation labels; no trained model yet."""

import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text)))
    text = re.sub(
        r"\[/?(?:b|i|u|strike|h[1-3]|list|olist|quote|code|spoiler|noparse)(?:=[^\]]*)?\]",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"https?://\S+",
        " ",
        text,
    )
    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


def main():
    raw = pd.read_csv(ROOT / "data/reviews_raw.csv", dtype=str).fillna("")
    df = raw.copy()
    df["clean_text"] = df.review.map(clean)
    df["dedup_key"] = (
        df.clean_text.str.casefold()
        .str.replace(
            r"[^\w\s]",
            "",
            regex=True,
        )
        .str.replace(
            r"\s+",
            " ",
            regex=True,
        )
        .str.strip()
    )
    df["exclusion_reason"] = ""
    df.loc[df.language.ne("english"), "exclusion_reason"] = "not_steam_english"
    df.loc[
        df.clean_text.map(lambda t: len(re.findall(r"[A-Za-z]", t))).lt(3),
        "exclusion_reason",
    ] = "empty_or_too_little_alphabetic_text"
    duplicate = df.duplicated("recommendationid") | df.duplicated("dedup_key")
    df.loc[duplicate, "exclusion_reason"] = "duplicate_id_or_normalized_text"
    accepted = df.loc[df.exclusion_reason.eq("")].copy()
    accepted["label_native"] = accepted.voted_up.str.casefold().map(
        {"true": "positif", "false": "negatif"}
    )
    assert (
        accepted.label_native.notna().all()
    ), "Unexpected recommendation value"
    assert accepted.recommendationid.is_unique and accepted.dedup_key.is_unique
    accepted["label_source"] = "steam_player_recommendation_binary"
    accepted.to_csv(
        ROOT / "dataset.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df.loc[df.exclusion_reason.ne("")].to_csv(
        ROOT / "data/excluded_reviews.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "raw_reviews": len(raw),
        "clean_unique_reviews": len(accepted),
        "class_counts_native": accepted.label_native.value_counts().to_dict(),
        "exclusions": df.loc[df.exclusion_reason.ne(""), "exclusion_reason"]
        .value_counts()
        .to_dict(),
        "at_least_3000": len(accepted) >= 3000,
        "at_least_10000": len(accepted) >= 10000,
        "language_basis": "Steam API english filter and language field; not independent language audit",
        "neutral_class": "Not supplied by Steam; would require separate text labeling",
        "model_status": "Not trained; no accuracy claim",
    }
    (ROOT / "data/data_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
