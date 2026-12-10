"""Collect English Steam reviews directly using the documented public API.

No login/key needed. Run `python scraping.py --target 15000`; checkpoints
support resuming. Stop on rate limiting instead of bypassing it.
"""

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
APP_ID = 2483190
ENDPOINT = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
FIELDS = [
    "recommendationid",
    "language",
    "review",
    "timestamp_created",
    "timestamp_updated",
    "voted_up",
    "votes_up",
    "votes_funny",
    "steam_purchase",
    "received_for_free",
    "refunded",
]


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        type=int,
        default=15000,
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
    )
    args = parser.parse_args()
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    checkpoint = data_dir / "checkpoint.json"
    state = (
        json.loads(checkpoint.read_text(encoding="utf-8"))
        if checkpoint.exists()
        else {
            "appid": APP_ID,
            "cursor": "*",
            "reviews": [],
            "pages": 0,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if state["appid"] != APP_ID:
        raise ValueError("Checkpoint belongs to a different application")
    records = {r["recommendationid"]: r for r in state["reviews"]}
    session = requests.Session()
    session.headers["User-Agent"] = (
        "StudentSentimentResearch/1.0 (public-review-data)"
    )
    while len(records) < args.target:
        params = {
            "appid": APP_ID,
            "languages": ["english"],
            "filter": 1,
            "review_type": 0,
            "purchase_type": 1,
            "filter_offtopic_activity": True,
            "num_per_page": min(100, args.target - len(records)),
            "cursor": state["cursor"],
        }
        response = session.get(
            ENDPOINT,
            params={"input_json": json.dumps(params)},
            timeout=45,
        )
        if response.status_code == 429:
            state["stopped_reason"] = (
                "HTTP 429 rate limited; do not bypass or retry immediately"
            )
            break
        response.raise_for_status()
        payload = response.json()["response"]
        rows = payload.get("reviews", [])
        if not rows:
            state["stopped_reason"] = "No more reviews returned"
            break
        if "query_summary" not in state:
            state["query_summary"] = payload.get("query_summary", {})
        before = len(records)
        for row in rows:
            # Omit author identifiers and hardware; they are not model features.
            records[str(row["recommendationid"])] = {
                field: row.get(field, "") for field in FIELDS
            }
        next_cursor = payload.get("cursor")
        state["pages"] += 1
        state["reviews"] = list(records.values())
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        if (
            not next_cursor
            or next_cursor == state["cursor"]
            or len(records) == before
        ):
            state["stopped_reason"] = "Cursor repeated or no new IDs"
            atomic_json(checkpoint, state)
            break
        state["cursor"] = next_cursor
        atomic_json(checkpoint, state)
        if state["pages"] % 10 == 0:
            print(f"Pages={state['pages']} reviews={len(records)}", flush=True)
        time.sleep(max(0.5, args.delay))
    state["reviews"] = list(records.values())
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(checkpoint, state)
    raw_csv = data_dir / "reviews_raw.csv"
    with raw_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records.values())
    report = {k: v for k, v in state.items() if k not in {"reviews", "cursor"}}
    report.update(
        {
            "collected_reviews": len(records),
            "endpoint": ENDPOINT,
            "language_filter": "english",
            "sort_order": "recent",
            "purchase_filter": "all",
            "source": "Direct Python requests; not a pre-existing dataset",
            "raw_csv_sha256": hashlib.sha256(raw_csv.read_bytes()).hexdigest(),
        }
    )
    atomic_json(data_dir / "scraping_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
