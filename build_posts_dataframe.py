import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class PostRecord:
    platform: str
    post_id: str
    url: Optional[str]
    text: Optional[str]
    created_at: Optional[datetime]
    likes: Optional[int]
    comments: Optional[int]
    shares: Optional[int]


def parse_facebook_metadata(meta: Dict) -> PostRecord:
    post_id = str(meta.get("postId")) if meta.get("postId") is not None else None
    url = meta.get("url")
    text = meta.get("text")

    # Created time can be ISO string under "time" or a unix seconds under "timestamp"
    created_at: Optional[datetime] = None
    time_iso = meta.get("time")
    if isinstance(time_iso, str):
        try:
            created_at = datetime.fromisoformat(time_iso.replace("Z", "+00:00"))
        except Exception:
            created_at = None
    if created_at is None and meta.get("timestamp") is not None:
        try:
            created_at = datetime.fromtimestamp(int(meta["timestamp"]), tz=timezone.utc)
        except Exception:
            created_at = None

    engagement = meta.get("engagement") or {}
    likes = _to_int_safe(engagement.get("likes"))
    comments = _to_int_safe(engagement.get("comments"))
    shares = _to_int_safe(engagement.get("shares"))

    return PostRecord(
        platform="facebook",
        post_id=post_id or "",
        url=url,
        text=text,
        created_at=created_at,
        likes=likes,
        comments=comments,
        shares=shares,
    )


def parse_linkedin_metadata(meta: Dict, li_metrics_map: Optional[Dict[str, Dict[str, Optional[int]]]] = None) -> PostRecord:
    post_id = str(meta.get("postId")) if meta.get("postId") is not None else None
    url = meta.get("url")
    text = meta.get("text")

    created_at: Optional[datetime] = None
    posted_iso = meta.get("postedAtISO")
    if isinstance(posted_iso, str):
        try:
            created_at = datetime.fromisoformat(posted_iso.replace("Z", "+00:00"))
        except Exception:
            created_at = None
    if created_at is None and meta.get("postedAtTimestamp") is not None:
        # LinkedIn sample uses milliseconds
        try:
            ts_ms = int(meta["postedAtTimestamp"])
            created_at = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        except Exception:
            created_at = None

    # Pull engagement from cache map when available
    likes = _to_int_safe(meta.get("likes"))
    comments = _to_int_safe(meta.get("comments"))
    shares = _to_int_safe(meta.get("shares"))

    if li_metrics_map is not None:
        candidates: List[str] = []
        urn = meta.get("urn")
        if isinstance(urn, str) and urn:
            candidates.append(urn)
            # Also index by numeric id at the end of the URN
            try:
                candidates.append(urn.split(":")[-1])
            except Exception:
                pass
        if post_id:
            # Typical LinkedIn activity URN form
            candidates.append(f"urn:li:activity:{post_id}")
            candidates.append(post_id)

        # Some records may have shareUrn as well
        share_urn = meta.get("shareUrn")
        if isinstance(share_urn, str) and share_urn:
            candidates.append(share_urn)
            try:
                candidates.append(share_urn.split(":")[-1])
            except Exception:
                pass

        metrics: Optional[Dict[str, Optional[int]]] = None
        for key in candidates:
            if key in li_metrics_map:
                metrics = li_metrics_map[key]
                break
        if metrics:
            likes = metrics.get("likes", likes)
            comments = metrics.get("comments", comments)
            shares = metrics.get("shares", shares)

    return PostRecord(
        platform="linkedin",
        post_id=post_id or "",
        url=url,
        text=text,
        created_at=created_at,
        likes=likes,
        comments=comments,
        shares=shares,
    )


def _to_int_safe(value) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _read_json_file(path: str) -> Optional[Dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def scan_platform(root_dir: str, platform: str, li_metrics_map: Optional[Dict[str, Dict[str, Optional[int]]]] = None) -> List[PostRecord]:
    records: List[PostRecord] = []
    platform_dir = os.path.join(root_dir, platform)
    if not os.path.isdir(platform_dir):
        return records

    for entry in os.listdir(platform_dir):
        entry_path = os.path.join(platform_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        meta_path = os.path.join(entry_path, "metadata.json")
        meta = _read_json_file(meta_path)
        if not meta:
            continue
        if platform == "facebook":
            records.append(parse_facebook_metadata(meta))
        elif platform == "linkedin":
            records.append(parse_linkedin_metadata(meta, li_metrics_map=li_metrics_map))
    return records


def compute_days_ago(created_at: Optional[datetime], now_utc: datetime) -> Optional[float]:
    if created_at is None:
        return None
    delta = now_utc - created_at.astimezone(timezone.utc)
    return round(delta.total_seconds() / 86400.0, 3)


def build_dataframe(records: List[PostRecord]) -> pd.DataFrame:
    now_utc = datetime.now(timezone.utc)

    # Determine intersection of engagement metrics present across both platforms
    # We standardize on: likes, comments, shares — only keep columns that exist in both datasets.
    # We will check presence at least once per platform.
    platforms_present: Dict[str, Dict[str, bool]] = {
        "facebook": {"likes": False, "comments": False, "shares": False},
        "linkedin": {"likes": False, "comments": False, "shares": False},
    }
    for r in records:
        for key in ("likes", "comments", "shares"):
            if getattr(r, key) is not None:
                platforms_present[r.platform][key] = True

    common_metrics = [
        m for m in ("likes", "comments", "shares")
        if platforms_present["facebook"][m] and platforms_present["linkedin"][m]
    ]

    rows: List[Dict] = []
    for r in records:
        row = {
            "platform": r.platform,
            "post_id": r.post_id,
            "url": r.url,
            "text": r.text,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "days_ago": compute_days_ago(r.created_at, now_utc),
        }
        for m in common_metrics:
            row[m] = getattr(r, m)

        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by created_at descending when possible
    if not df.empty and "created_at" in df.columns:
        try:
            df["_created_at_ts"] = pd.to_datetime(df["created_at"], errors="coerce")
            df = df.sort_values("_created_at_ts", ascending=False).drop(columns=["_created_at_ts"])
        except Exception:
            pass

    # Reorder columns to put key identifiers first
    base_cols = ["platform", "post_id", "url", "text", "created_at", "days_ago"]
    metric_cols = [c for c in common_metrics if c in df.columns]
    ordered_cols = base_cols + metric_cols
    df = df[[c for c in ordered_cols if c in df.columns]]
    return df


def load_linkedin_cache_metrics(cache_path: str) -> Dict[str, Dict[str, Optional[int]]]:
    metrics_map: Dict[str, Dict[str, Optional[int]]] = {}
    if not os.path.isfile(cache_path):
        return metrics_map
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return metrics_map
        for item in data:
            if not isinstance(item, dict):
                continue
            urn = item.get("urn")
            num_likes = _to_int_safe(item.get("numLikes"))
            num_comments = _to_int_safe(item.get("numComments"))
            num_shares = _to_int_safe(item.get("numShares"))

            # Only index if any metric exists
            if num_likes is None and num_comments is None and num_shares is None:
                continue

            def _store(key: str):
                if not key:
                    return
                metrics_map[key] = {
                    "likes": num_likes,
                    "comments": num_comments,
                    "shares": num_shares,
                }

            if isinstance(urn, str) and urn:
                _store(urn)
                try:
                    _store(urn.split(":")[-1])
                except Exception:
                    pass

            share_urn = item.get("shareUrn")
            if isinstance(share_urn, str) and share_urn:
                _store(share_urn)
                try:
                    _store(share_urn.split(":")[-1])
                except Exception:
                    pass
    except Exception:
        return metrics_map
    return metrics_map


def main():
    root_dir = os.path.join(os.path.dirname(__file__), "post_data")
    li_cache_path = os.path.join(os.path.dirname(__file__), "linkedin_posts_cache.json")
    li_metrics_map = load_linkedin_cache_metrics(li_cache_path)
    all_records: List[PostRecord] = []
    for platform in ("facebook", "linkedin"):
        all_records.extend(scan_platform(root_dir, platform, li_metrics_map=li_metrics_map))

    df = build_dataframe(all_records)

    # Choose output path next to this script
    out_csv = os.path.join(os.path.dirname(__file__), "posts_merged.csv")
    df.to_csv(out_csv, index=False)

    # Print a brief summary
    print(f"Wrote {len(df)} rows to {out_csv}")
    # if not df.empty:
    #     print("Columns:", ", ".join(df.columns))
    #     print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()


