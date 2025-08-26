#!/usr/bin/env python3
import os
from typing import List

import pandas as pd


def _list_tag_cols(columns: List[str]) -> List[str]:
    return [c for c in columns if c.startswith("is_")]


def build_posts_unified(base_dir: str) -> pd.DataFrame:
    posts2_path = os.path.join(base_dir, "posts_merged_tagged.csv")
    likes_path = os.path.join(base_dir, "user_likes_tagged.csv")

    # Posts from the merged tagged file (source_id = 2)
    posts2 = pd.read_csv(posts2_path, low_memory=False)
    posts2["source_id"] = 2
    posts2["post_id"] = posts2["post_id"].astype(str)
    tag_cols2 = _list_tag_cols(posts2.columns.tolist())

    # Posts derived from user_likes_tagged (distinct liked_post_id) (source_id = 1)
    likes_df = pd.read_csv(likes_path, low_memory=False)
    # Keep only the columns we need to form an items table
    keep1 = [
        "liked_post_id",
        "post_content",
        "like_created_at",
    ] + _list_tag_cols(likes_df.columns.tolist())
    likes_df = likes_df[[c for c in keep1 if c in likes_df.columns]].copy()
    # Drop rows without a post id
    likes_df = likes_df[likes_df["liked_post_id"].notna()].copy()
    # If there are multiple rows per post, keep the most recent like_created_at
    if "like_created_at" in likes_df.columns:
        likes_df = likes_df.sort_values("like_created_at")
        likes_df = likes_df.drop_duplicates(subset=["liked_post_id"], keep="last")
    else:
        likes_df = likes_df.drop_duplicates(subset=["liked_post_id"], keep="first")

    posts1 = pd.DataFrame({
        "post_id": likes_df["liked_post_id"].astype(str),
        "text": likes_df.get("post_content"),
    })
    # Carry over tag columns if present
    tag_cols1 = _list_tag_cols(likes_df.columns.tolist())
    for c in tag_cols1:
        posts1[c] = likes_df[c]

    # Fill metrics/time columns to align with posts2 (exclude platform/url per request)
    for col in ["created_at", "days_ago", "likes", "comments", "shares"]:
        posts1[col] = pd.NA
    posts1["source_id"] = 1

    # Union columns across both sources
    all_cols = (
        set(posts2.columns.tolist()).union(posts1.columns.tolist())
    )
    # Build consistent column order (exclude platform and url)
    id_first = ["source_id", "post_id", "text", "created_at", "days_ago", "likes", "comments", "shares"]
    tag_cols_union = sorted([c for c in all_cols if c.startswith("is_")])
    ordered = [c for c in id_first if c in all_cols] + tag_cols_union

    posts1 = posts1.reindex(columns=ordered)
    posts2 = posts2.reindex(columns=ordered)

    unified = pd.concat([posts1, posts2], ignore_index=True)
    # Ensure platform/url are not present even if carried from source files
    for drop_col in ("platform", "url"):
        if drop_col in unified.columns:
            unified = unified.drop(columns=[drop_col])
    # Drop exact duplicate post rows if any (prefer keeping the richer source 2)
    unified = unified.sort_values(["post_id", "source_id"], ascending=[True, False])
    unified = unified.drop_duplicates(subset=["post_id", "source_id"], keep="first").reset_index(drop=True)
    return unified


def build_user_interactions(base_dir: str) -> pd.DataFrame:
    likes_path = os.path.join(base_dir, "user_likes_tagged.csv")
    likes_df = pd.read_csv(likes_path, low_memory=False)
    # Keep relevant columns
    cols = [
        "user_id",
        "bio",
        "headline",
        "liked_post_id",
        "like_created_at",
    ]
    likes_df = likes_df[[c for c in cols if c in likes_df.columns]].copy()
    likes_df = likes_df[likes_df["liked_post_id"].notna()].copy()
    likes_df["post_id"] = likes_df["liked_post_id"].astype(str)
    likes_df["like"] = 1

    # Sort by like_created_at so we keep the most recent user metadata
    if "like_created_at" in likes_df.columns:
        likes_df = likes_df.sort_values("like_created_at")
    # Coalesce multiple likes of same post by same user into one row
    likes_df = likes_df.drop_duplicates(subset=["user_id", "post_id"], keep="last")

    out = likes_df[["user_id", "post_id", "like", "bio", "headline"]].copy()
    return out.reset_index(drop=True)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    posts_unified = build_posts_unified(base_dir)
    posts_out = os.path.join(base_dir, "posts_unified.csv")
    posts_unified.to_csv(posts_out, index=False)

    interactions = build_user_interactions(base_dir)
    inter_out = os.path.join(base_dir, "user_interactions.csv")
    interactions.to_csv(inter_out, index=False)

    print(f"Wrote posts: {len(posts_unified)} rows -> {posts_out}")
    print(f"Wrote interactions: {len(interactions)} rows -> {inter_out}")
    if not posts_unified.empty:
        print("Posts columns:", ", ".join(posts_unified.columns.tolist()[:12]), "...")
    if not interactions.empty:
        print("Interactions columns:", ", ".join(interactions.columns.tolist()))


if __name__ == "__main__":
    main()


