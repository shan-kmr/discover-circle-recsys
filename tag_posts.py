#!/usr/bin/env python3
import argparse
import re
import sys
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import pandas as pd


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Replace URLs and handles to reduce noise
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"@[\w_]+", " ", text)
    # Collapse punctuation to spaces
    text = re.sub(r"[^a-z0-9\s\-\&]", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_category_keywords() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Returns:
      leaf_to_keywords: mapping of leaf category_slug -> list of keyword phrases
      group_to_children: mapping of group category_slug -> list of leaf category_slugs
    """

    # Helper to slugify category names to safe column names
    def slug(name: str) -> str:
        name = name.strip().lower()
        name = name.replace("&", "and")
        name = re.sub(r"[^a-z0-9]+", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return name

    # Define taxonomy with leaf nodes and their indicative keywords/phrases
    taxonomy = {
        "Learn new tech skills": {
            "Design": [
                "design", "ui", "ux", "product design", "figma", "sketch", "wireframe",
                "prototype", "typography", "visual design", "user research", "usability",
            ],
            "Coding": [
                "coding", "programming", "code", "developer", "algorithm", "refactor", "debug",
                "leetcode", "compile", "runtime", "syntax", "unit test", "repository", "git",
            ],
            "Software": [
                "software", "software engineering", "backend", "frontend", "api", "microservice",
                "microservices", "framework", "devops", "ci cd", "cicd", "kubernetes", "docker",
                "orchestration", "cloud", "serverless", "sdk",
            ],
            "Hardware": [
                "hardware", "electronics", "arduino", "raspberry pi", "pcb", "microcontroller",
                "cpu", "gpu", "chip", "semiconductor", "robotics", "fpga",
            ],
            "AI": [
                "ai", "artificial intelligence", "machine learning", "ml", "deep learning",
                "neural network", "transformer", "gpt", "llm", "stable diffusion", "computer vision",
                "nlp", "embedding", "rag", "fine tune", "prompt", "agentic",
            ],
        },
        "Keep up with trends": {
            "Emerging technology": [
                "web3", "blockchain", "quantum", "crypto", "metaverse", "ar", "vr", "xr",
                "biotech", "nanotech", "space tech", "5g", "6g", "edge ai",
            ],
            "New scientific discoveries": [
                "discovery", "study finds", "researchers", "scientists", "published", "preprint",
                "breakthrough", "journal", "peer reviewed", "arxiv", "nature", "science",
            ],
            "Digital culture and online trends": [
                "meme", "viral", "trending", "influencer", "tiktok", "instagram", "reddit",
                "digital culture", "internet trend", "social media trend",
            ],
        },
        "Get creative": {
            "Visual arts": [
                "art", "illustration", "painting", "drawing", "graphic design", "photography",
                "visual", "gallery", "canvas", "watercolor",
            ],
            "Performing arts": [
                "theater", "theatre", "dance", "music performance", "concert", "opera", "acting",
                "performance", "stage",
            ],
            "DIY projects": [
                "diy", "maker", "how to build", "tutorial", "craft", "woodworking", "3d print",
                "project", "homemade",
            ],
        },
        "Explore science": {
            "Psychology and human behavior": [
                "psychology", "behavior", "cognitive", "therapy", "mental model", "bias",
                "attachment", "parenting", "human behavior", "nervous system",
            ],
            "Physics, math and hard sciences": [
                "physics", "math", "mathematics", "astronomy", "chemistry", "biology", "equation",
                "theorem", "experiment", "particle", "quantum mechanics",
            ],
            "Social sciences and world issues": [
                "economics", "sociology", "politics", "policy", "geopolitics", "inequality",
                "world issues", "society", "democracy",
            ],
        },
        "Travel and explore": {
            "New places": [
                "travel", "trip", "destination", "city guide", "itinerary", "backpacking",
                "adventure", "beach", "mountain", "road trip",
            ],
            "New cultures": [
                "culture", "cultural", "tradition", "local customs", "heritage",
            ],
            "New experiences": [
                "experience", "bucket list", "try", "first time", "adventure", "explore",
            ],
        },
        "Enjoy food & cooking": {
            "New recipes": [
                "recipe", "ingredients", "cook", "bake", "step by step", "servings", "oven",
            ],
            "Global cuisines": [
                "cuisine", "italian", "mexican", "indian", "japanese", "thai", "chinese",
                "korean", "french", "mediterranean", "greek", "spanish",
            ],
            "Cooking skills": [
                "knife skills", "saute", "grill", "sear", "technique", "temper", "simmer",
                "marinate", "mise en place",
            ],
        },
        "Get fit": {
            "Strength training": [
                "strength", "hypertrophy", "weights", "barbell", "squat", "deadlift", "bench",
                "lift", "progressive overload",
            ],
            "Endurance and cardio": [
                "run", "running", "marathon", "cardio", "cycling", "swim", "zone 2", "aerobic",
            ],
            "Movement and flexibility": [
                "mobility", "stretch", "yoga", "flexibility", "pilates",
            ],
            "Sports": [
                "football", "soccer", "basketball", "tennis", "golf", "nba", "nfl", "mlb",
                "nhl", "cricket",
            ],
        },
        "Eat healthier": {
            "Nutrition": [
                "nutrition", "macros", "protein", "carbs", "carbohydrate", "fat", "micronutrients",
                "fiber",
            ],
            "Meal planning": [
                "meal prep", "meal plan", "grocery list", "batch cook", "prep day",
            ],
            "Healthy eating habits": [
                "healthy eating", "diet", "sugar", "processed", "calories", "portion",
            ],
        },
        "Boost mental health": {
            "Stress and anxiety": [
                "stress", "anxiety", "overwhelmed", "panic", "stressed",
            ],
            "Mindfulness and meditation": [
                "mindfulness", "meditation", "breathwork", "breathing", "present", "mindful",
            ],
            "Resilience and mindset": [
                "mindset", "resilience", "grit", "growth mindset", "self talk", "self-talk",
            ],
            "Sleep and recovery": [
                "sleep", "insomnia", "circadian", "recovery", "rest", "sleep hygiene",
            ],
        },
        "Grow wealth": {
            "Investing": [
                "invest", "investing", "stocks", "etf", "portfolio", "equities", "bonds",
                "real estate", "diversify", "asset",
            ],
            "Passive income": [
                "passive income", "side income", "cashflow", "dividends", "rental",
            ],
            "Financial independence": [
                "financial independence", "retire early", "fire",
            ],
            "Long-term wealth planning": [
                "wealth planning", "estate", "retirement plan", "asset allocation", "long term",
            ],
        },
        "Manage money better": {
            "Money mindset": [
                "money mindset", "scarcity", "abundance",
            ],
            "Saving and budgeting": [
                "budget", "save", "savings", "expense tracking", "frugal", "emergency fund",
            ],
            "Personal finance habits": [
                "financial habits", "spending habits", "autopay", "habit", "pay yourself first",
            ],
            "Debt management": [
                "debt", "credit card", "loan", "pay off", "interest rate", "refinance",
            ],
        },
        "Lead with confidence": {
            "Leadership skills": [
                "leadership", "manager", "lead", "team management", "delegate", "management",
            ],
            "Inspiring others": [
                "inspire", "motivate", "vision", "inspirational",
            ],
            "Emotional intelligence": [
                "emotional intelligence", "eq", "empathy", "self awareness", "self-awareness",
            ],
            "Confidence & self-esteem": [
                "confidence", "self esteem", "self-esteem", "imposter", "impostor", "self doubt",
            ],
        },
        "Start a business": {
            "Fundraising": [
                "fundraise", "seed", "series a", "vc", "angel", "pitch deck", "term sheet",
            ],
            "Validate new ideas": [
                "mvp", "validate", "customer discovery", "prototype", "problem solution fit",
            ],
            "Launching new products and services": [
                "launch", "go to market", "gtm", "product launch", "beta", "waitlist",
            ],
        },
        "Improve at sales & marketing": {
            "Branding and positioning": [
                "brand", "branding", "positioning", "value proposition", "brand narrative",
            ],
            "Digital marketing": [
                "seo", "sem", "ads", "facebook ads", "google ads", "content marketing",
                "newsletter", "email marketing", "social media", "campaign",
            ],
            "Customer acquisition": [
                "acquisition", "growth", "funnel", "conversion rate", "cac", "retention",
            ],
            "Sales": [
                "sales", "pipeline", "prospect", "closing", "crm", "quota",
            ],
        },
        "Be more productive": {
            "Time management": [
                "time management", "calendar", "planning", "schedule", "prioritize", "deadline",
            ],
            "Focus and concentration": [
                "focus", "concentration", "deep work", "distraction", "attention",
            ],
            "Tools and systems": [
                "tools", "system", "notion", "trello", "asana", "automation", "workflow",
            ],
        },
        "Build better habits": {
            "Habit stacking": [
                "habit stacking",
            ],
            "Consistency and routines": [
                "routine", "consistency", "daily", "ritual",
            ],
            "Breaking bad habits": [
                "break habit", "quit", "addiction", "dopamine detox", "cut back",
            ],
        },
        "Communicate better": {
            "Public speaking": [
                "public speaking", "speech", "presentation", "stage", "talk",
            ],
            "Writing": [
                "writing", "copywriting", "blog", "essay", "write", "draft",
            ],
            "Storytelling": [
                "storytelling", "narrative", "arc", "hook", "story",
            ],
            "Everyday communication": [
                "communication", "conversation", "listening", "conflict", "feedback",
            ],
        },
        "Tell better stories": {
            "Creative writing": [
                "creative writing", "poetry", "fiction", "novel",
            ],
            "Digital storytelling": [
                "digital storytelling", "interactive", "multimedia", "mixed media",
            ],
            "Content creation": [
                "content creation", "creator", "youtube", "video", "podcast", "shorts", "reel",
            ],
        },
        "Grow my career": {
            "Job search and transitions": [
                "job search", "resume", "cv", "interview", "career change", "apply",
            ],
            "Networking and collaboration": [
                "networking", "collaborate", "community", "partner", "partnership",
            ],
            "Mentorship and coaching": [
                "mentor", "mentorship", "coach", "coaching", "sponsor",
            ],
        },
        "Explore": {
            "New hobbies": [
                "hobby", "learn", "classes", "course", "beginner", "pick up",
            ],
            "New relationships": [
                "relationship", "dating", "friendship", "connect", "meet people",
            ],
        },
    }

    leaf_to_keywords: Dict[str, List[str]] = {}
    group_to_children: Dict[str, List[str]] = defaultdict(list)

    for group, leaves in taxonomy.items():
        group_slug = slug(group)
        for leaf, keywords in leaves.items():
            leaf_slug = slug(leaf)
            leaf_key = leaf_slug
            leaf_to_keywords[leaf_key] = sorted(set([normalize_text(k) for k in keywords if k]))
            group_to_children[group_slug].append(leaf_key)

    return leaf_to_keywords, group_to_children


def match_categories(text: str, leaf_to_keywords: Dict[str, List[str]]) -> Dict[str, int]:
    norm = normalize_text(text)
    hits: Dict[str, int] = {}
    for leaf_slug, keywords in leaf_to_keywords.items():
        found = False
        for phrase in keywords:
            # Whole-word like matching when phrase is a single token; else substring
            if " " in phrase:
                if phrase in norm:
                    found = True
                    break
            else:
                if re.search(rf"\b{re.escape(phrase)}\b", norm):
                    found = True
                    break
        hits[leaf_slug] = 1 if found else 0
    return hits


def detect_text_column(columns: List[str], sample: Optional[pd.DataFrame] = None) -> str:
    candidates_priority = [
        # High priority: contains 'post'
        (re.compile(r"post", re.IGNORECASE), 0),
        # Common textual fields
        (re.compile(r"^text$", re.IGNORECASE), 1),
        (re.compile(r"body", re.IGNORECASE), 2),
        (re.compile(r"message", re.IGNORECASE), 3),
        (re.compile(r"caption", re.IGNORECASE), 4),
        (re.compile(r"content", re.IGNORECASE), 5),
        (re.compile(r"description", re.IGNORECASE), 6),
    ]
    ranked: List[Tuple[int, str]] = []
    for col in columns:
        for pattern, priority in candidates_priority:
            if pattern.search(col):
                ranked.append((priority, col))
                break
    if ranked:
        ranked.sort(key=lambda x: (x[0], columns.index(x[1])))
        # Validate the top few candidates using sample, prefer string-like columns
        for _, col in ranked[:5]:
            if sample is None or col not in sample.columns:
                return col
            s = sample[col]
            # Consider it text if majority non-null entries are strings with alphabetic characters
            non_null = s.dropna()
            if len(non_null) == 0:
                continue
            as_str = non_null.astype(str).head(50)
            alpha_ratio = sum(bool(re.search(r"[A-Za-z]", v)) for v in as_str) / len(as_str)
            if alpha_ratio >= 0.5:
                return col
    raise SystemExit(
        f"Could not auto-detect text column from columns: {columns}. "
        f"Please supply --text-column explicitly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tag posts with one-hot category columns")
    parser.add_argument("--input", required=True, help="Path to input CSV with a text column")
    parser.add_argument("--output", required=True, help="Path to output CSV to write")
    parser.add_argument(
        "--text-column",
        default=None,
        help=(
            "Name of the text column. If omitted, auto-detects preferring columns containing 'post',"
            " then text/body/message/caption/content/description."
        ),
    )
    parser.add_argument("--chunksize", type=int, default=0, help="Optional pandas read_csv chunksize for very large files")
    args = parser.parse_args()

    leaf_to_keywords, group_to_children = build_category_keywords()

    # Build ordered list of output columns
    leaf_cols = [f"is_{leaf}" for leaf in sorted(leaf_to_keywords.keys())]
    group_cols = [f"is_{group}" for group in sorted(group_to_children.keys())]

    # Determine text column once from the header
    if args.text_column is None:
        header_df = pd.read_csv(args.input, nrows=0)
        # Read a small sample for validation
        try:
            sample_df = pd.read_csv(args.input, nrows=200)
        except Exception:
            sample_df = None
        text_col = detect_text_column(list(header_df.columns), sample=sample_df)
        print(f"Auto-detected text column: {text_col}")
    else:
        text_col = args.text_column

    def process_frame(df: pd.DataFrame) -> pd.DataFrame:
        if text_col not in df.columns:
            raise SystemExit(f"Missing text column '{text_col}'. Columns present: {list(df.columns)}")
        # Compute leaf indicators
        indicators = []
        for text in df[text_col].astype(str).tolist():
            indicators.append(match_categories(text, leaf_to_keywords))
        ind_df = pd.DataFrame(indicators)
        ind_df = ind_df[[c for c in sorted(ind_df.columns)]]  # stable order
        ind_df.columns = [f"is_{c}" for c in ind_df.columns]
        # Compute group rollups
        for group, children in group_to_children.items():
            group_col = f"is_{group}"
            child_cols = [f"is_{c}" for c in children]
            ind_df[group_col] = (ind_df[child_cols].sum(axis=1) > 0).astype(int)
        # Ensure int dtype
        ind_df = ind_df.astype("int32")
        # Concatenate with original
        out = pd.concat([df.reset_index(drop=True), ind_df], axis=1)
        return out

    if args.chunksize and args.chunksize > 0:
        reader = pd.read_csv(args.input, chunksize=args.chunksize)
        chunks = []
        total_rows = 0
        for chunk in reader:
            chunks.append(process_frame(chunk))
            total_rows += len(chunk)
        result = pd.concat(chunks, axis=0, ignore_index=True)
        print(f"Processed {total_rows} rows in chunks.")
    else:
        df = pd.read_csv(args.input)
        result = process_frame(df)
        print(f"Processed {len(result)} rows.")

    # Reorder with category columns at the end (leaf first, then groups)
    present_leaf_cols = [c for c in leaf_cols if c in result.columns]
    present_group_cols = [c for c in group_cols if c in result.columns]
    non_tag_cols = [c for c in result.columns if c not in set(present_leaf_cols + present_group_cols)]
    result = result[non_tag_cols + present_leaf_cols + present_group_cols]

    result.to_csv(args.output, index=False)
    # Quick summary counts
    sums = result[present_leaf_cols + present_group_cols].sum().sort_values(ascending=False)
    print("Top category counts:\n" + sums.head(20).to_string())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

