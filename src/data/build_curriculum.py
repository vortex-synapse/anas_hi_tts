"""4-bucket curriculum classifier and manifest builder for Hindi/Hinglish TTS.

Buckets and target training ratios:
  1. pure_devanagari_hindi       (35%)
  2. normalized_romanized_hinglish (25%)
  3. mixed_script_hinglish       (25%)
  4. indian_english_entities     (15%)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BUCKET_WEIGHTS: dict[str, float] = {
    "pure_devanagari_hindi": 0.35,
    "normalized_romanized_hinglish": 0.25,
    "mixed_script_hinglish": 0.25,
    "indian_english_entities": 0.15,
}

_DEV_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_HINGLISH_MARKERS = {
    "mai", "main", "hu", "hoon", "hai", "hain", "kya", "kyu", "kyun", "kyunki",
    "nahi", "nahin", "bhai", "yaar", "achha", "accha", "theek", "thik", "kal",
    "aaj", "abhi", "kar", "karo", "karna", "kiya", "raha", "rahi", "rahe",
    "mera", "meri", "mere", "tera", "teri", "aap", "tum", "hum", "woh", "yeh",
    "ko", "ka", "ki", "ke", "se", "mein", "me", "par", "pe", "aur", "lekin",
    "toh", "bhi", "bohot", "bahut", "thoda", "chalo", "bolo", "suno", "dekho",
    "batao", "samjho", "jaunga", "aaunga", "rahunga", "ghar", "kaam", "baat",
    "paisa", "paise", "waqt", "zindagi", "zaroor", "bilkul", "haan", "namaste",
}

_INDIAN_ENTITIES = {
    "mumbai", "delhi", "bengaluru", "bangalore", "hyderabad", "pune", "chennai",
    "kolkata", "jaipur", "ahmedabad", "lucknow", "patna", "surat", "india",
    "indian", "upi", "aadhaar", "pan", "gst", "emi", "rupees", "lakh", "lakhs",
    "crore", "crores", "sharma", "verma", "gupta", "patel", "singh", "khan",
    "ansari", "kapoor", "mehta", "iyer", "nair", "reddy", "diwali", "holi",
    "rajdhani", "shatabdi", "isro", "rbi", "sebi", "nifty", "sensex", "chai",
}


def classify_bucket(raw_text: str, bucket_hint: str | None = None) -> str:
    """Classify a sample into one of the 4 curriculum buckets based on raw_text."""
    if bucket_hint and bucket_hint in BUCKET_WEIGHTS:
        return bucket_hint

    has_dev = bool(_DEV_RE.search(raw_text))
    has_latin = bool(_LATIN_RE.search(raw_text))

    if has_dev and not has_latin:
        return "pure_devanagari_hindi"
    if has_dev and has_latin:
        return "mixed_script_hinglish"

    tokens = set(re.findall(r"[A-Za-z]+", raw_text.lower()))
    hinglish_hits = len(tokens & _HINGLISH_MARKERS)
    entity_hits = len(tokens & _INDIAN_ENTITIES) or ("₹" in raw_text or "rs." in raw_text.lower())

    if hinglish_hits >= 2:
        return "normalized_romanized_hinglish"
    if entity_hits and hinglish_hits == 0:
        return "indian_english_entities"
    if hinglish_hits == 1:
        return "normalized_romanized_hinglish"
    return "indian_english_entities"


def _balance_bucket_records(
    by_bucket: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    target_total: int | None = None,
) -> list[dict[str, Any]]:
    active_buckets = [b for b, items in by_bucket.items() if items]
    if not active_buckets:
        return []

    total_available = sum(len(by_bucket[b]) for b in active_buckets)
    total = target_total or total_available
    active_weight_sum = sum(BUCKET_WEIGHTS[b] for b in active_buckets)

    balanced: list[dict[str, Any]] = []
    allocations: dict[str, int] = {}
    for b in active_buckets:
        norm_w = BUCKET_WEIGHTS[b] / active_weight_sum
        allocations[b] = max(1, int(round(total * norm_w)))

    for b in active_buckets:
        pool = list(by_bucket[b])
        need = allocations[b]
        if need <= len(pool):
            rng.shuffle(pool)
            balanced.extend(pool[:need])
        else:
            reps = math.ceil(need / len(pool))
            expanded = (pool * reps)[:need]
            balanced.extend(expanded)

    rng.shuffle(balanced)
    return balanced


def build_curriculum(
    metadata_path: Path,
    manifests_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    balance_train: bool = True,
) -> dict[str, Any]:
    """Read metadata.jsonl, classify into 4 buckets, and write train.jsonl + val.jsonl."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    records: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["bucket"] = classify_bucket(rec.get("raw_text", rec.get("text", "")), rec.get("bucket_hint"))
            records.append(rec)

    if not records:
        raise ValueError(f"No records found in {metadata_path}")

    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_bucket[rec["bucket"]].append(rec)

    train_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_records: list[dict[str, Any]] = []

    for bucket, items in by_bucket.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        if len(shuffled) >= 2:
            n_val = max(1, int(round(len(shuffled) * val_ratio)))
            n_val = min(n_val, len(shuffled) - 1)
            val_records.extend(shuffled[:n_val])
            train_pool[bucket].extend(shuffled[n_val:])
        else:
            train_pool[bucket].extend(shuffled)

    # Ensure val.jsonl is non-empty whenever >= 2 records exist overall.
    if not val_records and len(records) >= 2:
        largest_bucket = max(train_pool, key=lambda b: len(train_pool[b]))
        val_records.append(train_pool[largest_bucket].pop())

    if balance_train:
        train_records = _balance_bucket_records(train_pool, rng)
    else:
        train_records = [rec for items in train_pool.values() for rec in items]
        rng.shuffle(train_records)

    manifests_dir.mkdir(parents=True, exist_ok=True)
    train_path = manifests_dir / "train.jsonl"
    val_path = manifests_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as fh:
        for rec in val_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bucket_counts = {b: sum(1 for r in train_records if r["bucket"] == b) for b in BUCKET_WEIGHTS}
    return {
        "total_input": len(records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "train_bucket_counts": bucket_counts,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-bucket curriculum manifests for IndicF5 LoRA.")
    parser.add_argument("--metadata", type=Path, default=ROOT_DIR / "data" / "processed" / "metadata.jsonl")
    parser.add_argument("--manifests-dir", type=Path, default=ROOT_DIR / "data" / "manifests")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-balance", action="store_true")
    args = parser.parse_args()

    summary = build_curriculum(
        metadata_path=args.metadata,
        manifests_dir=args.manifests_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        balance_train=not args.no_balance,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
