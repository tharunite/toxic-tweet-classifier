#!/usr/bin/env python3
"""Build the train/val/test splits.

Three decisions that matter, all made here so they are auditable:

1. Text is normalised **only for duplicate detection** (lower case, URLs and
   @mentions replaced by placeholders). The model still sees the raw text.
2. One row per near-duplicate group. Tweets get retweeted, and the same text on
   both sides of a split inflates test scores. The row kept is the one with the
   highest annotator agreement, so the label we keep is the most reliable one.
3. Stratified 70/15/15 split with a fixed seed, so every class keeps its
   proportion in every split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.harness import LABEL_NAMES  # noqa: E402

RAW_COLUMNS = {
    "": "row_id",
    "count": "n_votes",
    "hate_speech": "votes_hate",
    "offensive_language": "votes_offensive",
    "neither": "votes_neither",
    "class": "label",
    "tweet": "text",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")


def dup_key(text: str) -> str:
    """Normalised form used only to group duplicates, never fed to a model."""
    t = text.lower()
    t = URL_RE.sub(" urltoken ", t)
    t = MENTION_RE.sub(" usertoken ", t)
    t = re.sub(r"^rt\b", " ", t)
    t = SPACE_RE.sub(" ", t).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/labeled_data.csv")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--dedupe", choices=["group", "keep"], default="group",
                   help="group: one row per near-duplicate group (default). "
                        "keep: keep duplicates, used only for the leakage ablation.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw = pd.read_csv(args.raw).rename(columns={**RAW_COLUMNS, "Unnamed: 0": "row_id"})
    raw["label"] = raw["label"].astype(int)
    raw["label_name"] = raw["label"].map(dict(enumerate(LABEL_NAMES)))
    raw["agreement"] = raw[["votes_hate", "votes_offensive", "votes_neither"]].max(axis=1) / raw["n_votes"]
    raw["dup_group"] = raw["text"].map(dup_key)

    group_sizes = raw.groupby("dup_group")["text"].transform("size")
    group_labels = raw.groupby("dup_group")["label"].transform("nunique")
    stats = {
        "source": os.path.abspath(args.raw),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "dedupe": args.dedupe,
        "rows_raw": int(len(raw)),
        "dup_groups": int(raw["dup_group"].nunique()),
        "rows_in_dup_groups": int((group_sizes > 1).sum()),
        "dup_groups_with_conflicting_labels": int(raw.loc[group_sizes > 1].groupby("dup_group")["label"].nunique().gt(1).sum()),
        "class_counts_raw": {LABEL_NAMES[k]: int(v) for k, v in raw["label"].value_counts().sort_index().items()},
        "imbalance_ratio_raw": float(raw["label"].value_counts().max() / raw["label"].value_counts().min()),
        "agreement_by_class": {
            LABEL_NAMES[k]: {"mean": float(g["agreement"].mean()), "n": int(len(g))}
            for k, g in raw.groupby("label")
        },
        "words_per_tweet_percentiles": {
            str(q): float(raw["text"].str.split().str.len().quantile(q / 100)) for q in (50, 90, 95, 99)
        },
    }

    if args.dedupe == "group":
        frame = raw.sort_values(["agreement", "row_id"], ascending=[False, True]).drop_duplicates("dup_group")
        frame = frame.sort_values("row_id").reset_index(drop=True)
    else:
        frame = raw.reset_index(drop=True)
    stats["rows_modelled"] = int(len(frame))

    holdout = args.val_frac + args.test_frac
    train_df, rest = train_test_split(frame, test_size=holdout, stratify=frame["label"], random_state=args.seed)
    val_df, test_df = train_test_split(rest, test_size=args.test_frac / holdout, stratify=rest["label"], random_state=args.seed)

    os.makedirs(args.out, exist_ok=True)
    columns = ["row_id", "text", "label", "label_name", "n_votes", "agreement", "dup_group"]
    stats["splits"] = {}
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        part = part.sort_values("row_id")[columns]
        part.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        counts = {LABEL_NAMES[k]: int(v) for k, v in part["label"].value_counts().sort_index().items()}
        stats["splits"][name] = {
            "n": int(len(part)),
            "class_counts": counts,
            "class_pct": {k: round(100 * v / len(part), 2) for k, v in counts.items()},
            "mean_agreement": round(float(part["agreement"].mean()), 4),
        }
    with open(os.path.join(args.out, "split_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)

    print(json.dumps({k: stats[k] for k in ("rows_raw", "rows_modelled", "dup_groups", "rows_in_dup_groups",
                                           "dup_groups_with_conflicting_labels", "imbalance_ratio_raw")}, indent=2))
    for name, info in stats["splits"].items():
        print(f"{name:>5}: n={info['n']:>6}  {info['class_pct']}")
    print(f"wrote {args.out}/{{train,val,test}}.csv and split_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
