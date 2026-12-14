"""Loading the prepared splits."""
from __future__ import annotations

import os

import pandas as pd

SPLITS = ("train", "val", "test")


def load_split(split_dir: str, split: str) -> pd.DataFrame:
    path = os.path.join(split_dir, f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing {path}; run scripts/prepare.py first")
    return pd.read_csv(path)


def load_all(split_dir: str) -> dict:
    return {split: load_split(split_dir, split) for split in SPLITS}
