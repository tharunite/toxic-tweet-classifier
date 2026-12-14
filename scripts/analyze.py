#!/usr/bin/env python3
"""Error analysis: does the model fail where the annotators disagreed?

The dataset ships the per-annotator votes, so every test item has an agreement
score between 0.33 (three annotators, three different labels) and 1.0 (unanimous).
If accuracy collapses on the low-agreement items, the remaining error is partly a
label problem, and no model change will fix it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import harness  # noqa: E402

BUCKETS = [(0.0, 0.6, "< 0.6"), (0.6, 0.8, "0.6 - 0.79"), (0.8, 0.999, "0.8 - 0.99"), (0.999, 1.01, "unanimous")]
ORDER = ["majority", "tfidf_logreg", "tfidf_logreg_balanced", "tfidf_svm_balanced",
         "bert_tiny", "bert_tiny_balanced", "bert_tiny_balanced_lr3e4"]


def bucket_of(value: float) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= value < hi:
            return label
    return BUCKETS[-1][2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--split-dir", default="data/processed")
    args = ap.parse_args()

    test = pd.read_csv(os.path.join(args.split_dir, "test.csv"))
    test["bucket"] = test["agreement"].map(bucket_of)
    bucket_order = [b[2] for b in BUCKETS]

    runs = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "predictions.csv"))):
        run_dir = os.path.dirname(path)
        name = os.path.basename(run_dir)
        preds = pd.read_csv(path)
        if len(preds) != len(test):
            continue
        merged = preds.copy()
        merged["bucket"] = test["bucket"].to_numpy()
        merged["correct"] = (merged["y_true"] == merged["y_pred"]).astype(int)
        runs.append((name, merged))
    runs.sort(key=lambda r: (ORDER.index(r[0]) if r[0] in ORDER else 99, r[0]))

    lines = ["# Error analysis", "",
             "## Accuracy by annotator agreement", "",
             "Test split. Agreement = share of annotators who chose the majority label, so 0.6 - 0.79 means the annotators split 2-1 on a three-annotator item.", ""]
    header = "| run | " + " | ".join(f"{b} (n={int((test['bucket'] == b).sum())})" for b in bucket_order) + " |"
    lines += [header, "|" + " --- |" * (len(bucket_order) + 1)]
    for name, merged in runs:
        cells = []
        for b in bucket_order:
            part = merged[merged["bucket"] == b]
            cells.append(f"{part['correct'].mean():.3f}" if len(part) else "n/a")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines += ["", "Share of the test split that is not unanimous: %.1f%%." % (
        100 * (test["agreement"] < 0.999).mean()), ""]

    if runs:
        name, merged = max(runs, key=lambda r: len(r[1]))
        best_name = None
        for candidate in ["tfidf_svm_balanced"]:
            for n2, m2 in runs:
                if n2 == candidate:
                    best_name, best = n2, m2
        if best_name is None:
            best_name, best = runs[0]
        cm = harness.confusion(best["y_true"], best["y_pred"]).astype(int)
        names = harness.LABEL_NAMES
        pairs = []
        for i in range(3):
            for j in range(3):
                if i != j:
                    pairs.append((int(cm[i, j]), names[i], names[j]))
        pairs.sort(reverse=True)
        lines += [f"## Where `{best_name}` spends its errors", "",
                  "| true -> predicted | count | share of test |", "| --- | --- | --- |"]
        for count, true_name, pred_name in pairs[:5]:
            lines.append(f"| {true_name} -> {pred_name} | {count} | {100 * count / len(best):.1f}% |")
        lines += ["", "Full matrix:", "", "```", str(cm), "```", ""]

    os.makedirs(args.runs_dir, exist_ok=True)
    out = os.path.join(args.runs_dir, "error_analysis.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(runs) + 2.4))
    width = 0.8 / max(1, len(bucket_order))
    x = np.arange(len(runs))
    for k, b in enumerate(bucket_order):
        vals = []
        for _, merged in runs:
            part = merged[merged["bucket"] == b]
            vals.append(part["correct"].mean() if len(part) else 0.0)
        ax.bar(x + k * width - 0.4 + width / 2, vals, width, label=b)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in runs], rotation=20, ha="right", fontsize=8)
    ax.margins(x=0.02)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by annotator agreement: models fail where the labels are contested")
    ax.legend(title="agreement", fontsize=8, title_fontsize=8, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.runs_dir, "error_analysis.png"), dpi=150)
    plt.close(fig)
    print("\n".join(lines))
    print(f"\nwrote {out} and {args.runs_dir}/error_analysis.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
