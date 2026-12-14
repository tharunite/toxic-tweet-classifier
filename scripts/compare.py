#!/usr/bin/env python3
"""Collect every run into one comparison table, with paired significance tests.

Two models scored on the same test rows should be compared on those rows, not on
two independent confidence intervals. For each run this computes a paired
bootstrap against the best run by macro-F1: resample test rows once, score both
models on the same resample, and look at the distribution of the difference.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import harness  # noqa: E402

ORDER = ["majority", "tfidf_logreg", "tfidf_logreg_balanced", "tfidf_svm_balanced",
         "bert_tiny", "bert_tiny_balanced", "bert_tiny_balanced_lr3e4"]


def load_runs(runs_dir: str) -> list:
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.json"))):
        run = harness.load_run(os.path.dirname(path))
        name = run["config"].get("run_name") or os.path.basename(run["dir"])
        run["name"] = name
        runs.append(run)
    runs.sort(key=lambda r: (ORDER.index(r["name"]) if r["name"] in ORDER else 99, r["name"]))
    return runs


def train_seconds(config: dict) -> str:
    """Training cost, from what the run actually recorded.

    The transformer trainer is resumable, so a per-epoch time is only comparable
    inside one process; use the deltas between epochs recorded in the same call.
    """
    if "fit_seconds" in config:
        return f"{config['fit_seconds']:.1f}s fit"
    hist = config.get("val_history") or []
    if not hist:
        return ""
    deltas = [hist[i]["seconds"] - hist[i - 1]["seconds"]
              for i in range(1, len(hist)) if hist[i]["seconds"] > hist[i - 1]["seconds"]]
    if deltas:
        return f"{len(hist)} epochs, ~{sum(deltas) / len(deltas):.0f}s/epoch"
    return f"{len(hist)} epochs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit("no runs found")

    best = max(runs, key=lambda r: r["metrics"]["macro"]["f1"])
    rows = []
    for run in runs:
        m, c = run["metrics"], run["config"]
        ci = m.get("ci", {})
        pc = m["per_class"]
        row = {
            "run": run["name"],
            "family": c.get("family", ""),
            "accuracy": m["accuracy"],
            "accuracy_ci": [ci.get("accuracy", {}).get("lo"), ci.get("accuracy", {}).get("hi")],
            "macro_f1": m["macro"]["f1"],
            "macro_f1_ci": [ci.get("macro_f1", {}).get("lo"), ci.get("macro_f1", {}).get("hi")],
            "weighted_f1": m["weighted"]["f1"],
            "hate_precision": pc["hate"]["precision"],
            "hate_recall": pc["hate"]["recall"],
            "hate_f1": pc["hate"]["f1"],
            "offensive_recall": pc["offensive"]["recall"],
            "neither_recall": pc["neither"]["recall"],
            "train_cost": train_seconds(c),
        }
        pred_path = os.path.join(run["dir"], "predictions.csv")
        if run is not best and os.path.exists(pred_path):
            import pandas as pd
            base_path = os.path.join(best["dir"], "predictions.csv")
            if os.path.exists(base_path):
                a = pd.read_csv(pred_path)
                b = pd.read_csv(base_path)
                # a = best run, b = this run, so the difference is (run - best)
                # and p_b_not_better is P(this run is not better than the best).
                row["paired_vs_best"] = harness.paired_bootstrap_pvalue(
                    a["y_true"].to_numpy(), b["y_pred"].to_numpy(), a["y_pred"].to_numpy(), n_boot=args.n_boot)
        rows.append(row)

    def fmt(value, lo=None, hi=None, digits=4):
        if lo is None or hi is None or lo != lo:
            return f"{value:.{digits}f}"
        return f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

    lines = [
        "# Run comparison",
        "",
        "Test split, n = %d. Intervals are 95%% bootstrap percentile intervals (%d resamples of the test set)." % (
            best["metrics"]["n"], args.n_boot),
        "",
        "| run | family | accuracy | macro-F1 | weighted-F1 | hate P | hate R | hate F1 | offensive R | neither R | cost |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append("| `%s` | %s | %s | %s | %.4f | %.3f | %.3f | %.3f | %.3f | %.3f | %s |" % (
            r["run"], r["family"], fmt(r["accuracy"], *r["accuracy_ci"]), fmt(r["macro_f1"], *r["macro_f1_ci"]),
            r["weighted_f1"], r["hate_precision"], r["hate_recall"], r["hate_f1"],
            r["offensive_recall"], r["neither_recall"], r["train_cost"]))
    lines += ["", f"Best macro-F1: `{best['name']}` ({best['metrics']['macro']['f1']:.4f}).", "",
              "## Paired comparison against the best run", "",
              "Same test rows, resampled together, so the interval is on the *difference* and is much tighter than comparing two separate intervals.",
              "", "| run | Δ macro-F1 (run - best) | 95% CI | P(run not better) |", "| --- | --- | --- | --- |"]
    for r in rows:
        if "paired_vs_best" in r:
            p = r["paired_vs_best"]
            lines.append("| `%s` | %+.4f | [%+.4f, %+.4f] | %.3f |" % (
                r["run"], p["delta_macro_f1"], p["ci95"][0], p["ci95"][1], p["p_b_not_better"]))
    lines.append("")

    with open(os.path.join(args.runs_dir, "comparison.md"), "w") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(args.runs_dir, "comparison.json"), "w") as fh:
        json.dump(rows, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_to_plot = [("accuracy", "accuracy"), ("macro_f1", "macro-F1"), ("hate_recall", "hate recall")]
    names = [r["run"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.55 * len(names) + 2.2), sharey=True)
    y = np.arange(len(names))
    for ax, (key, label) in zip(axes, metrics_to_plot):
        ax.barh(y, [r[key] for r in rows], color="#3b6ea5")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.14)
        ax.set_title(label, fontsize=11)
        for yi, r in zip(y, rows):
            ax.text(r[key] + 0.01, yi, f"{r[key]:.3f}", va="center", fontsize=8)
    fig.suptitle("Test-set metrics by run (3 classes, 13.4:1 imbalance)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.runs_dir, "comparison.png"), dpi=150)
    plt.close(fig)

    print("\n".join(lines))
    print(f"\nwrote {args.runs_dir}/comparison.md, comparison.json, comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
