"""Shared evaluation harness: metrics, bootstrap CIs, plots, run artifacts.

Design notes
------------
* Every metric is derived from the 3x3 confusion matrix, so the point estimate
  and the bootstrap distribution come from exactly the same code path. The point
  estimate is cross-checked against scikit-learn and the run fails loudly if the
  two disagree.
* Confidence intervals come from resampling the test set with replacement
  (n_boot=1000). They answer the question a single number cannot: how much of
  the gap between two models could be sampling noise?
* Each run writes the same artifacts, so runs are directly comparable and
  auditable: config.json, metrics.json, predictions.csv, two confusion matrices.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np

LABELS = [0, 1, 2]
LABEL_NAMES = ["hate", "offensive", "neither"]


# --------------------------------------------------------------------------- #
# metrics from the confusion matrix
# --------------------------------------------------------------------------- #
def confusion(y_true, y_pred, k: int = 3) -> np.ndarray:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    return np.bincount(yt * k + yp, minlength=k * k).reshape(k, k).astype(float)


def scores_from_confusion(cm: np.ndarray) -> dict:
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    total = cm.sum()
    weights = support / total if total else np.zeros_like(support)
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float((precision * weights).sum()),
        "weighted_recall": float((recall * weights).sum()),
        "weighted_f1": float((f1 * weights).sum()),
    }


def classification_metrics(y_true, y_pred, names=LABEL_NAMES) -> dict:
    cm = confusion(y_true, y_pred, k=len(names))
    s = scores_from_confusion(cm)
    metrics = {
        "n": int(cm.sum()),
        "accuracy": s["accuracy"],
        "macro": {"precision": s["macro_precision"], "recall": s["macro_recall"], "f1": s["macro_f1"]},
        "weighted": {"precision": s["weighted_precision"], "recall": s["weighted_recall"], "f1": s["weighted_f1"]},
        "per_class": {
            name: {
                "precision": float(s["precision"][i]),
                "recall": float(s["recall"][i]),
                "f1": float(s["f1"][i]),
                "support": int(s["support"][i]),
            }
            for i, name in enumerate(names)
        },
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_matrix_normalized": np.round(cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None), 4).tolist(),
    }
    _crosscheck_sklearn(y_true, y_pred, metrics, names)
    return metrics


def _crosscheck_sklearn(y_true, y_pred, metrics, names) -> None:
    """Guard against a silent bug in the hand-rolled metric code."""
    try:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    except Exception:
        return
    labels = list(range(len(names)))
    acc = accuracy_score(y_true, y_pred)
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    if abs(acc - metrics["accuracy"]) > 1e-9:
        raise AssertionError(f"accuracy mismatch: harness={metrics['accuracy']} sklearn={acc}")
    for i, name in enumerate(names):
        if abs(f1[i] - metrics["per_class"][name]["f1"]) > 1e-9:
            raise AssertionError(f"f1 mismatch for {name}: harness={metrics['per_class'][name]['f1']} sklearn={f1[i]}")


# --------------------------------------------------------------------------- #
# bootstrap confidence intervals
# --------------------------------------------------------------------------- #
def _bootstrap_samples(y_true, y_pred, n_boot: int, seed: int) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(yt)
    rng = np.random.default_rng(seed)
    out = {
        "accuracy": np.empty(n_boot),
        "macro_f1": np.empty(n_boot),
        "weighted_f1": np.empty(n_boot),
        "recall": np.empty((n_boot, 3)),
        "f1": np.empty((n_boot, 3)),
    }
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        s = scores_from_confusion(confusion(yt[idx], yp[idx]))
        out["accuracy"][b] = s["accuracy"]
        out["macro_f1"][b] = s["macro_f1"]
        out["weighted_f1"][b] = s["weighted_f1"]
        out["recall"][b] = s["recall"]
        out["f1"][b] = s["f1"]
    return out


def _interval(point: float, samples: np.ndarray, alpha: float = 0.05) -> dict:
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def metrics_with_ci(y_true, y_pred, names=LABEL_NAMES, n_boot: int = 1000, seed: int = 42) -> dict:
    metrics = classification_metrics(y_true, y_pred, names)
    s = _bootstrap_samples(y_true, y_pred, n_boot=n_boot, seed=seed)
    metrics["ci"] = {
        "method": f"bootstrap, {n_boot} resamples of the test set, 95% percentile interval",
        "accuracy": _interval(metrics["accuracy"], s["accuracy"]),
        "macro_f1": _interval(metrics["macro"]["f1"], s["macro_f1"]),
        "weighted_f1": _interval(metrics["weighted"]["f1"], s["weighted_f1"]),
        "per_class_recall": {n: _interval(metrics["per_class"][n]["recall"], s["recall"][:, i]) for i, n in enumerate(names)},
        "per_class_f1": {n: _interval(metrics["per_class"][n]["f1"], s["f1"][:, i]) for i, n in enumerate(names)},
    }
    return metrics


def paired_bootstrap_pvalue(y_true, y_pred_a, y_pred_b, n_boot: int = 1000, seed: int = 42) -> dict:
    """Probability that model B is not better than model A on macro F1, by resampling.

    Resampling the same rows for both models preserves the pairing, which is what
    makes the comparison much tighter than two independent intervals.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    a = np.asarray(y_pred_a, dtype=np.int64)
    b = np.asarray(y_pred_b, dtype=np.int64)
    n = len(yt)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        fa = scores_from_confusion(confusion(yt[idx], a[idx]))["macro_f1"]
        fb = scores_from_confusion(confusion(yt[idx], b[idx]))["macro_f1"]
        diffs[i] = fb - fa
    return {
        "delta_macro_f1": float(scores_from_confusion(confusion(yt, b))["macro_f1"] - scores_from_confusion(confusion(yt, a))["macro_f1"]),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_b_not_better": float(max((diffs <= 0).mean(), 1.0 / n_boot)),
    }


# --------------------------------------------------------------------------- #
# artifacts
# --------------------------------------------------------------------------- #
def plot_confusion(cm, names, path, title, normalize: bool = False, cmap: str = "Blues") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    data = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    vmax = data.max() if data.max() > 0 else 1.0
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true label")
    ax.set_title(title, fontsize=11)
    fmt = (lambda v: f"{v:.2f}") if normalize else (lambda v: f"{int(v):,}")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, fmt(data[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if data[i, j] > 0.55 * vmax else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for mod in ("numpy", "sklearn", "torch", "transformers", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def save_run(run_dir, config, metrics, y_true, y_pred, outputs=None, extra_columns=None) -> dict:
    os.makedirs(run_dir, exist_ok=True)
    names = config.get("label_names", LABEL_NAMES)
    config = dict(config)
    config.setdefault("run_name", os.path.basename(os.path.normpath(run_dir)))
    config["env"] = env_info()
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2, default=str)
    with open(os.path.join(run_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    plot_confusion(metrics["confusion_matrix"], names, os.path.join(run_dir, "confusion_matrix.png"),
                   f"{config['run_name']}: counts")
    plot_confusion(metrics["confusion_matrix"], names, os.path.join(run_dir, "confusion_matrix_normalized.png"),
                   f"{config['run_name']}: row-normalised (recall on diagonal)", normalize=True)

    try:
        import pandas as pd

        frame = {
            "y_true": np.asarray(y_true, dtype=int),
            "y_pred": np.asarray(y_pred, dtype=int),
            "y_true_name": [names[i] for i in np.asarray(y_true, dtype=int)],
            "y_pred_name": [names[i] for i in np.asarray(y_pred, dtype=int)],
        }
        if outputs:
            for key, values in outputs.items():
                frame[key] = np.asarray(values)
        if extra_columns:
            for key, values in extra_columns.items():
                frame[key] = list(values)
        pd.DataFrame(frame).to_csv(os.path.join(run_dir, "predictions.csv"), index=False)
    except Exception as exc:  # predictions are a convenience, not the record
        print(f"[warn] could not write predictions.csv: {exc}")
    return metrics


def print_report(metrics, names=LABEL_NAMES, title: str = "") -> None:
    if title:
        print(f"\n== {title} ==")
    ci = metrics.get("ci", {})
    acc = metrics["accuracy"]
    mf1 = metrics["macro"]["f1"]
    if "accuracy" in ci:
        print(f"n={metrics['n']}  accuracy={acc:.4f} [{ci['accuracy']['lo']:.4f}, {ci['accuracy']['hi']:.4f}]"
              f"  macro-F1={mf1:.4f} [{ci['macro_f1']['lo']:.4f}, {ci['macro_f1']['hi']:.4f}]")
    else:
        print(f"n={metrics['n']}  accuracy={acc:.4f}  macro-F1={mf1:.4f}")
    print(f"weighted-F1={metrics['weighted']['f1']:.4f}")
    print(f"{'class':<12}{'prec':>7}{'recall':>8}{'f1':>7}{'support':>9}")
    for name in names:
        row = metrics["per_class"][name]
        print(f"{name:<12}{row['precision']:>7.3f}{row['recall']:>8.3f}{row['f1']:>7.3f}{row['support']:>9,}")
    cm = np.array(metrics["confusion_matrix"])
    print("confusion matrix (rows=true, cols=pred, order=%s)" % (names,))
    print(cm)


def load_run(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "metrics.json")) as fh:
        metrics = json.load(fh)
    cfg_path = os.path.join(run_dir, "config.json")
    config = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            config = json.load(fh)
    return {"metrics": metrics, "config": config, "dir": run_dir}
