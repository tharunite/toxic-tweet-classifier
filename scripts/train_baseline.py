#!/usr/bin/env python3
"""TF-IDF + linear model baselines, scored with the shared harness.

Variants
--------
majority                always predict the majority class. The floor that shows
                        why accuracy is a bad headline number on this dataset.
tfidf_logreg            word 1-2 grams -> logistic regression, no class weights
tfidf_logreg_balanced   same, with class_weight="balanced"
tfidf_svm_balanced      same features, linear SVM, class_weight="balanced"

The vectoriser is fit on the training split only. Validation is used for the
optional C search; the test split is scored once, at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, harness  # noqa: E402

VARIANTS = {
    "majority": {"kind": "dummy", "class_weight": None},
    "tfidf_logreg": {"kind": "logreg", "class_weight": None},
    "tfidf_logreg_balanced": {"kind": "logreg", "class_weight": "balanced"},
    "tfidf_svm_balanced": {"kind": "svm", "class_weight": "balanced"},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--split-dir", default="data/processed")
    p.add_argument("--run-name", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--tune", action="store_true", help="search C on validation macro-F1")
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=1000)
    return p.parse_args()


def make_estimator(kind: str, C: float, class_weight, seed: int):
    if kind == "dummy":
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="most_frequent")
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=C, max_iter=3000, class_weight=class_weight, random_state=seed)
    if kind == "svm":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=C, class_weight=class_weight, random_state=seed)
    raise ValueError(kind)


def predict_outputs(model, X, kind: str) -> dict:
    if kind == "svm":
        decision = model.decision_function(X)
        return {f"score_{name}": decision[:, i] for i, name in enumerate(harness.LABEL_NAMES)}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return {f"p_{name}": proba[:, i] for i, name in enumerate(harness.LABEL_NAMES)}
    return {}


def main() -> int:
    args = parse_args()
    spec = VARIANTS[args.variant]
    run_name = args.run_name or args.variant
    run_dir = os.path.join("runs", run_name)
    splits = data.load_all(args.split_dir)
    train, val, test = splits["train"], splits["val"], splits["test"]

    vectoriser = None
    if spec["kind"] != "dummy":
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectoriser = TfidfVectorizer(ngram_range=(1, args.ngram_max), min_df=args.min_df,
                                     sublinear_tf=True, strip_accents="unicode", lowercase=True)

    def fit_score(C: float):
        t0 = time.time()
        model = make_estimator(spec["kind"], C, spec["class_weight"], args.seed)
        if vectoriser is None:
            model.fit(np.zeros((len(train), 1)), train["label"])
            val_pred = model.predict(np.zeros((len(val), 1)))
        else:
            X_train = vectoriser.fit_transform(train["text"])
            X_val = vectoriser.transform(val["text"])
            model.fit(X_train, train["label"])
            val_pred = model.predict(X_val)
        return model, float(time.time() - t0), val_pred

    chosen_C = args.C
    tuning_log = []
    if args.tune and spec["kind"] != "dummy":
        best = None
        for C in (0.25, 1.0, 4.0):
            _, secs, val_pred = fit_score(C)
            mf1 = harness.scores_from_confusion(harness.confusion(val["label"], val_pred))["macro_f1"]
            tuning_log.append({"C": C, "val_macro_f1": round(mf1, 4), "fit_seconds": round(secs, 1)})
            print(f"  tune C={C}: val macro-F1={mf1:.4f} ({secs:.1f}s)")
            if best is None or mf1 > best[1]:
                best = (C, mf1)
        chosen_C = best[0]
        print(f"  chose C={chosen_C} (val macro-F1={best[1]:.4f})")

    model, fit_seconds, val_pred = fit_score(chosen_C)
    if vectoriser is None:
        test_pred = model.predict(np.zeros((len(test), 1)))
        val_outputs, test_outputs = {}, {}
        n_features = 0
    else:
        X_train = vectoriser.transform(train["text"])
        X_val = vectoriser.transform(val["text"])
        X_test = vectoriser.transform(test["text"])
        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)
        val_outputs = predict_outputs(model, X_val, spec["kind"])
        test_outputs = predict_outputs(model, X_test, spec["kind"])
        n_features = int(X_train.shape[1])

    val_metrics = harness.metrics_with_ci(val["label"], val_pred, n_boot=args.n_boot, seed=args.seed)
    test_metrics = harness.metrics_with_ci(test["label"], test_pred, n_boot=args.n_boot, seed=args.seed)

    config = {
        "run_name": run_name,
        "variant": args.variant,
        "family": "classical baseline",
        "split_dir": args.split_dir,
        "seed": args.seed,
        "C": chosen_C,
        "tuning_log": tuning_log,
        "vectoriser": None if vectoriser is None else {
            "type": "TfidfVectorizer", "ngram_range": [1, args.ngram_max], "min_df": args.min_df,
            "sublinear_tf": True, "strip_accents": "unicode", "lowercase": True,
            "n_features": n_features,
        },
        "class_weight": spec["class_weight"],
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "fit_seconds": round(fit_seconds, 1),
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "val_metrics.json"), "w") as fh:
        json.dump(val_metrics, fh, indent=2)
    harness.save_run(run_dir, config, test_metrics, test["label"], test_pred,
                     outputs=test_outputs,
                     extra_columns={"row_id": test["row_id"], "agreement": test["agreement"]})
    harness.print_report(val_metrics, title=f"{run_name} - validation")
    harness.print_report(test_metrics, title=f"{run_name} - test")
    print(f"features={n_features} fit={fit_seconds:.1f}s -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
