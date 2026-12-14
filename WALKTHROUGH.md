# Walkthrough

Short version of what is in this repo and how to defend it. Numbers are from
[`runs/comparison.md`](runs/comparison.md); every one of them is a held-out test result.

## What each script does

| file | what it does |
| --- | --- |
| `scripts/fetch_data.py` | Downloads the Davidson et al. (2017) CSV and verifies its SHA-256. |
| `scripts/prepare.py` | Normalises text only to find duplicates, keeps one row per duplicate group, then makes a stratified 70/15/15 split with seed 42. Writes the class distribution and annotator-agreement stats. |
| `scripts/train_baseline.py` | TF-IDF (word 1-2 grams, `min_df=2`, 31,853 features) into logistic regression or a linear SVM, with optional `class_weight="balanced"`. Vectoriser is fit on train only. Also has a majority-class run as the floor. |
| `scripts/train_transformer.py` | Hand-written PyTorch loop for any Hugging Face sequence classifier: AdamW, 10% linear warmup then linear decay, gradient clipping, batch 64, max length 48, best epoch by validation macro-F1. Resumable, and it refuses to score the test split before training finishes. |
| `src/harness.py` | All metrics from the 3x3 confusion matrix, bootstrap confidence intervals, paired bootstrap between two models, confusion matrix plots, run artifacts. Asserts its own numbers against scikit-learn on every call. |
| `scripts/compare.py` | One table across all runs, with paired significance tests against the best run. |
| `scripts/analyze.py` | Accuracy by annotator agreement, and where the best model spends its errors. |

## The three questions an interviewer will ask

**1. "Your accuracy is 90%. Why should I believe the model is any good?"**

Because I do not report accuracy as the headline. Predicting `offensive` for every tweet
scores 0.7747 accuracy with macro-F1 0.2910 and 0.000 hate recall, so 77.5 points of
accuracy are free on this dataset. My unweighted fine-tuned transformer scored 0.8993
accuracy and caught 5.2% of the hate class. The model I ship is the one with the best
macro-F1: TF-IDF plus a class-balanced linear SVM, 0.9015 accuracy, 0.7523 macro-F1,
0.410 hate recall at 0.524 precision, in 0.6 seconds of training. If the product needs
higher recall on the minority class, the balanced logistic regression gives 0.566 recall
at 0.411 precision for the same features, and that choice belongs to whoever owns the
cost of a false flag.

**2. "Why did the transformer lose? Did you tune it?"**

It lost by a small margin that survives a paired bootstrap: 0.7253 macro-F1 against
0.7523, difference -0.027 with a 95% interval of [-0.0507, -0.0033]. Two reasons, both
stated in the README. The data is small and short (17k tweets, median 28 tokens), which is
where TF-IDF plus a linear model is very hard to beat. And the compute was one CPU core,
so the only realistic fine-tune was bert-tiny, 4.4M parameters; DistilBERT would have been
about 10x slower per epoch. I did tune the learning rate, because the first run was
clearly undertrained: 1e-4 gave 0.6851 macro-F1, 3e-4 gave 0.7253 on the same model and
data. The training script takes `--model`, so a GPU run with a larger checkpoint is a
one-flag change, and that is the first thing I would try next.

**3. "How do you know you did not tune on the test set?"**

Validation picked the C in the logistic regression runs and the best epoch in the
transformer runs; the test split was scored once per run, and the trainer refuses to score
it before training finishes. The vectoriser is fit on train only. Near-duplicate tweets
were removed before splitting (121 groups, 348 rows), so retweets cannot sit on both sides.
Every headline number carries a bootstrap interval, and model-to-model comparisons use a
paired bootstrap on the same test rows rather than comparing two overlapping intervals.
The remaining error is mostly on items the annotators themselves disagreed about: on the
2,598 test items with unanimous labels every model is near 0.96 accuracy, on the 1,015
items labelled 2-1 they drop to about 0.70-0.76.

## If asked "what would you do next"

1. Fine-tune DistilBERT or BERT-base on a GPU with 3 seeds, and report the seed spread.
2. Tune the decision threshold for a stated operating point, and calibrate on validation.
3. Raise max length from 48 to 96; about 11% of tweets are currently truncated.
4. Add a "needs review" class or an abstain band instead of forcing every tweet into one
   of three labels.
