# Three-class tweet moderation classifier

A fine-tuned transformer and four linear baselines on the same data, scored by one
evaluation harness. The point of the repo is the harness as much as the models: it is
built to show where a classifier fails, not just how often it is right.

The dataset is 24,783 tweets labelled `hate`, `offensive` or `neither`, with a 13.4:1
class imbalance. On data like this, accuracy is close to meaningless, and the repo is
built around that fact.

## Headline result

| model | accuracy | macro-F1 | hate recall | training cost |
| --- | --- | --- | --- | --- |
| majority class (floor) | 0.7747 | 0.2910 | 0.000 | 0.3 s |
| TF-IDF + logistic regression | 0.8979 | 0.6973 | 0.212 | 1.0 s |
| TF-IDF + logistic regression, balanced | 0.8765 | 0.7448 | 0.566 | 0.7 s |
| **TF-IDF + linear SVM, balanced** | **0.9015** | **0.7523** | 0.410 | 0.6 s |
| bert-tiny fine-tuned | 0.8993 | 0.6300 | 0.052 | ~2.3 min |
| bert-tiny fine-tuned, balanced | 0.8122 | 0.6851 | 0.632 | ~2.3 min |
| bert-tiny fine-tuned, balanced, lr 3e-4 | 0.8588 | 0.7253 | 0.604 | ~2.8 min |

Test split, n = 3,684. Full table with 95% bootstrap intervals in
[`runs/comparison.md`](runs/comparison.md), and a short interview-oriented summary in
[`WALKTHROUGH.md`](WALKTHROUGH.md).

![Test-set metrics by run](runs/comparison.png)

Three things that table says, and the rest of the README is about them:

1. **77.5% accuracy is free.** Predicting `offensive` every time scores 0.7747 accuracy
   and 0.2910 macro-F1. Any accuracy figure below that is worse than doing nothing.
2. **The best model by accuracy is not the best model by macro-F1**, and the difference
   is the minority class. The unweighted transformer reaches 0.8993 accuracy while
   catching 5% of the hate speech. The balanced linear SVM gives up 0.3 points of
   accuracy and catches 41%.
3. **A 0.6-second linear model beat five epochs of fine-tuning.** On 17k short documents
   with one CPU core, TF-IDF + SVM scores 0.7523 macro-F1 against 0.7253 for the best
   transformer run. A paired bootstrap puts the gap at -0.027 macro-F1 with a 95%
   interval of [-0.0507, -0.0033], so it is small but it is real.

## The data

[Davidson, Warmsley, Macy & Weber (2017)](https://arxiv.org/abs/1703.04009). Tweets were
collected by keyword from a crowd-sourced hate-speech lexicon and labelled by CrowdFlower
workers. The CSV ships the per-annotator vote counts, which is what makes the label-noise
analysis below possible.

| class | rows | share |
| --- | --- | --- |
| hate | 1,430 | 5.8% |
| offensive | 19,190 | 77.4% |
| neither | 4,163 | 16.8% |

Notes that shape everything downstream:

* The sampling frame is tweets containing hate-speech keywords. The class base rates here
  are not Twitter's base rates, so the numbers in this README do not transfer to a live
  feed without re-estimating the priors.
* Mean annotator agreement is 0.73 for `hate` against 0.92 for `offensive`. The minority
  class is also the class people disagree about, so its labels are the noisiest.
* The paper's own best model reports overall F1 0.90 with hate-class precision 0.44 and
  recall 0.61, but it was trained on the full dataset and then used to label that same
  dataset. Every number in this README comes from a held-out split.

## Splits

`scripts/prepare.py`, seed 42, stratified 70/15/15:

| split | rows | hate | offensive | neither |
| --- | --- | --- | --- | --- |
| train | 17,189 | 5.77% | 77.48% | 16.75% |
| val | 3,683 | 5.76% | 77.49% | 16.75% |
| test | 3,684 | 5.75% | 77.47% | 16.78% |

Two decisions worth defending:

* **Near-duplicates are removed before splitting.** Tweets get retweeted, and identical
  text on both sides of a split inflates test scores. I normalise the text (lower case,
  URLs and @mentions replaced with placeholders) purely to find duplicates, then keep one
  row per duplicate group, choosing the row with the highest annotator agreement. That
  drops 227 rows: 121 duplicate groups covering 348 rows, 12 of which had conflicting
  labels. It is only 0.9% of the data, so the leakage it prevents is small here, but the
  check is cheap and the failure mode is silent when you skip it.
* **The vectoriser is fit on the training split only.** `scripts/train_baseline.py` calls
  `fit_transform` on train and `transform` on val and test. Fitting the vocabulary on all
  the text is an easy way to leak the test set into the model.

Validation is used for the C search in the two logistic-regression runs and for picking
the best epoch in the transformer runs. The test split is scored once per run, and
`scripts/train_transformer.py` refuses to score it before training has finished.

## The models

**Classical.** `TfidfVectorizer` with word 1-2 grams, `min_df=2`, sublinear TF, 31,853
features, then either logistic regression (C chosen on validation from {0.25, 1, 4}) or a
linear SVM. The `balanced` variants set `class_weight="balanced"`, which weights each class
by `n / (3 * n_class)`. Nothing else is tuned.

**Transformer.** `prajjwal1/bert-tiny`: 2 layers, hidden size 128, 4.4M parameters. Hand
written PyTorch loop, no `Trainer`: AdamW, linear warmup over 10% of steps then linear
decay, gradient clipping at 1.0, batch size 64, max length 48 tokens, up to 5 epochs,
best epoch chosen on validation macro-F1. The `balanced` variant puts the same weights
into the cross-entropy loss.

Why such a small transformer: the machine this was built on has one CPU core and no GPU.
bert-tiny runs an epoch in about 35 seconds, which made a real ablation possible tonight;
DistilBERT would have been roughly 10x slower for a gain I could not have measured
properly in the time available. `scripts/train_transformer.py --model` takes any
`AutoModelForSequenceClassification` checkpoint, so the same harness runs on a GPU with a
bigger model by changing one flag.

The trainer is resumable on purpose: `--max-seconds` trains as many epochs as fit in the
process cap, saves state and exits, and the next call continues. That is a constraint of
the build machine, not a design preference, and it is why `run_all.sh` calls it in a loop.

## Results in detail

Full artifacts per run are in `runs/<name>/`: `metrics.json` (all metrics, intervals,
confusion matrix), `config.json` (exact settings and environment), `val_metrics.json`,
`val_history.json` for the transformers, and both confusion matrices as PNGs.

**TF-IDF + linear SVM, balanced** (best macro-F1):

|  | predicted hate | predicted offensive | predicted neither | recall |
| --- | --- | --- | --- | --- |
| **true hate** (212) | 87 | 105 | 20 | 0.410 |
| **true offensive** (2,854) | 71 | 2,681 | 102 | 0.939 |
| **true neither** (618) | 8 | 57 | 553 | 0.895 |

![Confusion matrix, row-normalised, TF-IDF + linear SVM](runs/tfidf_svm_balanced/confusion_matrix_normalized.png)

Per-class precision / recall / F1: hate 0.524 / 0.410 / 0.460, offensive 0.943 / 0.939 /
0.941, neither 0.819 / 0.895 / 0.855. Accuracy 0.9015, macro-F1 0.7523 [0.7276, 0.7777],
weighted-F1 0.8991.

**bert-tiny, unweighted** is the cautionary tale: accuracy 0.8993, macro-F1 0.6300, and a
hate-class confusion row of `[11, 165, 36]`. It gets 96% of offensive tweets right by
learning to say `offensive` almost always, and its hate-class F1 is 0.089.

**bert-tiny, balanced** flips that: hate recall 0.632 but precision 0.218, and offensive
recall drops to 0.804. This is the trade you are making, and it is a product decision, not
a modelling one: 0.632 recall at 0.218 precision means roughly three and a half false flags
for every correct one. The balanced SVM sits at 0.410 recall and 0.524 precision, about
0.9 false flags per correct one. Neither is right until someone decides what a false flag
costs compared to a miss.

## Is the difference real?

Two intervals that overlap is not a test. `scripts/compare.py` runs a paired bootstrap:
resample the test rows once, score both models on the same resample, and look at the
distribution of the difference. The interval on the difference is much tighter than the
two separate intervals.

Against `tfidf_svm_balanced`:

| run | Δ macro-F1 | 95% CI | P(not better) |
| --- | --- | --- | --- |
| tfidf_logreg_balanced | -0.0075 | [-0.0244, +0.0093] | 0.805 |
| bert_tiny_balanced_lr3e4 | -0.0270 | [-0.0507, -0.0033] | 0.989 |
| tfidf_logreg | -0.0550 | [-0.0771, -0.0339] | 1.000 |
| bert_tiny_balanced | -0.0672 | [-0.0899, -0.0459] | 1.000 |
| bert_tiny | -0.1223 | [-0.1478, -0.0953] | 1.000 |

The two balanced linear models are statistically indistinguishable. The transformer gap is
small but not explainable by test-set noise. `P(not better)` bottoms out at 0.001 with
1,000 resamples, so read 1.000 as "at or below the resolution of this test".

## Where the errors are

`scripts/analyze.py` breaks accuracy down by annotator agreement, using the vote counts
that ship with the data.

| run | unanimous (n=2,598) | 0.8-0.99 (n=59) | 0.6-0.79 (n=1,015) |
| --- | --- | --- | --- |
| tfidf_logreg | 0.959 | 0.949 | 0.744 |
| tfidf_svm_balanced | 0.957 | 0.966 | 0.761 |
| bert_tiny | 0.961 | 0.932 | 0.744 |
| bert_tiny_balanced_lr3e4 | 0.923 | 0.864 | 0.700 |

![Accuracy by annotator agreement](runs/error_analysis.png)

(The 12 items below 0.6 agreement are left out of that table; there are too few to read.)

29.5% of the test set is not unanimous. On items the annotators agreed on, every model is
around 0.96; on items where they split 2-1, every model drops to roughly 0.70-0.76. The
confound to state honestly: contested items skew heavily toward the minority classes
(16.3% hate among contested items against 1.7% among unanimous ones), so part of that gap
is class mix rather than pure label noise. Both effects point the same way, which is that
the ceiling here is partly the labels.

The errors that remain on the best model are mostly the boundary the task itself makes
fuzzy: 105 of 212 hate tweets predicted `offensive`, and 71 offensive tweets predicted
`hate`. Nothing in the data separates those two categories cleanly; the annotators
themselves did not agree on where the line is.

## Failure modes and limitations

* **The label boundary is a convention, not a fact.** `hate` and `offensive` overlap, and
  the annotators disagreed on 29.5% of items. A model trained on these labels learns the
  majority annotator's line, not an objective one.
* **Accuracy is the wrong headline metric.** Demonstrated above: 0.7747 for free, and
  0.8993 for a model that finds 5% of the hate speech.
* **The threshold is untuned.** Every run uses `argmax`. There is no calibration step and
  no abstain option. A production version needs a review queue, a chosen operating point,
  and calibration measured on held-out data.
* **Truncation at 48 tokens** cuts off about 11% of tweets (token p99 is 81). That was a
  deliberate cost decision for CPU training, and it caps the achievable score.
* **One seed per configuration.** Transformer results move by a few points across seeds.
  The paired bootstrap covers test-set sampling noise, not run-to-run training variance,
  so read gaps under about 0.02 macro-F1 as provisional.
* **Domain and time shift.** These are 2017 English tweets sampled by hate keyword.
  Vocabulary, slang and platform norms have moved, and the base rates here are not a live
  feed's base rates.
* **The classical models cannot generalise past their vocabulary.** TF-IDF has no notion
  of an unseen word, which is part of why it wins on 17k short documents and would lose
  on data with more lexical variety.
* **Not a moderation system.** Three coarse classes, no severity, no target group, no
  context (who is speaking, about whom), no appeal path. Treat this as a measurement
  exercise, not a product.

## What I learned

* I started with accuracy and it lied to me twice: the majority-class floor was 77.5%, and
  my first fine-tuned model hit 89.9% while catching 5% of the class the project exists
  for. Per-class recall is the number I now look at first.
* Class weighting moved macro-F1 more than any architecture change I tried: 0.6300 to
  0.6851 for the transformer, 0.6973 to 0.7448 for logistic regression. The loss function
  mattered more than the model.
* Learning rate mattered as much as architecture. The same bert-tiny, same epochs, at
  3e-4 instead of 1e-4 went from 0.6851 to 0.7253 macro-F1. I would have reported the
  lower number as "transformers do not work here" if I had stopped at one setting.
* A 0.6-second TF-IDF + SVM beat everything I fine-tuned on one CPU core. I did not expect
  that to hold up under a paired bootstrap, and it did, by a small margin. Baseline first,
  and make the baseline strong, or the comparison means nothing.
* Writing the harness before the models made the rest cheap. Adding a model became one
  command, and the expensive part of the project was training, not analysis.
* Removing near-duplicates before splitting found 121 duplicate groups and 12 with
  conflicting labels. It changed nothing in the final numbers, which is exactly why I would
  check it again on any dataset I did not prepare myself.

## Reproducing

```bash
pip install -r requirements.txt
./run_all.sh                      # everything, in order
```

Or step by step:

```bash
python3 scripts/fetch_data.py                                  # download + verify sha256
python3 scripts/prepare.py                                     # dedupe, split, stats
python3 scripts/train_baseline.py --variant tfidf_svm_balanced # one baseline
python3 scripts/train_transformer.py --run-name bert_tiny --class-weight balanced \
        --max-epochs 4 --evaluate-test                         # re-run until it prints DONE
python3 scripts/compare.py                                     # comparison table + chart
python3 scripts/analyze.py                                     # agreement + error analysis
```

Measured on the build machine: 1 vCPU (Xeon 6975P-C), 1.9 GiB RAM, no GPU, Python 3.10,
scikit-learn 1.7.2, torch 2.14.1+cpu, transformers 4.57.6. Baselines train in under a
second each; each transformer epoch takes about 35 seconds. The whole pipeline is a few
minutes of compute.

## Layout

```
scripts/fetch_data.py       download the CSV, verify the checksum
scripts/prepare.py          normalise for dedupe, drop duplicates, stratified split
scripts/train_baseline.py   majority / TF-IDF + logistic regression / TF-IDF + SVM
scripts/train_transformer.py fine-tune any HF sequence classifier, resumable
scripts/compare.py          comparison table, paired bootstrap, chart
scripts/analyze.py          accuracy by annotator agreement, confusion pairs
src/harness.py              metrics, bootstrap intervals, confusion plots, run artifacts
src/data.py                 split loading
runs/<name>/                metrics, config, confusion matrices per run
WALKTHROUGH.md              short summary: scripts, likely interview questions, answers
```

`src/harness.py` computes every metric from the 3x3 confusion matrix, so the point estimate
and the bootstrap come from the same code path, and it asserts the point estimate against
scikit-learn on every call. If the two disagree, the run fails rather than reporting a
number.

## Reference

Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech Detection
and the Problem of Offensive Language*. ICWSM. https://arxiv.org/abs/1703.04009
