#!/usr/bin/env bash
# Full pipeline. The transformer trainer is resumable, so it is called in a loop
# until it reports DONE; on a machine without a 2 minute process cap the first
# call finishes the whole thing.
set -euo pipefail

python3 scripts/fetch_data.py
python3 scripts/prepare.py

python3 scripts/train_baseline.py --variant majority
python3 scripts/train_baseline.py --variant tfidf_logreg --tune
python3 scripts/train_baseline.py --variant tfidf_logreg_balanced --tune
python3 scripts/train_baseline.py --variant tfidf_svm_balanced

run_transformer () {
  local name=$1; shift
  mkdir -p "runs/$name"
  until python3 scripts/train_transformer.py --run-name "$name" "$@" --evaluate-test \
        | tee -a "runs/$name/train.log" | grep -q '^DONE'; do :; done
}

run_transformer bert_tiny --class-weight none --max-epochs 4
run_transformer bert_tiny_balanced --class-weight balanced --max-epochs 4
run_transformer bert_tiny_balanced_lr3e4 --class-weight balanced --lr 3e-4 --max-epochs 5

python3 scripts/compare.py
python3 scripts/analyze.py
