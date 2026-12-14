#!/usr/bin/env python3
"""Fine-tune a small transformer with a hand-written PyTorch loop.

Two deliberate choices:

* No Trainer abstraction. Every step is visible: tokenise, shuffle, forward,
  cross-entropy, backward, clip, step, linear warmup then decay. The README
  explains it, so the code had better not hide it.
* Resumable. The machine this was built on caps one process at roughly two
  minutes, so --max-seconds trains as many epochs as fit, saves state and exits.
  Call it again to continue. The test split is scored once, and only after every
  epoch has been trained, so no result here is contaminated by peeking.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, harness  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prajjwal1/bert-tiny")
    p.add_argument("--run-name", default="bert_tiny")
    p.add_argument("--split-dir", default="data/processed")
    p.add_argument("--max-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seconds", type=float, default=95.0)
    p.add_argument("--evaluate-test", action="store_true")
    p.add_argument("--n-boot", type=int, default=1000)
    return p.parse_args()


def encode(texts, tokenizer, max_len):
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=False)
    ids = [torch.tensor(x, dtype=torch.long) for x in enc["input_ids"]]
    mask = [torch.tensor(x, dtype=torch.long) for x in enc["attention_mask"]]
    types = [torch.tensor(x, dtype=torch.long) for x in enc["token_type_ids"]] if "token_type_ids" in enc else None
    return ids, mask, types


def make_batch(indices, ids, mask, types, labels, pad_id):
    length = max(len(ids[i]) for i in indices)
    n = len(indices)
    input_ids = torch.full((n, length), pad_id, dtype=torch.long)
    attention = torch.zeros((n, length), dtype=torch.long)
    token_types = torch.zeros((n, length), dtype=torch.long) if types is not None else None
    for row, i in enumerate(indices):
        k = len(ids[i])
        input_ids[row, :k] = ids[i]
        attention[row, :k] = mask[i]
        if types is not None:
            token_types[row, :k] = types[i]
    batch = {"input_ids": input_ids, "attention_mask": attention,
             "labels": torch.tensor([int(labels[i]) for i in indices], dtype=torch.long)}
    if token_types is not None:
        batch["token_type_ids"] = token_types
    return batch


@torch.no_grad()
def predict_proba(model, ids, mask, types, labels, pad_id, batch_size=128):
    model.eval()
    probs = np.zeros((len(ids), len(harness.LABEL_NAMES)), dtype=np.float64)
    for start in range(0, len(ids), batch_size):
        idx = list(range(start, min(start + batch_size, len(ids))))
        batch = make_batch(idx, ids, mask, types, labels, pad_id)
        batch.pop("labels")
        logits = model(**batch).logits
        probs[idx] = torch.softmax(logits, dim=-1).numpy()
    return probs


def main() -> int:
    args = parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = os.path.join("runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    state_path = os.path.join(run_dir, "state.pt")
    best_path = os.path.join(run_dir, "best.pt")

    splits = data.load_all(args.split_dir)
    train, val, test = splits["train"], splits["val"], splits["test"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(harness.LABEL_NAMES))
    pad_id = tokenizer.pad_token_id or 0

    t_encode = time.time()
    tr_ids, tr_mask, tr_types = encode(train["text"], tokenizer, args.max_len)
    va_ids, va_mask, va_types = encode(val["text"], tokenizer, args.max_len)
    encode_seconds = time.time() - t_encode
    tr_labels = list(train["label"])

    steps_per_epoch = int(np.ceil(len(tr_ids) / args.batch_size))
    total_steps = steps_per_epoch * args.max_epochs
    warmup_steps = int(args.warmup_frac * total_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, warmup_steps), max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps)))
    )

    loss_weights = None
    if args.class_weight == "balanced":
        counts = train["label"].value_counts().sort_index().to_numpy(dtype=np.float64)
        w = len(train) / (len(counts) * counts)
        loss_weights = torch.tensor(w, dtype=torch.float32)
        print(f"class weights: {dict(zip(harness.LABEL_NAMES, np.round(w, 3)))}")
    criterion = torch.nn.CrossEntropyLoss(weight=loss_weights)

    epoch, steps_done, best_val_f1, history = 0, 0, -1.0, []
    if os.path.exists(state_path):
        state = torch.load(state_path, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch = state["epoch"]
        steps_done = state["steps_done"]
        best_val_f1 = state["best_val_f1"]
        history = state["history"]
        print(f"resumed at epoch {epoch}/{args.max_epochs}, step {steps_done}/{steps_per_epoch}")

    print(f"model={args.model} params={sum(p.numel() for p in model.parameters()):,} "
          f"train={len(tr_ids)} val={len(va_ids)} steps/epoch={steps_per_epoch} encode={encode_seconds:.1f}s")

    def save_state() -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "steps_done": steps_done,
                    "best_val_f1": best_val_f1, "history": history}, state_path)

    started = time.time()
    stop = False
    while epoch < args.max_epochs and not stop:
        order = np.random.default_rng(args.seed + epoch).permutation(len(tr_ids))
        model.train()
        running = 0.0
        done_this_epoch = 0
        for start in range(steps_done * args.batch_size, len(tr_ids), args.batch_size):
            idx = [int(i) for i in order[start:start + args.batch_size]]
            batch = make_batch(idx, tr_ids, tr_mask, tr_types, tr_labels, pad_id)
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           **({"token_type_ids": batch["token_type_ids"]} if "token_type_ids" in batch else {})).logits
            loss = criterion(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += float(loss.item())
            done_this_epoch += 1
            if time.time() - started > args.max_seconds:
                steps_done += done_this_epoch
                save_state()
                print(f"[partial] epoch {epoch} step {steps_done}/{steps_per_epoch} "
                      f"mean_loss={running / done_this_epoch:.4f} elapsed={time.time() - started:.0f}s -> state saved")
                print("RESUME")
                return 0
        steps_done = 0
        epoch += 1
        val_probs = predict_proba(model, va_ids, va_mask, va_types, list(val["label"]), pad_id)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = harness.classification_metrics(val["label"], val_pred)
        record = {"epoch": epoch, "train_loss": round(running / max(1, done_this_epoch), 4),
                  "val_accuracy": round(val_metrics["accuracy"], 4),
                  "val_macro_f1": round(val_metrics["macro"]["f1"], 4),
                  "val_hate_recall": round(val_metrics["per_class"]["hate"]["recall"], 4),
                  "seconds": round(time.time() - started, 1)}
        history.append(record)
        print(json.dumps(record))
        if val_metrics["macro"]["f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro"]["f1"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics}, best_path)
            print(f"  new best val macro-F1 {best_val_f1:.4f} -> best.pt")
        save_state()
        with open(os.path.join(run_dir, "val_history.json"), "w") as fh:
            json.dump(history, fh, indent=2)

    if epoch < args.max_epochs:
        print("RESUME")
        return 0

    if not args.evaluate_test:
        print(f"training complete ({epoch} epochs). re-run with --evaluate-test to score the test split.")
        print("DONE")
        return 0

    test_path = os.path.join(run_dir, "test_metrics.json")
    if os.path.exists(test_path):
        print(f"test already scored once for this run ({test_path}); refusing to score again.")
        print("DONE")
        return 0

    checkpoint = torch.load(best_path, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    te_ids, te_mask, te_types = encode(test["text"], tokenizer, args.max_len)
    test_probs = predict_proba(model, te_ids, te_mask, te_types, list(test["label"]), pad_id)
    test_pred = test_probs.argmax(axis=1)
    test_metrics = harness.metrics_with_ci(test["label"], test_pred, n_boot=args.n_boot, seed=args.seed)

    config = {
        "run_name": args.run_name,
        "family": "fine-tuned transformer",
        "model": args.model,
        "params": int(sum(p.numel() for p in model.parameters())),
        "split_dir": args.split_dir,
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_frac": args.warmup_frac,
        "class_weight": args.class_weight,
        "class_weights_used": None if loss_weights is None else [round(float(x), 4) for x in loss_weights],
        "seed": args.seed,
        "selected_epoch": int(checkpoint["epoch"]),
        "model_selection": "best validation macro-F1",
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "val_history": history,
        "best_val_macro_f1": round(best_val_f1, 4),
        "encode_seconds": round(encode_seconds, 1),
    }
    harness.save_run(run_dir, config, test_metrics, test["label"], test_pred,
                     outputs={f"p_{name}": test_probs[:, i] for i, name in enumerate(harness.LABEL_NAMES)},
                     extra_columns={"row_id": test["row_id"], "agreement": test["agreement"]})
    with open(test_path, "w") as fh:
        json.dump(test_metrics, fh, indent=2)
    harness.print_report(test_metrics, title=f"{args.run_name} - test (selected epoch {checkpoint['epoch']})")
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
