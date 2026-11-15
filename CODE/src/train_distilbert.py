"""
CSE 573 Group 21 - DistilBERT fine-tuning (Feng Zhang)

Fine-tunes distilbert-base-uncased on the two shared splits (standard, category),
tunes learning rate / epoch on validation (CG F1), and exports test predictions in the
group's common format:  review_id, true_label, pred_label, score_CG
  - labels: OR = 0 (human-written), CG = 1 (computer-generated)
  - score_CG: softmax probability of CG (NOT a margin)

Usage (from the package / repo root):
  python CODE/src/train_distilbert.py
  python CODE/src/train_distilbert.py --lrs 2e-5 --epochs 1 --limit 500   # quick smoke test
"""
import argparse
import copy
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
import transformers

LABEL_MAP = {"OR": 0, "CG": 1}


# --------------------------------------------------------------------------- data
def load_reviews(raw_path: Path) -> pd.DataFrame:
    """Rebuild review IDs exactly like CODE/src/prepare_data.py (ID assigned BEFORE de-dup)."""
    df = pd.read_csv(raw_path)
    df.insert(0, "review_id", np.arange(len(df)))
    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.drop_duplicates(subset=["text_"], keep="first").reset_index(drop=True)
    df["text_"] = df["text_"].astype(str)
    return df[["review_id", "category", "label_id", "text_"]]


def load_split(df: pd.DataFrame, splits_dir: Path, name: str, part: str) -> pd.DataFrame:
    ids = pd.read_csv(splits_dir / f"{name}_{part}_ids.csv")["review_id"]
    sub = df[df["review_id"].isin(set(ids))]
    if len(sub) != len(ids):
        raise ValueError(f"{name}/{part}: {len(ids)} ids in split file but {len(sub)} matched reviews")
    return sub.sort_values("review_id").reset_index(drop=True)


class EncodedDataset(Dataset):
    def __init__(self, enc, labels):
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "labels": self.labels[i],
        }


def make_dataset(tokenizer, sub: pd.DataFrame, max_length: int) -> EncodedDataset:
    enc = tokenizer(sub["text_"].tolist(), truncation=True, max_length=max_length)
    return EncodedDataset(enc, sub["label_id"].tolist())


# --------------------------------------------------------------------------- utils
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0
    )
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_CG": p, "recall_CG": r, "f1_CG": f}


@torch.no_grad()
def predict(model, loader, device, use_bf16):
    model.eval()
    probs, losses = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**batch)
        losses.append(out.loss.float().item() * batch["labels"].size(0))
        probs.append(torch.softmax(out.logits.float(), dim=-1)[:, 1].cpu())
    probs = torch.cat(probs).numpy()
    loss = sum(losses) / len(probs)
    return probs, loss


# --------------------------------------------------------------------------- token analysis
def token_length_analysis(tokenizer, texts, out_dir: Path, cap: int, split_name="standard", override=0):
    lengths = np.array([len(x) for x in tokenizer(list(texts), truncation=False)["input_ids"]])
    pct = {f"p{q}": float(np.percentile(lengths, q)) for q in (50, 75, 90, 95, 98, 99, 99.5)}
    p99 = pct["p99"]
    chosen = override or int(min(cap, 32 * math.ceil(p99 / 32)))
    stats = {
        "source": f"{split_name} train split (no val/test text used)",
        "n_reviews": int(len(lengths)),
        "mean": float(lengths.mean()),
        "max": int(lengths.max()),
        **pct,
        "rule": "max_length = p99 rounded up to a multiple of 32, capped at %d" % cap,
        "chosen_max_length": chosen,
        "pct_truncated_at_chosen": float((lengths > chosen).mean() * 100),
    }
    for L in (128, 192, 256, 320, 384, 512):
        stats[f"pct_truncated_at_{L}"] = float((lengths > L).mean() * 100)
    pd.Series(lengths, name="n_tokens").to_csv(out_dir / f"token_lengths_{split_name}_train.csv", index=False)
    with open(out_dir / f"token_length_stats_{split_name}.json", "w") as f:
        json.dump(stats, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(np.minimum(lengths, 600), bins=60, color="#4C72B0")
        ax.axvline(chosen, color="#C44E52", ls="--", label=f"max_length = {chosen}")
        ax.set_xlabel("tokens per review (DistilBERT tokenizer, clipped at 600)")
        ax.set_ylabel("reviews")
        ax.set_title(f"Token length distribution - {split_name} train split")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"token_length_hist_{split_name}.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print(f"[warn] could not draw histogram: {e}")
    return chosen, stats


# --------------------------------------------------------------------------- training
def train_one(args, split_name, lr, tokenizer, ds_train, ds_val, y_val, device, collator, log_rows):
    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label={0: "OR", 1: "CG"}, label2id=LABEL_MAP
    ).to(device)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, generator=g,
                              collate_fn=collator, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=args.eval_batch_size, shuffle=False,
                            collate_fn=collator, num_workers=args.workers, pin_memory=True)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(args.warmup_ratio * total), total)

    best = {"f1_CG": -1.0}
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, n = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            run_loss += out.loss.item() * batch["labels"].size(0)
            n += batch["labels"].size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = time.time() - t0

        probs, val_loss = predict(model, val_loader, device, args.bf16)
        m = metrics(y_val, (probs >= 0.5).astype(int))
        row = {"split": split_name, "lr": lr, "epoch": epoch, "train_loss": run_loss / n,
               "val_loss": val_loss, **m, "epoch_train_seconds": train_sec}
        log_rows.append(row)
        print(f"  [{split_name}] lr={lr:g} epoch={epoch}  train_loss={row['train_loss']:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={m['accuracy']:.4f}  val_F1(CG)={m['f1_CG']:.4f}  "
              f"({train_sec:.0f}s)", flush=True)
        if (m["f1_CG"], m["accuracy"]) > (best["f1_CG"], best.get("accuracy", -1)):
            best = {**row}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del model, optim
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best, best_state


def run_split(args, split_name, df, tokenizer, max_length, device, collator, log_rows):
    print(f"\n========== split: {split_name} ==========", flush=True)
    tr = load_split(df, args.splits_dir, split_name, "train")
    va = load_split(df, args.splits_dir, split_name, "val")
    te = load_split(df, args.splits_dir, split_name, "test")
    if args.limit:
        tr, va, te = (x.sample(min(len(x), args.limit), random_state=args.seed).sort_values("review_id")
                      .reset_index(drop=True) for x in (tr, va, te))
    print(f"  train={len(tr)}  val={len(va)}  test={len(te)}", flush=True)
    if split_name == "category":
        cats = {p: sorted(x["category"].unique()) for p, x in (("train", tr), ("val", va), ("test", te))}
        print(f"  categories: {cats}", flush=True)

    ds_tr = make_dataset(tokenizer, tr, max_length)
    ds_va = make_dataset(tokenizer, va, max_length)
    ds_te = make_dataset(tokenizer, te, max_length)
    y_val = va["label_id"].to_numpy()

    t_split = time.time()
    best_overall, best_state = {"f1_CG": -1.0, "accuracy": -1.0}, None
    for lr in args.lrs:
        best, state = train_one(args, split_name, lr, tokenizer, ds_tr, ds_va, y_val, device, collator, log_rows)
        if (best["f1_CG"], best["accuracy"]) > (best_overall["f1_CG"], best_overall["accuracy"]):
            best_overall, best_state = best, state
    tuning_seconds = time.time() - t_split
    print(f"  -> selected lr={best_overall['lr']:g}, epoch={best_overall['epoch']} "
          f"(val F1(CG)={best_overall['f1_CG']:.4f})", flush=True)

    # rebuild best model and predict the untouched test partition
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label={0: "OR", 1: "CG"}, label2id=LABEL_MAP)
    model.load_state_dict(best_state)
    model.to(device)
    test_loader = DataLoader(ds_te, batch_size=args.eval_batch_size, shuffle=False,
                             collate_fn=collator, num_workers=args.workers, pin_memory=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    probs, _ = predict(model, test_loader, device, args.bf16)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.time() - t0

    pred = (probs >= 0.5).astype(int)
    out = pd.DataFrame({"review_id": te["review_id"], "true_label": te["label_id"],
                        "pred_label": pred, "score_CG": probs.round(6)})
    out_csv = args.out_dir / f"distilbert_{split_name}.csv"
    out.to_csv(out_csv, index=False)
    test_m = metrics(te["label_id"].to_numpy(), pred)
    cm = confusion_matrix(te["label_id"], pred, labels=[0, 1]).tolist()
    print(f"  test: acc={test_m['accuracy']:.4f}  F1(CG)={test_m['f1_CG']:.4f}  -> {out_csv}", flush=True)

    per_cat = {}
    if split_name == "category":
        for c, idx in te.groupby("category").groups.items():
            per_cat[c] = metrics(te.loc[idx, "label_id"].to_numpy(), pred[np.asarray(list(idx))])

    if args.models_dir:
        mdir = args.models_dir / f"distilbert_{split_name}"
        model.save_pretrained(mdir)
        tokenizer.save_pretrained(mdir)
        with open(mdir / "inference_config.json", "w") as f:
            json.dump({"max_length": max_length, "labels": {"0": "OR", "1": "CG"},
                       "score_CG": "softmax probability of class 1 (CG)", "threshold": 0.5,
                       "selected_lr": best_overall["lr"], "selected_epoch": best_overall["epoch"]}, f, indent=2)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "selected_lr": best_overall["lr"], "selected_epoch": best_overall["epoch"],
        "val_at_selection": {k: best_overall[k] for k in ("accuracy", "precision_CG", "recall_CG", "f1_CG", "val_loss")},
        "test_metrics_sanity_check": test_m, "test_confusion_matrix[[TN,FP],[FN,TP]]": cm,
        "test_metrics_per_unseen_category": per_cat,
        "tuning_train_seconds_all_lrs": tuning_seconds,
        "train_seconds_selected_config": sum(r["epoch_train_seconds"] for r in log_rows
                                             if r["split"] == split_name and r["lr"] == best_overall["lr"]
                                             and r["epoch"] <= best_overall["epoch"]),
        "test_inference_seconds": infer_sec,
        "test_inference_ms_per_review": 1000 * infer_sec / len(te),
        "predictions_file": out_csv.name,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("DATA/raw/fake_reviews.csv"))
    ap.add_argument("--splits_dir", type=Path, default=Path("DATA/splits"))
    ap.add_argument("--out_dir", type=Path, default=Path("EVALUATIONS"))
    ap.add_argument("--models_dir", type=Path, default=Path("DATA/models"), help="'' to skip saving weights")
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--splits", nargs="+", default=["standard", "category"])
    ap.add_argument("--lrs", nargs="+", type=float, default=[2e-5, 3e-5, 5e-5])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_length", type=int, default=0, help="0 = choose from token-length analysis")
    ap.add_argument("--max_length_cap", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="subsample each partition (smoke test only)")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    args.models_dir = args.models_dir if str(args.models_dir) not in ("", ".") else None

    if args.limit:
        # Smoke weights and predictions must never replace final experiment artifacts.
        args.out_dir = args.out_dir / "smoke"
        args.models_dir = args.out_dir / "models" if args.models_dir else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.models_dir:
        args.models_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise SystemExit("No GPU visible (torch.cuda.is_available() is False). Did you request gpu:a100:1?")
    args.bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"device={device} ({gpu_name})  bf16={args.bf16}  torch={torch.__version__}  "
          f"transformers={transformers.__version__}", flush=True)

    t_all = time.time()
    set_seed(args.seed)
    df = load_reviews(args.raw)
    print(f"loaded {len(df)} reviews after de-dup", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    length_by_split, stats_by_split = {}, {}
    log_rows, results = [], {}
    for s in args.splits:
        training = load_split(df, args.splits_dir, s, "train")
        max_length, tok_stats = token_length_analysis(
            tokenizer, training["text_"], args.out_dir, args.max_length_cap, s, args.max_length)
        length_by_split[s], stats_by_split[s] = max_length, tok_stats
        results[s] = run_split(args, s, df, tokenizer, max_length, device, collator, log_rows)
        results[s]["max_length"] = max_length
        pd.DataFrame(log_rows).to_csv(args.out_dir / "distilbert_val_tuning.csv", index=False)

    info = {
        "model": args.model_name,
        "labels": {"OR": 0, "CG": 1},
        "score_CG": "softmax probability of CG (class 1); pred_label = score_CG >= 0.5",
        "selection_rule": "per split: best validation F1(CG) over lr x epoch (tie-break accuracy); test untouched until the end",
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "max_length_by_split": length_by_split,
        "token_length_stats_by_split": stats_by_split,
        "results": results,
        "environment": {"gpu": gpu_name, "torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__, "python": platform.python_version(),
                        "host": platform.node()},
        "total_wall_seconds": time.time() - t_all,
    }
    with open(args.out_dir / "distilbert_run_info.json", "w") as f:
        json.dump(info, f, indent=2, default=float)
    print(f"\nDone in {info['total_wall_seconds']/60:.1f} min. Outputs in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
