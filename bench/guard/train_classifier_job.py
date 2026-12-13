# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.4", "transformers>=4.48", "huggingface_hub>=0.26", "scikit-learn>=1.5"]
# ///
"""Fine-tune a small encoder as the classifier rung. Runs on Hugging Face Jobs:

  hf jobs uv run --flavor t4-small --timeout 45m --secrets HF_TOKEN bench/guard/train_classifier_job.py \
      --train-file train_v1.jsonl --tag v1

Reads the windows from a private dataset repo, trains, scores the dev split, and pushes the model to a
private model repo. Prints a JSON report as the last line of the log.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from huggingface_hub import HfApi, hf_hub_download
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def load(repo: str, name: str) -> list[dict]:
    path = hf_hub_download(repo, name, repo_type="dataset", token=os.environ.get("HF_TOKEN"))
    return [json.loads(x) for x in open(path) if x.strip()]


def batches(rows: list[dict], size: int, shuffle: bool, rng: random.Random) -> list[list[dict]]:
    # Bucket by length so that padding stays small; shuffle the buckets.
    order = sorted(rows, key=lambda r: len(r["text"]))
    out = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-repo", default="ritwika96/support-guard-train")
    ap.add_argument("--model-repo", default="ritwika96/support-guard-modernbert")
    ap.add_argument("--base", default="answerdotai/ModernBERT-base")
    ap.add_argument("--train-file", default="train_v1.jsonl")
    ap.add_argument("--dev-file", default="dev.jsonl")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    t_start = time.time()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, dev = load(a.data_repo, a.train_file), load(a.data_repo, a.dev_file)
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    t_train = time.time()
    model.train()
    for epoch in range(a.epochs):
        total = 0.0
        for b in batches(train, a.batch, True, rng):
            enc = tok([r["text"] for r in b], truncation=True, max_length=a.max_length, padding=True, return_tensors="pt").to(device)
            labels = torch.tensor([r["label"] for r in b], device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**enc, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1}: mean loss {total / max(1, len(train) // a.batch):.4f}", flush=True)
    train_s = time.time() - t_train
    model.eval()
    scores, labels = [], []
    with torch.inference_mode():
        for b in batches(dev, 64, False, rng):
            enc = tok([r["text"] for r in b], truncation=True, max_length=a.max_length, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                p = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1]
            scores += p.tolist()
            labels += [r["label"] for r in b]
    auc = roc_auc_score(labels, scores)
    model = model.float()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(a.model_repo, private=True, exist_ok=True)
    out = f"/tmp/model_{a.tag}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    report = {"tag": a.tag, "base": a.base, "train_file": a.train_file, "train_rows": len(train),
              "train_positive": sum(r["label"] for r in train), "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
              "max_length": a.max_length, "device": dev_name, "train_seconds": round(train_s, 1), "dev_auroc": round(auc, 4),
              "dev_rows": len(dev)}
    with open(f"{out}/training_report.json", "w") as f:
        json.dump(report, f, indent=1)
    commit = api.upload_folder(folder_path=out, repo_id=a.model_repo, commit_message=f"{a.tag}: trained on {a.train_file}")
    report["commit"] = commit.oid
    report["job_seconds"] = round(time.time() - t_start, 1)
    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
