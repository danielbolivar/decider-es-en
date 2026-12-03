"""Train a Decider from a BERT-style checkpoint on decision JSONL files.

python -m decider.train --base ext/e5-small --train a.jsonl b.jsonl --val v.jsonl --out runs/x
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .batch import batches, load_jsonl, prepare
from .losses import run, score
from .model import Decider, from_bert
from .tokenizer import Unigram
from .vocab import prune


def texts_of(exs):
    for ex in exs:
        yield ex["state"]
        for q in ex["questions"]:
            yield q["text"]
            yield from q.get("options") or []


def evaluate(model, items, device, max_tokens=8192):
    model.eval()
    preds = []
    with torch.no_grad():
        for bi in batches(items, max_tokens, shuffle=False):
            preds += run(model, [items[i] for i in bi], device, with_loss=False)[1]
    model.train()
    return score(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", default=[])
    ap.add_argument("--vocab-texts", nargs="*", default=[], help="extra JSONL/TXT files to count tokens on")
    ap.add_argument("--vocab", type=int, default=20000)
    ap.add_argument("--tokenizer", help="reuse a pruned tokenizer.json (skips pruning)")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--ff", type=int)
    ap.add_argument("--init", help="continue from a Decider checkpoint (model.pt)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-limit", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (skip on GPUs without tensor cores, e.g. GTX 16xx)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ex = [ex for p in a.train for ex in load_jsonl(p)]
    val_ex = [ex for p in a.val for ex in load_jsonl(p)]
    random.Random(1).shuffle(val_ex)
    val_ex = val_ex[:a.val_limit]
    from safetensors.torch import load_file
    sd = load_file(os.path.join(a.base, "model.safetensors"))
    if a.tokenizer:
        tok = Unigram.load(a.tokenizer)
        keep_ids = json.load(open(a.tokenizer.replace("tokenizer.json", "keep_ids.json")))
    else:
        extra = []
        for p in a.vocab_texts:
            if p.endswith(".jsonl"):
                extra += list(texts_of(load_jsonl(p)))
            else:
                extra += open(p, encoding="utf-8").read().splitlines()
        tok, keep_ids = prune(os.path.join(a.base, "tokenizer.json"), list(texts_of(train_ex)) + extra, a.vocab)
    tok.save(os.path.join(a.out, "tokenizer.json"))
    json.dump(keep_ids, open(os.path.join(a.out, "keep_ids.json"), "w"))
    model = from_bert(sd, keep_ids, len(tok.specials), layers=a.layers, ff=a.ff)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu"))
    model.to(device)
    print(f"vocab {len(tok)}+{len(tok.specials)}  params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device {device}", flush=True)

    t0 = time.time()
    tr = [x for x in (prepare(tok, ex) for ex in train_ex) if x]
    va = [x for x in (prepare(tok, ex) for ex in val_ex) if x]
    print(f"prepared {len(tr)} train / {len(va)} val in {time.time() - t0:.0f}s", flush=True)

    head_names = [n for n, _ in model.named_parameters() if not (n.startswith("blocks") or n in ("word.weight", "posemb.weight", "type0") or n.startswith("eln"))]
    groups = [{"params": [p for n, p in model.named_parameters() if n not in head_names], "lr": a.lr},
              {"params": [p for n, p in model.named_parameters() if n in head_names], "lr": a.head_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base_lrs = [g["lr"] for g in groups]
    warm = int(a.warmup * a.steps)
    step, epoch, log = 0, 0, []
    use_amp = device == "cuda" and a.amp
    scaler = torch.amp.GradScaler(enabled=use_amp)
    model.train()
    t0 = time.time()
    while step < a.steps:
        for bi in batches(tr, a.max_tokens, seed=a.seed + epoch):
            f = step / max(1, warm) if step < warm else max(0.0, (a.steps - step) / max(1, a.steps - warm))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * f
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                losses, _ = run(model, [tr[i] for i in bi], device)
            parts = {k: torch.stack(v).mean() for k, v in losses.items() if v}
            loss = sum(parts.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.3f} " + " ".join(f"{k}={v.item():.3f}" for k, v in parts.items())
                      + f" {time.time() - t0:.0f}s", flush=True)
            if va and (step % a.eval_every == 0 or step == a.steps):
                r = evaluate(model, va, device)
                print("eval", step, json.dumps(r), flush=True)
                log.append({"step": step, **r})
                torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
                json.dump({"cfg": model.cfg, "args": vars(a), "log": log}, open(os.path.join(a.out, "run.json"), "w"), indent=1)
            if step >= a.steps:
                break
        epoch += 1
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    json.dump({"cfg": model.cfg, "args": vars(a), "log": log}, open(os.path.join(a.out, "run.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
