"""Pair each message with bank questions: some semantically close (e5 embeddings), some random.

python pipeline/pair.py --messages data/gen/messages.jsonl --bank data/gen/bank.jsonl --out data/gen/paired.jsonl
"""
from __future__ import annotations

import argparse
import json
import random

import torch
from transformers import AutoModel, AutoTokenizer

PER_TYPE = {"noul": (2, 2), "choice": (1, 1), "score": (1, 0), "span": (1, 1)}  # (close, random)


def embed(texts, tok, model, device, prefix):
    out = []
    for i in range(0, len(texts), 128):
        b = tok([prefix + t for t in texts[i:i + 128]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embedder", default="intfloat/multilingual-e5-small")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.embedder)
    model = AutoModel.from_pretrained(a.embedder).to(device).eval()
    msgs = [json.loads(l) for l in open(a.messages, encoding="utf-8")]
    bank = [json.loads(l) for l in open(a.bank, encoding="utf-8")]
    M = embed([m["state"] for m in msgs], tok, model, device, "query: ")
    by_type = {t: [i for i, q in enumerate(bank) if q["type"] == t] for t in PER_TYPE}
    Q = {t: embed([bank[i]["text"] + " " + " ".join(bank[i].get("options", [])) for i in ids], tok, model, device, "query: ")
         for t, ids in by_type.items() if ids}
    with open(a.out, "w", encoding="utf-8") as f:
        for mi, m in enumerate(msgs):
            qs = []
            for t, (n_close, n_rand) in PER_TYPE.items():
                ids = by_type.get(t) or []
                if not ids:
                    continue
                sims = Q[t] @ M[mi]
                top = sims.topk(min(len(ids), 20)).indices.tolist()
                pick = rng.sample(top, min(n_close, len(top)))
                pick += rng.sample(range(len(ids)), min(n_rand, len(ids)))
                for j in dict.fromkeys(pick):
                    qs.append(dict(bank[ids[j]]))
            f.write(json.dumps({**m, "questions": qs}, ensure_ascii=False) + "\n")
    print(len(msgs), "messages paired ->", a.out)


if __name__ == "__main__":
    main()
