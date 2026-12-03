"""Second teacher: a multilingual zero-shot NLI model (MoritzLaurer/bge-m3-zeroshot-v2.0, MIT).

noul   -> P(entailment) of the statement given the message
choice -> softmax over options of the entailment logit of "question: option"
score  -> same as choice
span   -> left to label.py (the LLM)
Writes "target_nli" next to any existing "target"; mix_teachers() in merge.py blends them.

python pipeline/label_nli.py --inp data/gen/paired.jsonl --out data/gen/nli.jsonl
"""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="MoritzLaurer/bge-m3-zeroshot-v2.0")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device).eval()  # fp32: no tensor cores on GTX 16xx
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]
    exs = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    pairs, where = [], []
    for ei, ex in enumerate(exs):
        for qi, q in enumerate(ex["questions"]):
            if q["type"] == "noul":
                pairs.append((ex["state"], q["text"])); where.append((ei, qi, -1))
            elif q["type"] in ("choice", "score"):
                for oi, o in enumerate(q["options"]):
                    pairs.append((ex["state"], f"{q['text']} {o}")); where.append((ei, qi, oi))
    logits = []
    for i in range(0, len(pairs), a.batch):
        b = pairs[i:i + a.batch]
        enc = tok([p for p, _ in b], [h for _, h in b], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            lg = model(**enc).logits.float()
        logits += [(float(torch.softmax(l, -1)[ent]), float(l[ent] - l[1 - ent])) for l in lg]
        if i % (a.batch * 50) == 0:
            print(i, "/", len(pairs), flush=True)
    opt_scores: dict = {}
    for (ei, qi, oi), (p, z) in zip(where, logits):
        q = exs[ei]["questions"][qi]
        if oi < 0:
            q["target_nli"] = p
        else:
            opt_scores.setdefault((ei, qi), {})[oi] = z
    for (ei, qi), d in opt_scores.items():
        z = torch.tensor([d[i] for i in range(len(d))])
        exs[ei]["questions"][qi]["target_nli"] = torch.softmax(z, -1).tolist()
    with open(a.out, "w", encoding="utf-8") as f:
        for ex in exs:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(len(pairs), "pairs labelled ->", a.out)


if __name__ == "__main__":
    main()
