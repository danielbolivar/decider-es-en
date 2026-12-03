"""Blend teacher labels into one training target per question and write the final corpus.

target (LLM, label.py) and target_nli (label_nli.py) are averaged when both exist (weight --w-llm for the LLM).
Spans come from the LLM only. Questions with no label are dropped; messages with fewer than 2 questions too.
A held-out split (by message) is written for evaluation.

python pipeline/merge.py --inp data/gen/labeled.jsonl --train data/gen/train.jsonl --test data/gen/test.jsonl
"""
from __future__ import annotations

import argparse
import json
import random


def blend(q, w_llm):
    a, b = q.get("target", "missing"), q.get("target_nli", "missing")
    if q["type"] == "span":
        return a
    if a == "missing" and b == "missing":
        return "missing"
    if a == "missing":
        return b
    if b == "missing":
        return a
    if q["type"] == "noul":
        return w_llm * a + (1 - w_llm) * b
    return [w_llm * x + (1 - w_llm) * y for x, y in zip(a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--w-llm", type=float, default=0.6)
    a = ap.parse_args()
    rng = random.Random(0)
    n = {"train": 0, "test": 0, "q": 0}
    with open(a.train, "w", encoding="utf-8") as ft, open(a.test, "w", encoding="utf-8") as fe:
        for p in a.inp:
            for line in open(p, encoding="utf-8"):
                ex = json.loads(line)
                qs = []
                for q in ex["questions"]:
                    t = blend(q, a.w_llm)
                    if t == "missing":
                        continue
                    qs.append({k: q[k] for k in ("type", "text", "options") if k in q} | {"target": t})
                if len(qs) < 2:
                    continue
                out = {"state": ex["state"], "lang": ex.get("lang", "?"), "source": ex.get("source", "gen"), "questions": qs}
                split = "test" if rng.random() < a.test_frac else "train"
                (fe if split == "test" else ft).write(json.dumps(out, ensure_ascii=False) + "\n")
                n[split] += 1
                n["q"] += len(qs)
    print(n)


if __name__ == "__main__":
    main()
