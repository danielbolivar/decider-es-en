"""Label every question with a teacher: next-token probabilities from the local LLM.

noul   -> P(Yes) / (P(Yes) + P(No))
choice -> distribution over option letters
score  -> distribution over level letters
span   -> the LLM copies the words; kept only when they are found in the message (programmatic check)

python pipeline/label.py --inp data/gen/questioned.jsonl --out data/gen/labeled.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

from llm import LLM

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SYS = "You read one message and answer one question about it. Be precise and literal."


def msg_block(m):
    return f"Message:\n<<<{m}>>>\n\n"


async def label_noul(llm, m, q):
    p = await llm.apply_template([{"role": "system", "content": SYS}, {"role": "user", "content":
        msg_block(m) + f"Statement: {q['text']}\nIs this statement true about the message? Answer with only Yes or No."}])
    pr = await llm.next_token_probs(p)
    y = sum(v for k, v in pr.items() if k.strip().lower() in ("yes", "sí", "si"))
    n = sum(v for k, v in pr.items() if k.strip().lower() == "no")
    if y + n < 0.5:
        return None
    return y / (y + n)


async def label_options(llm, m, q):
    opts = q["options"]
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    kind = "Pick the option that fits best." if q["type"] == "choice" else "Pick the level that fits best (levels go from lowest to highest)."
    p = await llm.apply_template([{"role": "system", "content": SYS}, {"role": "user", "content":
        msg_block(m) + f"Question: {q['text']}\n{lines}\n{kind} Answer with only the letter."}])
    pr = await llm.next_token_probs(p, n_probs=max(20, len(opts) + 5))
    dist = [sum(v for k, v in pr.items() if k.strip() == LETTERS[i]) for i in range(len(opts))]
    s = sum(dist)
    if s < 0.5:
        return None
    return [d / s for d in dist]


def find_span(m, ans):
    a = ans.strip().strip('"\'“”«».').strip()
    if not a or a.upper().startswith("NONE"):
        return "null"
    i = m.find(a)
    if i < 0:
        i = m.lower().find(a.lower())
    if i < 0:
        return None
    return [i, i + len(a)]


async def label_span(llm, m, q):
    txt = await llm.chat([{"role": "system", "content": SYS}, {"role": "user", "content":
        msg_block(m) + f"Request: {q['text']}\nCopy the exact words from the message that answer this, with no changes. "
        "If the message does not contain it, answer NONE. Answer with only the words or NONE."}],
        temperature=0, max_tokens=40)
    s = find_span(m, txt.split("\n")[0])
    if s is None:
        return "drop"  # the teacher's words are not in the message: no label
    return None if s == "null" else s


async def label_ex(llm, ex, types=("noul", "choice", "score", "span")):
    m = ex["state"]
    out = []
    for q in ex["questions"]:
        if q["type"] not in types:
            out.append(q)  # left for another teacher
            continue
        try:
            if q["type"] == "noul":
                t = await label_noul(llm, m, q)
            elif q["type"] in ("choice", "score"):
                t = await label_options(llm, m, q)
            else:
                t = await label_span(llm, m, q)
                if t == "drop":
                    continue
        except Exception as e:  # keep going on a bad request
            print("error", e)
            continue
        if t is None and q["type"] != "span":
            continue
        out.append({**q, "target": t, "teacher": "qwen3-4b-instruct-2507"})
    return {**ex, "questions": out}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--types", default="noul,choice,score,span", help="comma list of question types to label")
    a = ap.parse_args()
    types = tuple(a.types.split(","))
    exs = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    done = sum(1 for _ in open(a.out, encoding="utf-8")) if os.path.exists(a.out) else 0
    llm = LLM(parallel=a.parallel)
    with open(a.out, "a", encoding="utf-8") as f:
        step = a.parallel * 4
        for i in range(done, len(exs), step):
            res = await asyncio.gather(*(label_ex(llm, ex, types) for ex in exs[i:i + step]))
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(min(i + step, len(exs)), "/", len(exs), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
