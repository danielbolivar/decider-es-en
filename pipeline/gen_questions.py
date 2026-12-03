"""Ask the local LLM to write decision questions about each message (answers come later, from the teacher).

python pipeline/gen_questions.py --inp data/gen/messages.jsonl --out data/gen/questioned.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random

from llm import LLM, parse_json_block

PROMPT = """Message:
<<<{m}>>>

Write {k} questions that an app might ask a tiny classifier about this message, to decide what to do with it.
Use these types:
- "noul": a statement that is either true or false about the message (make about half of them false).
- "choice": a question plus 2 to 7 short options (exactly one fits best).
- "score": a question plus 3 to 5 ordered levels, lowest first.
- "span": "Extract the ..." asking for a piece of the message (sometimes ask for something the message does not contain).
Mix the types. Write the questions {qlang}. Vary topics: intent, urgency, sentiment, who it is for, routing to an app,
whether it needs a reply, whether it is spam, dates, amounts, names, places, actions to take.
Return only JSON: [{{"type": "...", "text": "...", "options": [...]}}] (no options for noul and span)."""

QLANG = {"en": "in English", "es": "in Spanish", "mix": "some in English and some in Spanish"}


async def one(llm, ex, rng, k):
    ql = rng.choices(["en", "es", "mix"], weights=[0.45, 0.35, 0.2])[0]
    txt = await llm.chat([{"role": "user", "content": PROMPT.format(m=ex["state"], k=k, qlang=QLANG[ql])}],
                         temperature=0.8, max_tokens=900)
    arr = parse_json_block(txt)
    qs = []
    for q in arr if isinstance(arr, list) else []:
        if not isinstance(q, dict) or q.get("type") not in ("noul", "choice", "score", "span"):
            continue
        t = str(q.get("text", "")).strip()
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
        if not t or len(t) > 200:
            continue
        if q["type"] in ("choice", "score"):
            if not 2 <= len(opts) <= 12 or len(set(opts)) != len(opts):
                continue
            qs.append({"type": q["type"], "text": t, "options": opts})
        else:
            qs.append({"type": q["type"], "text": t})
    return {**ex, "questions": qs}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    exs = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    done = sum(1 for _ in open(a.out, encoding="utf-8")) if os.path.exists(a.out) else 0
    llm = LLM(parallel=a.parallel)
    rng = random.Random(done)
    with open(a.out, "a", encoding="utf-8") as f:
        step = a.parallel * 4
        for i in range(done, len(exs), step):
            res = await asyncio.gather(*(one(llm, ex, random.Random(rng.random()), a.k) for ex in exs[i:i + step]),
                                       return_exceptions=True)
            for ex, r in zip(exs[i:i + step], res):
                if isinstance(r, Exception):
                    print("error", r)
                    r = {**ex, "questions": []}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(min(i + step, len(exs)), "/", len(exs), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
