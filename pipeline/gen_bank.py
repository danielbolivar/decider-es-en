"""Write a bank of generic decision questions (not tied to one message) with the local LLM.

python pipeline/gen_bank.py --n 3000 --out data/gen/bank.jsonl
Messages are paired with bank questions later (pipeline/pair.py), and a teacher labels every pair.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random

from llm import LLM, parse_json_block

TOPICS = [
    "intent and what the sender wants", "urgency and priority", "sentiment, tone and emotion", "spam, scams and marketing",
    "who the message is for or from", "routing to an app or skill (calendar, reminders, notes, music, banking, maps, "
    "shopping, email, travel, health...)", "whether it needs a reply or an action", "work, school, family, health, money "
    "topics", "dates, times, deadlines and plans", "amounts, prices, numbers and quantities", "names, places, companies, "
    "products", "requests to an AI assistant vs. notes to keep", "politeness, formality and register", "safety, privacy "
    "and sensitive content", "customer support category", "travel and delivery status", "relationships and social plans",
]
TYPES = {
    "noul": 'yes/no statements that can be true or false about many different messages, e.g. "The sender is asking for '
            'help." or "El mensaje menciona una fecha."',
    "choice": 'questions with 3 to 7 short options, e.g. {"text": "Which app should handle this?", "options": '
              '["calendar", "reminders", "notes", "music"]}',
    "score": 'questions with 3 to 5 ordered levels, lowest first, e.g. {"text": "How urgent is it?", "options": '
             '["not urgent", "somewhat urgent", "very urgent"]}',
    "span": 'extraction requests, e.g. "Extract the time." or "Extrae el nombre de la empresa."',
}
LANG = {"en": "in English", "es": "in Spanish", "mix": "half in English and half in Spanish"}

PROMPT = """Write {k} different {what}
Topic: {topic}. Write them {lang}. They must make sense for many different short messages (texts, chats, emails,
notes, voice notes), not for one specific message. Vary wording and difficulty.
Return only a JSON array of objects: [{{"text": "...", "options": [...]}}] (omit "options" for yes/no statements and
extraction requests)."""


async def one(llm, rng):
    typ = rng.choices(list(TYPES), weights=[0.4, 0.2, 0.15, 0.25])[0]
    lang = rng.choices(list(LANG), weights=[0.45, 0.4, 0.15])[0]
    txt = await llm.chat([{"role": "user", "content": PROMPT.format(k=10, what=TYPES[typ], topic=rng.choice(TOPICS),
                                                                   lang=LANG[lang])}], temperature=1.0, max_tokens=900)
    arr = parse_json_block(txt)
    out = []
    for q in arr if isinstance(arr, list) else []:
        if isinstance(q, str):
            q = {"text": q}
        if not isinstance(q, dict) or not str(q.get("text", "")).strip():
            continue
        t = str(q["text"]).strip()
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
        if typ in ("choice", "score"):
            if not 2 <= len(opts) <= 10 or len(set(opts)) != len(opts):
                continue
            out.append({"type": typ, "text": t, "options": opts})
        elif not opts and len(t) <= 160:
            out.append({"type": typ, "text": t})
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    seen = set()
    if os.path.exists(a.out):
        seen = {json.loads(l)["text"].lower() for l in open(a.out, encoding="utf-8")}
    rng = random.Random(len(seen))
    llm = LLM(parallel=a.parallel)
    with open(a.out, "a", encoding="utf-8") as f:
        while len(seen) < a.n:
            res = await asyncio.gather(*(one(llm, random.Random(rng.random())) for _ in range(a.parallel)),
                                       return_exceptions=True)
            for r in res:
                for q in r if isinstance(r, list) else []:
                    if q["text"].lower() not in seen:
                        seen.add(q["text"].lower())
                        f.write(json.dumps(q, ensure_ascii=False) + "\n")
            f.flush()
            print(len(seen), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
