"""Write diverse short messages in Spanish, English and Spanglish with a local open LLM.

python pipeline/gen_messages.py --n 20000 --out data/gen/messages.jsonl
Each call asks for 8 messages for one (language, kind, region, register) combination.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random

from llm import LLM, parse_json_block

LANGS = {
    "es": "in Spanish only",
    "en": "in English only",
    "mix": "in SPANGLISH. Every message MUST mix Spanish and English words inside the same sentence, like bilingual "
           "Latinos really text. Examples of the style: 'bro el meeting se movió para el friday, can you confirm?', "
           "'ya llegué al airport pero el flight está delayed like two hours', 'necesito que me hagas un recap del "
           "call de hoy porfa', 'I'm so cansada, mañana no voy al gym'. A message in only Spanish or only English is wrong",
}
LANG_W = {"es": 0.35, "en": 0.3, "mix": 0.35}
REGIONS = ["Colombia", "Mexico", "Argentina", "Spain", "Chile", "Peru", "Venezuela", "a US Latino family",
           "Miami", "Texas", "Puerto Rico", "the Dominican Republic", "Uruguay", "Ecuador", "Central America"]
KINDS = [
    "a text to a friend", "a voice note to a personal assistant app, dictated", "a note to self",
    "a work chat message to a teammate", "a message to a boss", "a message in a family group chat",
    "an SMS from a bank or a delivery company", "a scam or phishing text", "a marketing message or promo",
    "a customer support request", "a complaint about a product or service", "a review of a restaurant or product",
    "a calendar or meeting request", "a reminder request (remind me to ...)", "a question to an AI assistant",
    "a request for the assistant to do something now (search, analyze, organize, send)",
    "a shopping or grocery list item", "a message about money, rent or bills", "a message about health or a doctor visit",
    "a message about school, university or homework", "a travel or flight update", "a message to a landlord or neighbor",
    "a dating app message", "a social media post", "a news headline", "an email subject line plus first sentence",
    "a message to a client", "a job or recruiting message", "a message to a teacher", "a parent message about kids",
    "a message about a broken thing at home", "a sports or game chat message", "a message reporting a bug in an app",
    "a feeling or diary-style thought", "an idea or plan the person wants to keep", "an urgent message",
    "an angry message", "a thank-you message", "a message with an address, phone number or email in it",
    "a message with a date, time and place", "a message with prices or amounts of money",
]
REGISTERS = ["very casual with abbreviations and typos", "casual", "neutral", "formal", "short and dry",
             "long and rambling, like dictation without punctuation"]

PROMPT = """Write {k} realistic, different messages a real person might send or receive.
Language: {lang}.
Kind: {kind}.
Speaker background: {region}.
Style: {register}.
Vary length (from 3 words up to about 60 words), topic, names, numbers, dates and tone. Do not number them, do not explain.
Return only a JSON array of {k} strings."""


async def one(llm, rng, k=8):
    lang = rng.choices(list(LANG_W), weights=list(LANG_W.values()))[0]
    spec = {"lang": lang, "kind": rng.choice(KINDS), "region": rng.choice(REGIONS), "register": rng.choice(REGISTERS)}
    txt = await llm.chat([{"role": "user", "content": PROMPT.format(k=k, lang=LANGS[lang], kind=spec["kind"],
                                                                   region=spec["region"], register=spec["register"])}],
                         temperature=1.0, max_tokens=1200)
    arr = parse_json_block(txt)
    if not isinstance(arr, list):
        return []
    return [{"state": m.strip(), "lang": lang, "source": "gen", "spec": spec}
            for m in arr if isinstance(m, str) and 2 <= len(m.split()) <= 90]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    have = sum(1 for _ in open(a.out, encoding="utf-8")) if os.path.exists(a.out) else 0
    rng = random.Random(a.seed + have)
    llm = LLM(parallel=a.parallel)
    seen = set()
    with open(a.out, "a", encoding="utf-8") as f:
        while have < a.n:
            res = await asyncio.gather(*(one(llm, random.Random(rng.random())) for _ in range(a.parallel * 2)),
                                       return_exceptions=True)
            for r in res:
                if isinstance(r, Exception):
                    print("error", r)
                    continue
                for m in r:
                    key = m["state"].lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
                    have += 1
            f.flush()
            print(have, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
