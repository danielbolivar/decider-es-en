"""Turn JSONL examples into padded tensors plus per-question targets."""
from __future__ import annotations

import json
import random

import torch

from .layout import FORMAT, encode_request
from .tokenizer import normalize


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def char_to_tokens(st_off, a, b):
    s = next((i for i, (x, y) in enumerate(st_off) if y > a), None)
    e = next((i for i in range(len(st_off) - 1, -1, -1) if st_off[i][0] < b), None)
    if s is None or e is None or e < s:
        return None
    return s, e


def prepare(tok, ex):
    """Encode one example. Returns dict or None when it does not fit."""
    state = ex["state"]
    qs = ex["questions"]
    try:
        enc = encode_request(tok, state, [{k: q[k] for k in ("type", "text", "options") if k in q} for q in qs])
    except ValueError:
        return None
    norm = normalize(state)
    targets = []
    for q, eq in zip(qs, enc.qs):
        t = q.get("target")
        if q["type"] == "span" and t is not None:
            sub = normalize(state[t[0]:t[1]])
            a = norm.find(sub) if norm[t[0]:t[0] + len(sub)] != sub else t[0]
            se = char_to_tokens(enc.st_off, a, a + len(sub)) if a >= 0 and sub else None
            if se is None or se[1] - se[0] >= FORMAT["span_max"]:
                t = "skip"
            else:
                t = se
        targets.append(t)
    return {"ids": enc.ids, "pos": enc.pos, "blk": enc.blk, "qs": enc.qs, "targets": targets,
            "S": len(enc.st_off), "lang": ex.get("lang", "?"), "source": ex.get("source", "?"),
            "w": [q.get("weight", 1.0) for q in qs]}


def collate(items):
    T = max(len(it["ids"]) for it in items)
    B = len(items)
    ids = torch.zeros(B, T, dtype=torch.long)
    pos = torch.zeros(B, T, dtype=torch.long)
    blk = torch.full((B, T), -1, dtype=torch.long)
    for i, it in enumerate(items):
        n = len(it["ids"])
        ids[i, :n] = torch.tensor(it["ids"])
        pos[i, :n] = torch.tensor(it["pos"])
        blk[i, :n] = torch.tensor(it["blk"])
    return ids, pos, blk


def batches(items, max_tokens, shuffle=True, seed=0):
    """Length-bucketed batches with roughly max_tokens padded tokens each."""
    rng = random.Random(seed)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out, cur, cur_max = [], [], 0
    for i in order:
        L = len(items[i]["ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out
