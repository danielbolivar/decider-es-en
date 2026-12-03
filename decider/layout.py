"""Request layout: one message (the "state") plus typed question blocks.

Mirrors TinyDecide's layout. The state holds positions 0..ts_max-1. Each question is
its own block starting at position p_q. State tokens attend only to the state;
question tokens attend to their own block and to the state, so a question gives the
same answer alone or next to others.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TYPES = ("choice", "noul", "score", "span")
SPECIALS = ["<|pad|>", "<|state|>", "<|choice|>", "<|noul|>", "<|score|>", "<|span|>",
            "<|sep|>", "<|o|>", "<|lv|>", "<|ans|>"]
FORMAT = {"ts_max": 128, "p_q": 128, "q_max": 192, "k_max": 32, "span_max": 16}


@dataclass
class Encoded:
    ids: list[int] = field(default_factory=list)
    pos: list[int] = field(default_factory=list)
    blk: list[int] = field(default_factory=list)
    st_off: list[tuple[int, int]] = field(default_factory=list)  # char offsets of state tokens (normalized text)
    qs: list[dict] = field(default_factory=list)  # {"type", "ans", "opt": [...]}
    truncated: bool = False

    @property
    def st_idx(self) -> list[int]:
        return list(range(1, 1 + len(self.st_off)))


def encode_request(tok, state: str, questions: list[dict], fmt: dict = FORMAT) -> Encoded:
    sp = tok.specials
    st_ids, st_off = tok.encode(state, limit=fmt["ts_max"])
    n = min(len(st_ids), fmt["ts_max"] - 1)
    e = Encoded(truncated=len(st_ids) > n)
    e.ids = [sp["<|state|>"]] + st_ids[:n]
    e.pos = list(range(len(e.ids)))
    e.blk = [0] * len(e.ids)
    e.st_off = list(st_off[:n])
    for qi, q in enumerate(questions):
        typ = q["type"]
        if typ not in TYPES:
            raise ValueError(f"question {qi + 1}: unknown type {typ!r}")
        opts = q.get("options") or []
        if typ in ("choice", "score") and not (2 <= len(opts) <= fmt["k_max"]):
            raise ValueError(f"question {qi + 1}: needs 2 to {fmt['k_max']} options")
        if typ in ("noul", "span") and opts:
            raise ValueError(f"question {qi + 1}: a {typ} question takes no options")
        b = [sp[f"<|{typ}|>"]] + tok.encode(q["text"])[0]
        opt_local = []
        if opts:
            b.append(sp["<|sep|>"])
            mk = sp["<|o|>"] if typ == "choice" else sp["<|lv|>"]
            for o in opts:
                b += tok.encode(o)[0]
                opt_local.append(len(b))
                b.append(mk)
        ans_local = len(b)
        b.append(sp["<|ans|>"])
        if len(b) > fmt["q_max"]:
            raise ValueError(f"question {qi + 1}: too long ({len(b)} tokens, max {fmt['q_max']})")
        base = len(e.ids)
        e.ids += b
        e.pos += [fmt["p_q"] + j for j in range(len(b))]
        e.blk += [qi + 1] * len(b)
        e.qs.append({"type": typ, "ans": base + ans_local, "opt": [base + j for j in opt_local]})
    return e
