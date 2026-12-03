"""NumPy inference engine (no PyTorch). Loads model.bin + meta.json.

    from decider.engine import Decider
    m = Decider.load("dist/decider-es-en")
    m.answer("Recuérdame pagar el arriendo el viernes", [
        {"type": "noul", "text": "The person wants a reminder."},
        {"type": "choice", "text": "¿Qué app?", "options": ["calendar", "music", "notes"]},
        {"type": "span", "text": "Extract the day."},
    ])
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .export import load_bin
from .layout import encode_request
from .tokenizer import Unigram, normalize

f32 = np.float32


def _ln(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps)) * w + b


try:
    from scipy.special import erf as _erf_np
except ImportError:  # scipy is optional
    _erf_np = np.vectorize(math.erf, otypes=[np.float64])


def _gelu(x):
    return (0.5 * x * (1.0 + _erf_np(x / math.sqrt(2.0)))).astype(f32)


def _softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


class Decider:
    def __init__(self, meta: dict, buf: bytes):
        self.meta, self.cfg = meta, meta["cfg"]
        self.W = load_bin(meta, buf)
        self.tok = Unigram.from_json(meta["tokenizer"])
        self.T = meta.get("temp", {})

    @classmethod
    def load(cls, path) -> "Decider":
        p = Path(path)
        return cls(json.loads((p / "meta.json").read_text(encoding="utf-8")), (p / "model.bin").read_bytes())

    def lin(self, x, name, bias=True):
        y = x @ self.W[name + ".weight"].T
        return y + self.W[name + ".bias"] if bias and (name + ".bias") in self.W else y

    def hidden(self, enc):
        c, W = self.cfg, self.W
        ids, pos, blk = np.array(enc.ids), np.array(enc.pos), np.array(enc.blk)
        x = W["word.weight"][ids] + W["posemb.weight"][pos] + W["type0"]
        x = _ln(x, W["eln.weight"], W["eln.bias"], c["ln_eps"]).astype(f32)
        allowed = (blk[:, None] == blk[None, :]) | (blk == 0)[None, :]
        H, T, d = c["heads"], len(ids), c["d"]
        dh = d // H
        for l in range(c["layers"]):
            p = f"blocks.{l}."
            q = self.lin(x, p + "q").reshape(T, H, dh).transpose(1, 0, 2)
            k = self.lin(x, p + "k").reshape(T, H, dh).transpose(1, 0, 2)
            v = self.lin(x, p + "v").reshape(T, H, dh).transpose(1, 0, 2)
            s = q @ k.transpose(0, 2, 1) / math.sqrt(dh)
            s = np.where(allowed[None], s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            y = (s @ v).transpose(1, 0, 2).reshape(T, d)
            x = _ln(self.lin(y, p + "o") + x, W[p + "ln1.weight"], W[p + "ln1.bias"], c["ln_eps"])
            f = _gelu(self.lin(x, p + "fc"))
            x = _ln(self.lin(f, p + "fc2") + x, W[p + "ln2.weight"], W[p + "ln2.bias"], c["ln_eps"]).astype(f32)
        return _ln(x, W["hnorm.weight"], W["hnorm.bias"], 1e-5).astype(f32)

    def answer(self, state: str, questions: list[dict]) -> dict:
        t0 = time.perf_counter()
        enc = encode_request(self.tok, state, questions)
        h = self.hidden(enc)
        W, dh = self.W, self.cfg["dh_head"]
        S = len(enc.st_off)
        hs = h[1:1 + S]
        norm = normalize(state)
        out = []
        for q in enc.qs:
            ha = h[q["ans"]]
            if q["type"] == "noul":
                z = float(ha @ W["noul.weight"][0] + W["noul.bias"][0]) / self.T.get("noul", 1.0)
                out.append({"type": "noul", "p": 1 / (1 + math.exp(-z))})
            elif q["type"] in ("choice", "score"):
                sel = 1 if q["type"] == "score" else 0
                qa = ha @ W[f"A.{sel}.weight"].T
                ov = h[q["opt"]] @ W[f"O.{sel}.weight"].T
                z = math.exp(float(W["scale"][sel])) * (ov @ qa) / math.sqrt(dh) / self.T.get(q["type"], 1.0)
                p = _softmax(z)
                k = len(p)
                ent = -float(sum(x * math.log(x) for x in p if x > 0))
                r = {"type": q["type"], "probs": p.tolist(), "pick": int(p.argmax()), "confidence": 1 - ent / math.log(k)}
                if q["type"] == "score":
                    r["score"] = float(sum(pi * i / (k - 1) for i, pi in enumerate(p)))
                out.append(r)
            else:
                if S == 0:
                    out.append({"type": "span", "p_present": 0.0, "text": "", "char": None})
                    continue
                st = np.concatenate([[float(ha @ W["snull.weight"][0] + W["snull.bias"][0])],
                                     (hs @ W["sk.weight"].T) @ (W["sq.weight"] @ ha) / math.sqrt(dh)])
                ps = _softmax(st / self.T.get("span", 1.0))
                b = int(st[1:].argmax())
                qe = W["eq.weight"] @ ha + W["es.weight"] @ hs[b]
                e = (hs @ W["ek.weight"].T) @ qe / math.sqrt(dh)
                idx = np.arange(S)
                e = np.where((idx >= b) & (idx < b + self.meta["format"]["span_max"]), e, -1e4)
                be = int(e.argmax())
                a, z = enc.st_off[b][0], enc.st_off[be][1]
                out.append({"type": "span", "p_present": float(1 - ps[0]), "text": norm[a:z].strip(), "char": [a, z]})
        return {"answers": out, "tokens": len(enc.ids), "truncated": enc.truncated,
                "ms": (time.perf_counter() - t0) * 1000}
