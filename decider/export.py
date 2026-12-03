"""Pack a trained Decider into model.bin + meta.json for the NumPy and Kotlin engines.

Matrices are stored as int8 with one float32 scale per output row ("i8"), or as 4-bit
blocks of 32 with one float16 scale per block ("q4"). Vectors (biases, norms) stay float32.

python -m decider.export --run runs/x --out dist/decider-es-en --quant i8
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .layout import FORMAT

ORDER = None  # tensors are written in state_dict order


def q_i8(w: np.ndarray):
    s = np.abs(w).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def q_q4(w: np.ndarray, block: int = 32):
    rows, cols = w.shape
    assert cols % block == 0, (rows, cols)
    b = w.reshape(rows, cols // block, block)
    amax = np.abs(b).max(axis=2)
    s = (amax / 7.0).astype(np.float16)
    sf = s.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.round(b / sf[..., None]), -8, 7).astype(np.int8) + 8  # 0..15
    q = q.reshape(rows, cols).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return packed, s


def dequant(kind, data, scale, shape):
    if kind == "i8":
        return data.astype(np.float32) * scale[:, None]
    if kind == "q4":
        rows, cols = shape
        lo = (data & 0x0F).astype(np.int8) - 8
        hi = (data >> 4).astype(np.int8) - 8
        q = np.empty((rows, cols), np.int8)
        q[:, 0::2], q[:, 1::2] = lo, hi
        return (q.reshape(rows, cols // 32, 32).astype(np.float32) * scale.astype(np.float32)[..., None]).reshape(rows, cols)
    return data


def export(run_dir: str, out: str, quant: str = "i8", state_dict=None):
    os.makedirs(out, exist_ok=True)
    run = json.load(open(os.path.join(run_dir, "run.json")))
    sd = state_dict or torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    tok = json.load(open(os.path.join(run_dir, "tokenizer.json"), encoding="utf-8"))
    tensors, blobs, off = [], [], 0

    def put(b: bytes):
        nonlocal off
        pad = (-off) % 16
        if pad:
            blobs.append(b"\0" * pad)
            off += pad
        start = off
        blobs.append(b)
        off += len(b)
        return start

    for name, t in sd.items():
        w = t.float().numpy()
        entry = {"name": name, "shape": list(w.shape)}
        if w.ndim == 2 and quant != "f32" and w.shape[0] * w.shape[1] >= 4096:
            if quant == "q4" and w.shape[1] % 32 == 0:
                q, s = q_q4(w)
                entry.update(kind="q4", data=put(q.tobytes()), scale=put(s.tobytes()))
            else:
                q, s = q_i8(w)
                entry.update(kind="i8", data=put(q.tobytes()), scale=put(s.tobytes()))
        else:
            entry.update(kind="f32", data=put(w.astype(np.float32).tobytes()))
        tensors.append(entry)
    with open(os.path.join(out, "model.bin"), "wb") as f:
        for b in blobs:
            f.write(b)
    meta = {"name": "decider-es-en", "version": 1, "cfg": run["cfg"], "format": FORMAT, "quant": quant,
            "tensors": tensors, "bytes": off, "tokenizer": tok,
            "temp": run.get("temp", {"noul": 1.0, "choice": 1.0, "score": 1.0, "span": 1.0})}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    return off


def load_bin(meta: dict, buf: bytes) -> dict:
    W = {}
    for t in meta["tensors"]:
        shape = tuple(t["shape"])
        n = int(np.prod(shape)) if shape else 1
        if t["kind"] == "f32":
            W[t["name"]] = np.frombuffer(buf, np.float32, n, t["data"]).reshape(shape)
        elif t["kind"] == "i8":
            q = np.frombuffer(buf, np.int8, n, t["data"]).reshape(shape)
            s = np.frombuffer(buf, np.float32, shape[0], t["scale"])
            W[t["name"]] = dequant("i8", q, s, shape)
        else:
            q = np.frombuffer(buf, np.uint8, n // 2, t["data"]).reshape(shape[0], shape[1] // 2)
            s = np.frombuffer(buf, np.float16, n // 32, t["scale"]).reshape(shape[0], shape[1] // 32)
            W[t["name"]] = dequant("q4", q, s, shape)
    return W


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="i8", choices=["f32", "i8", "q4"])
    a = ap.parse_args()
    n = export(a.run, a.out, a.quant)
    print(f"wrote {n / 1e6:.2f} MB to {a.out}")
