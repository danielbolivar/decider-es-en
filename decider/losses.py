"""Forward a batch and compute per-type losses and predictions."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .layout import FORMAT


def run(model, items, device, with_loss=True):
    from .batch import collate

    ids, pos, blk = (t.to(device) for t in collate(items))
    H = model.hidden(ids, pos, blk)
    losses = {"noul": [], "choice": [], "score": [], "span": []}
    preds = []
    for b, it in enumerate(items):
        h = H[b]
        S = it["S"]
        h_state = h[1:1 + S]
        for q, t, w in zip(it["qs"], it["targets"], it["w"]):
            typ = q["type"]
            h_ans = h[q["ans"]]
            if typ == "noul":
                z = model.head_noul(h_ans[None])[0]
                preds.append((typ, torch.sigmoid(z).item(), t, it))
                if with_loss and t is not None:
                    losses["noul"].append(w * F.binary_cross_entropy_with_logits(z, torch.tensor(float(t), device=device)))
            elif typ in ("choice", "score"):
                sel = 1 if typ == "score" else 0
                z = model.head_options(sel, h_ans, h[q["opt"]])
                p = torch.softmax(z, -1)
                preds.append((typ, p.detach().cpu().tolist(), t, it))
                if with_loss and t is not None:
                    tt = torch.tensor(t, dtype=torch.float32, device=device)
                    tt = tt / tt.sum()
                    losses[typ].append(w * -(tt * F.log_softmax(z, -1)).sum())
            else:  # span
                if S == 0:
                    continue
                zs = model.head_span_start(h_ans, h_state)
                best = int(zs[1:].argmax()) if S else 0
                p_present = 1 - torch.softmax(zs, -1)[0].item()
                if with_loss and t != "skip":
                    gold_s = 0 if t is None else t[0] + 1
                    l = F.cross_entropy(zs[None], torch.tensor([gold_s], device=device))
                    if t is not None:
                        ze = model.head_span_end(h_ans, h_state, t[0], FORMAT["span_max"])
                        l = l + F.cross_entropy(ze[None], torch.tensor([t[1]], device=device))
                    losses["span"].append(w * l)
                ze = model.head_span_end(h_ans, h_state, best, FORMAT["span_max"])
                be = int(ze.argmax())
                preds.append((typ, (p_present, best, be), t, it))
    return losses, preds


def score(preds):
    """Accuracy per type (and per language) from run() predictions."""
    from collections import defaultdict

    hit, tot = defaultdict(int), defaultdict(int)
    for typ, p, t, it in preds:
        if t is None and typ != "span" or t == "skip":
            continue
        if typ == "noul":
            ok = (p > 0.5) == (t > 0.5)
        elif typ in ("choice", "score"):
            ok = max(range(len(p)), key=p.__getitem__) == max(range(len(t)), key=t.__getitem__)
        else:
            pp, s, e = p
            ok = (pp < 0.5) if t is None else (pp >= 0.5 and (s, e) == tuple(t))
        for k in (typ, f"{typ}/{it['lang']}"):
            hit[k] += ok
            tot[k] += 1
        if typ == "score":  # ordinal: also count answers one level off
            ap = max(range(len(p)), key=p.__getitem__)
            at = max(range(len(t)), key=t.__getitem__)
            hit["score±1"] += abs(ap - at) <= 1
            tot["score±1"] += 1
    return {k: round(100 * hit[k] / tot[k], 1) for k in sorted(tot)} | {"n": dict(tot)}
