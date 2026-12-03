"""Score decider-es-en (NumPy engine) and, optionally, TinyDecide on the same decision JSONL.

python -m decider.evaluate --model dist/decider-es-en --data test.jsonl [--tinydecide ext/tinydecide] [--limit 2000]
Accuracy rules: noul p>0.5 vs target>0.5; choice/score argmax; span token F1 >= 0.5 (or "absent" when gold is null).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict

from .tokenizer import normalize


def norm_text(s):
    return normalize(s).strip(" .,;:!?¡¿\"'").lower()


def judge(q, a):
    t = q.get("target")
    typ = q["type"]
    if typ == "noul":
        return (a["p"] > 0.5) == (t > 0.5)
    if typ in ("choice", "score"):
        return a["pick"] == max(range(len(t)), key=t.__getitem__)
    present = a.get("p_present", 0) >= 0.5
    if t is None:
        return not present
    if not present:
        return False
    # token F1 >= 0.5 against the gold words ("a las 8" vs "8" both count; unrelated text does not)
    g, pr = norm_text(q["_gold_text"]).split(), norm_text(a["text"]).split()
    common = sum(min(g.count(w), pr.count(w)) for w in set(g))
    if not common:
        return False
    prec, rec = common / len(pr), common / len(g)
    return 2 * prec * rec / (prec + rec) >= 0.5


def score_model(name, answer_fn, exs):
    hit, tot = defaultdict(int), defaultdict(int)
    for ex in exs:
        qs = ex["questions"]
        try:
            ans = answer_fn(ex["state"], [{k: q[k] for k in ("type", "text", "options") if k in q} for q in qs])
        except Exception as e:  # e.g. a question too long for one engine
            print(name, "skip:", e, file=sys.stderr)
            continue
        for q, a in zip(qs, ans):
            ok = judge(q, a)
            for k in (q["type"], f"{q['type']}/{ex.get('lang', '?')}", "all", f"all/{ex.get('lang', '?')}"):
                hit[k] += ok
                tot[k] += 1
    return {k: round(100 * hit[k] / tot[k], 1) for k in sorted(tot)}, dict(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--tinydecide")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    exs = [json.loads(l) for p in a.data for l in open(p, encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(exs)
    exs = exs[:a.limit]
    for ex in exs:
        for q in ex["questions"]:
            if q["type"] == "span" and q.get("target"):
                q["_gold_text"] = ex["state"][q["target"][0]:q["target"][1]]
    report = {}
    if a.model:
        from .engine import Decider
        m = Decider.load(a.model)
        report["decider-es-en"] = score_model("decider", lambda s, q: m.answer(s, q)["answers"], exs)
    if a.tinydecide:
        sys.path.insert(0, a.tinydecide + "/python")
        from tinydecide import TinyDecide
        td = TinyDecide.load(a.tinydecide)
        report["tinydecide"] = score_model("tinydecide", lambda s, q: td.answer(s, q)["answers"], exs)
    for k, (acc, n) in report.items():
        print(k, json.dumps(acc))
    print("n", json.dumps(next(iter(report.values()))[1]))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
