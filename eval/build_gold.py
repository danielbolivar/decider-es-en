"""Turn the hand-written gold files (answers as text) into decision JSONL with targets.

python eval/build_gold.py eval/gold_part*.jsonl > eval/gold.jsonl
"""
import json
import sys


def main(paths):
    n_q = 0
    for p in paths:
        for i, line in enumerate(open(p, encoding="utf-8")):
            ex = json.loads(line)
            s = ex["state"]
            qs = []
            for q in ex["questions"]:
                a = q.pop("answer")
                if q["type"] == "noul":
                    q["target"] = 1.0 if a else 0.0
                elif q["type"] in ("choice", "score"):
                    assert a in q["options"], (p, i, a)
                    q["target"] = [1.0 if o == a else 0.0 for o in q["options"]]
                else:
                    if a is None:
                        q["target"] = None
                    else:
                        k = s.find(a)
                        assert k >= 0, (p, i, a)
                        q["target"] = [k, k + len(a)]
                qs.append(q)
            n_q += len(qs)
            print(json.dumps({"state": s, "lang": ex["lang"], "source": "gold", "questions": qs}, ensure_ascii=False))
    print(n_q, "questions", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
