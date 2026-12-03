"""Parse the compact hand-written corpus format into decision JSONL.

Format (one block per message, blank line between blocks):
    @es Texto del mensaje            (lang tag: es, en or mix)
    n The statement. = 1             noul, value 0..1 (probability it is true)
    c Which app? [calendar|music|notes] = calendar
    s How urgent? [low|medium|high] = high            (levels lowest first)
    x Extract the time. = 3pm                         span copied from the message, or - when absent

python pipeline/parse_compact.py data/claude/*.txt > data/claude/corpus.jsonl
"""
import json
import re
import sys

LINE = re.compile(r"^([ncsx]) (.+?)(?: \[(.+)\])? = (.*)$")


def parse(path):
    bad = 0
    block = None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        if line.startswith("@"):
            if block:
                yield block
            tag, _, text = line[1:].partition(" ")
            block = {"state": text.strip(), "lang": tag, "source": "claude", "questions": []}
            continue
        m = LINE.match(line.strip())
        if not m or block is None:
            bad += 1
            print(f"{path}: bad line: {line}", file=sys.stderr)
            continue
        t, text, opts, ans = m.groups()
        ans = ans.strip()
        s = block["state"]
        if t == "n":
            try:
                block["questions"].append({"type": "noul", "text": text, "target": float(ans)})
            except ValueError:
                bad += 1; print(f"{path}: bad noul: {line}", file=sys.stderr)
        elif t in "cs":
            o = [x.strip() for x in (opts or "").split("|")]
            if any(not x for x in o) or len(set(o)) != len(o) or len(o) < 2:
                bad += 1; print(f"{path}: empty or duplicate option: {line}", file=sys.stderr); continue
            if ans not in o:
                bad += 1; print(f"{path}: answer not in options: {line}", file=sys.stderr); continue
            block["questions"].append({"type": "choice" if t == "c" else "score", "text": text, "options": o,
                                       "target": [1.0 if x == ans else 0.0 for x in o]})
        else:
            if ans == "-":
                block["questions"].append({"type": "span", "text": text, "target": None})
            else:
                k = s.find(ans)
                if k < 0:
                    bad += 1; print(f"{path}: span not in message: {line}", file=sys.stderr); continue
                block["questions"].append({"type": "span", "text": text, "target": [k, k + len(ans)]})
    if block:
        yield block


if __name__ == "__main__":
    n = q = 0
    for p in sys.argv[1:]:
        for ex in parse(p):
            if ex["questions"]:
                print(json.dumps(ex, ensure_ascii=False))
                n += 1
                q += len(ex["questions"])
    print(f"{n} messages, {q} questions", file=sys.stderr)
