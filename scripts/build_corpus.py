"""Build the Claude-written corpus: parse data/claude/*.txt, re-tag language, dedupe, split.

The split is by a hash of the message text, so a message stays in the same split as new waves are added.

python scripts/build_corpus.py --out .local/data/built
writes claude.train.jsonl and claude.test.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from langcheck import tag  # noqa: E402
from parse_compact import parse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/claude/*.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-pct", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seen = set()
    stats = collections.Counter()
    with open(os.path.join(a.out, "claude.train.jsonl"), "w", encoding="utf-8") as ft, \
         open(os.path.join(a.out, "claude.test.jsonl"), "w", encoding="utf-8") as fe:
        for path in sorted(glob.glob(a.src)):
            for ex in parse(path):
                key = " ".join(ex["state"].lower().split())
                if len(ex["questions"]) < 2 or key in seen:
                    stats["dropped"] += 1
                    continue
                seen.add(key)
                written = ex["lang"]
                ex["lang"] = tag(ex["state"])
                stats[f"lang/{ex['lang']}"] += 1
                stats[f"retag/{written}->{ex['lang']}"] += written != ex["lang"]
                test = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100 < a.test_pct
                (fe if test else ft).write(json.dumps(ex, ensure_ascii=False) + "\n")
                stats["test" if test else "train"] += 1
                stats["questions"] += len(ex["questions"])
                for q in ex["questions"]:
                    stats[f"type/{q['type']}"] += 1
    print(json.dumps({k: v for k, v in sorted(stats.items()) if v}, indent=1))


if __name__ == "__main__":
    main()
