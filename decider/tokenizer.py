"""Unigram (SentencePiece-style) tokenizer with a pruned vocabulary.

The spec is deliberately small so the Python, Kotlin and NumPy engines tokenize
byte-for-byte the same way:

1. Normalize with Unicode NFKC, map every whitespace run to one space, trim.
2. Split on spaces. Each word becomes "▁" + word (metaspace, as XLM-R does).
3. Segment each word with Viterbi over the kept pieces and their log-probs.
   Every single character seen in training is kept, and a character that is
   still unknown becomes <unk>.

Offsets are character offsets into the *normalized* text; `encode` also returns
offsets into the original text when normalization keeps lengths (the common case).
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache

SPACE = "▁"


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    return " ".join(t.split())


class Unigram:
    def __init__(self, pieces: list[tuple[str, float]], unk_id: int, specials: dict[str, int] | None = None):
        self.pieces = pieces
        self.unk_id = unk_id
        self.specials = specials or {}
        self.index = {p: i for i, (p, _) in enumerate(pieces)}
        self.score = [s for _, s in pieces]
        self.max_len = max(len(p) for p, _ in pieces)
        # unknown characters cost more than any real piece
        self.unk_score = min(self.score) - 10.0
        self._word = lru_cache(maxsize=200_000)(self._segment)

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict:
        return {"kind": "unigram", "pieces": self.pieces, "unk_id": self.unk_id, "specials": self.specials}

    @classmethod
    def from_json(cls, d: dict) -> "Unigram":
        return cls([(p, float(s)) for p, s in d["pieces"]], d["unk_id"], d.get("specials"))

    @classmethod
    def load(cls, path: str) -> "Unigram":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False)

    def __len__(self) -> int:
        return len(self.pieces)

    # ------------------------------------------------------------------ core
    def _segment(self, w: str) -> tuple[tuple[int, int], ...]:
        """Viterbi over one metaspace word. Returns ((id, char_len), ...)."""
        n = len(w)
        best = [float("-inf")] * (n + 1)
        back: list[tuple[int, int]] = [(-1, -1)] * (n + 1)
        best[0] = 0.0
        idx, score, L = self.index, self.score, self.max_len
        for i in range(n):
            if best[i] == float("-inf"):
                continue
            b = best[i]
            hit = False
            for j in range(i + 1, min(n, i + L) + 1):
                pid = idx.get(w[i:j])
                if pid is not None:
                    hit = hit or j == i + 1
                    s = b + score[pid]
                    if s > best[j]:
                        best[j], back[j] = s, (i, pid)
            if not hit:  # single char unknown: allow <unk> step
                s = b + self.unk_score
                if s > best[i + 1]:
                    best[i + 1], back[i + 1] = s, (i, self.unk_id)
        out = []
        j = n
        while j > 0:
            i, pid = back[j]
            out.append((pid, j - i))
            j = i
        return tuple(reversed(out))

    def encode(self, text: str, limit: int | None = None) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids and (start, end) char offsets into normalize(text)."""
        t = normalize(text)
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        pos = 0
        for word in t.split(" "):
            if not word:
                continue
            start = t.index(word, pos)
            pos = start + len(word)
            seg = self._word(SPACE + word)
            c = start - 1  # the "▁" sits on the space before the word
            for pid, ln in seg:
                ids.append(pid)
                offs.append((max(c, start), c + ln))
                c += ln
                if limit is not None and len(ids) >= limit:
                    return ids, offs
        return ids, offs

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces[i][0] for i in ids).replace(SPACE, " ").strip()
