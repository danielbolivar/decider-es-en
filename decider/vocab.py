"""Cut a SentencePiece/XLM-R Unigram vocabulary down to the pieces Spanish and English use."""
from __future__ import annotations

import collections
import json
import unicodedata

from .layout import SPECIALS
from .tokenizer import SPACE, Unigram, normalize


def _keep_char(ch: str) -> bool:
    cp = ord(ch)
    if cp < 0x250:  # Basic Latin, Latin-1, Latin Extended-A/B
        return True
    if 0x2000 <= cp <= 0x206F or 0x20A0 <= cp <= 0x20CF or 0x2100 <= cp <= 0x214F:  # punctuation, currency, letterlike
        return True
    if 0x2190 <= cp <= 0x21FF or 0x2600 <= cp <= 0x27BF or 0x1F300 <= cp <= 0x1FAFF:  # arrows, symbols, emoji
        return True
    return False


def prune(tokenizer_json: str, texts, size: int) -> tuple[Unigram, list[int]]:
    """Keep the `size` most used multi-char pieces in `texts` plus every useful single character.

    Returns the pruned tokenizer (specials appended at the end) and the original ids kept,
    in the new order, so embedding rows can be copied.
    """
    from tokenizers import Tokenizer

    full = Tokenizer.from_file(tokenizer_json)
    vocab = json.load(open(tokenizer_json, encoding="utf-8"))["model"]["vocab"]
    counts: collections.Counter = collections.Counter()
    batch = []
    for t in texts:
        batch.append(normalize(t))
        if len(batch) == 2048:
            for enc in full.encode_batch(batch, add_special_tokens=False):
                counts.update(enc.ids)
            batch = []
    if batch:
        for enc in full.encode_batch(batch, add_special_tokens=False):
            counts.update(enc.ids)
    chars = [i for i, (p, _) in enumerate(vocab)
             if len(p.replace(SPACE, "")) <= 1 and p not in ("<s>", "</s>", "<pad>", "<unk>")
             and all(_keep_char(c) or c == SPACE for c in p)]
    keep = set(chars)
    for i, _ in counts.most_common():
        if len(keep) >= size:
            break
        p = vocab[i][0]
        if p in ("<s>", "</s>", "<pad>", "<unk>"):
            continue
        keep.add(i)
    keep_ids = [3] + sorted(keep)  # <unk> first
    pieces = [(vocab[i][0], float(vocab[i][1])) for i in keep_ids]
    pieces[0] = ("<unk>", 0.0)
    specials = {s: len(pieces) + j for j, s in enumerate(SPECIALS)}
    return Unigram(pieces, unk_id=0, specials=specials), keep_ids


def coverage(tok: Unigram, full_json: str, texts) -> dict:
    """Tokens per text and <unk> rate under the pruned vs full vocabulary."""
    from tokenizers import Tokenizer

    full = Tokenizer.from_file(full_json)
    n_full = n_pruned = n_unk = 0
    for t in texts:
        ids, _ = tok.encode(t)
        n_pruned += len(ids)
        n_unk += sum(1 for i in ids if i == tok.unk_id)
        n_full += len(full.encode(normalize(t), add_special_tokens=False).ids)
    return {"tokens_full": n_full, "tokens_pruned": n_pruned, "growth": n_pruned / max(1, n_full), "unk": n_unk}
