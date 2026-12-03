# decider-es-en

A tiny decision model for **Spanish, English and Spanglish**. Give it one message and any number of
questions; it answers every question in one encoder pass, with a probability for each answer.
Open source (Apache-2.0) and open weights.

Weights: GitHub release `v0.1.0` (int8, 30 MB; float32, 118 MB). Details and data: [MODEL_CARD.md](MODEL_CARD.md).

| set | decider-es-en | TinyDecide |
|---|---:|---:|
| hand-labelled gold (318 questions, es/en/Spanglish) | **90.6** | 44.7 |
| Claude-written held-out test (9,474 questions) | **88.4** | 45.5 |
| MASSIVE test, es + en + Spanglish (15,437 questions) | **95.3** | 63.9 |

## Use it

Python (NumPy only):

```python
from decider.engine import Decider
m = Decider.load("decider-es-en-i8")
m.answer("parce, el meeting se movió pa' las 4, can you tell Laura?", [
    {"type": "noul", "text": "The sender asks for something."},
    {"type": "choice", "text": "¿Qué es?", "options": ["nota", "pregunta", "pedido"]},
    {"type": "span", "text": "Extract the new time."},
])
```

Kotlin / Android: `kotlin/` (`Decider.load(dir).answer(state, questions)`), pure Kotlin with no native code;
its conformance test matches the NumPy engine to 1e-6.

| type | you give | you get back |
|---|---|---|
| `noul` | a yes/no statement | `p`, the probability it is true |
| `choice` | a question and 2 to 32 options | `probs`, `pick`, `confidence` |
| `score` | a question and levels, lowest first | `probs`, `score` from 0 to 1 |
| `span` | "Extract the ..." / "Extrae ..." | `text`, `p_present` |

## Credit

The idea, the question types and the training recipe come from
[TinyDecide](https://huggingface.co/TheREZOR/TinyDecide) by Roman Rezor ([rezor.me](https://rezor.me/projects/tinydecide)),
an English-only model built on ELECTRA-small. decider-es-en rebuilds that recipe from scratch for Spanish and English:
a multilingual base encoder ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), MIT),
a vocabulary cut to the pieces Spanish and English use, and training data in both languages and Spanglish.
No TinyDecide weights or code are used.

## Layout

- `decider/` Python: tokenizer, model, training, export, NumPy engine
- `kotlin/` pure-Kotlin engine for Android and the JVM (no native code)
- `pipeline/` corpus parsing and checks; `data/claude/` the Claude-written training corpus
- `scripts/` download, data build and corpus build
- `eval/` hand-labelled gold set
