---
license: apache-2.0
language: [es, en]
base_model: intfloat/multilingual-e5-small
tags: [classification, zero-shot, extraction, spanglish, code-switching, on-device]
datasets: [AmazonScience/massive]
---

# decider-es-en

A tiny model that answers questions about one short message in **Spanish, English or Spanglish**.
You give it a message and any number of questions; it answers all of them in one encoder pass,
with a probability for every answer. It runs on a phone (pure Kotlin) or in NumPy, with no GPU.

## Credit

decider-es-en is a re-implementation of the idea and recipe of
**[TinyDecide](https://huggingface.co/TheREZOR/TinyDecide) by Roman Rezor**
([rezor.me/projects/tinydecide](https://rezor.me/projects/tinydecide)): the four question types,
the block-attention layout that answers many questions in one pass, and the answer heads.
TinyDecide is English-only; this model brings the same recipe to Spanish, English and Spanglish.
No TinyDecide weights, code or data are used.

## Question types

| type | you give | you get back |
|---|---|---|
| `noul` | a yes/no statement | `p`, the probability it is true |
| `choice` | a question and 2 to 32 options | `probs`, `pick`, `confidence` |
| `score` | a question and ordered levels, lowest first | `probs`, `score` from 0 to 1 |
| `span` | "Extract the ..." / "Extrae ..." | `text` copied from the message, or nothing; `p_present` |

Questions and options can be in either language, independent of the message's language.

## Model

- Base: [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT), 12 layers, hidden 384.
- Vocabulary pruned from 250k XLM-R pieces to the ~20k that Spanish, English and Spanglish use.
- Block attention: message tokens see only the message; each question block sees itself and the message.
- Heads: linear yes/no; option scoring for choice and score; null + start/end pointer for spans.
- 29.6M parameters. Weights shipped as int8 with per-row scales (30 MB) and as float32 (118 MB).
- Speed: NumPy engine, int8, laptop CPU (Ryzen 7 4800HS): median about 0.3 s per message with 4 questions, about 90 ms per question.
- Trained 6,000 steps on one GTX 1650 in float32 (about 3 hours).

## Training data

1. **Synthetic corpus written and labelled by Claude.** 30,026 messages with 187,151 questions
   (yes/no 61.8k, choice 29.7k, score 25.4k, span 70.3k), written by Claude (Anthropic) Haiku
   agents following one brief (`data/claude/WRITERS.md`): everyday chat, work, family, money,
   health, travel, school, notifications, emails, reviews, assistant notes and more, across Colombian,
   Mexican, Caribbean, Central American, Andean, Rioplatense, Chilean and Spain Spanish, US English
   and US/Latin American Spanglish. Language mix after automatic re-tagging: English 31%, Spanish 33%,
   Spanglish 37%. Every label was written by Claude; no human labelled the corpus.
   The corpus is in this repository under `data/claude/`.
2. **MASSIVE** es-ES and en-US ([AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive), CC-BY-4.0),
   turned into decision questions (which app, intent statements with hard negatives, slot extraction),
   plus Spanglish built by swapping slot values between the parallel Spanish and English utterances.

## Evaluation

Accuracy (%) of the int8 release against TinyDecide (its own release, English-only) on the same questions.
noul: p > 0.5 matches; choice and score: top answer matches; span: token F1 ≥ 0.5, or correctly says absent.

| set | questions | decider-es-en | TinyDecide |
|---|---:|---:|---:|
| Gold, hand-labelled (`eval/gold.jsonl`) | 318 | **90.6** | 44.7 |
| Claude-written held-out test | 9,474 | **88.4** | 45.5 |
| MASSIVE test (es + en + Spanglish swaps, 3,000 messages) | 15,437 | **95.3** | 63.9 |

By language, gold set: English 89.2 vs 56.8, Spanish 90.9 vs 37.3, Spanglish 91.8 vs 39.2.

By type, gold set: choice 98.0, span 96.4, yes/no 86.9, score 70.4 (27 items). On the Claude test set,
score is 70.9 exact and about 99 within one level: the levels are subjective and the model is usually one off at worst.

Notes on fairness: the gold set was written by the same author (Claude) as the training corpus, in the same
question style, so it favours this model; TinyDecide also never saw Spanish. Read the TinyDecide column as
"what you get today without this model", not as a verdict on TinyDecide, which is strong in its own English domain.
The gold set grew 85.8 → 90.6 when the corpus grew from 8k to 30k messages.

## Limitations

- The synthetic corpus is model-written. It is varied but cleaner and more regular than real messages,
  and some labels are wrong; held-out scores on it are optimistic.
- Scores (ordinal levels) are the weakest type: the labels themselves are subjective.
- Short context: the message is cut at 128 tokens.
- Not for high-stakes decisions about people.

## License

Apache-2.0 for code and weights. The Claude-written corpus is released under the same license.
MASSIVE-derived data keeps its CC-BY-4.0 terms.
