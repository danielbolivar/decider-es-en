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
- Weights shipped as int8 (per-row scales); see the release for sizes. <!-- TODO: fill sizes -->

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

<!-- TODO: results table -->

## Limitations

- The synthetic corpus is model-written. It is varied but cleaner and more regular than real messages,
  and some labels are wrong; held-out scores on it are optimistic.
- Scores (ordinal levels) are the weakest type: the labels themselves are subjective.
- Short context: the message is cut at 128 tokens.
- Not for high-stakes decisions about people.

## License

Apache-2.0 for code and weights. The Claude-written corpus is released under the same license.
MASSIVE-derived data keeps its CC-BY-4.0 terms.
