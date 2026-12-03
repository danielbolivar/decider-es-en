First release of decider-es-en: a tiny decision model for Spanish, English and Spanglish (yes/no, choice, score and extraction questions about one message, all answered in one pass).

- `decider-es-en-v0.1.0-i8.zip` (30 MB): int8 weights for the NumPy and Kotlin engines. Use this one.
- `decider-es-en-v0.1.0-f32.zip` (118 MB): float32 weights.

Accuracy vs TinyDecide: hand-labelled gold 90.6 vs 44.7; Claude-written test 88.4 vs 45.5; MASSIVE es/en/Spanglish 95.3 vs 63.9. See MODEL_CARD.md.

Idea and recipe: [TinyDecide](https://huggingface.co/TheREZOR/TinyDecide) by Roman Rezor ([rezor.me](https://rezor.me/projects/tinydecide)). Base encoder: multilingual-e5-small (MIT). Training data: 30k messages written and labelled by Claude (Anthropic) plus MASSIVE (CC-BY-4.0).
