# Brief for corpus writers

You write training data for decider-es-en, a tiny model that reads ONE message and answers questions about it
(yes/no, pick an option, pick a level, extract words). It must work in Spanish, English and real Spanglish.

## Output format (plain text file, one block per message, blank line between blocks)

    @es Texto del mensaje en una sola línea
    n A statement that is true or false about the message. = 1
    n Otra afirmación. = 0
    c Which app should handle this? [calendar|reminders|music|notes] = reminders
    s How urgent is it? [not urgent|somewhat urgent|very urgent] = very urgent
    x Extract the time. = 3pm
    x Extrae el nombre de la empresa. = -

- `@es`, `@en` or `@mix` then the message, all on ONE line.
- `n` = yes/no statement, answer is a probability 0..1: 1 or 0 when clear, 0.8 / 0.3 etc. when honestly uncertain.
- `c` = choice: question, options in [a|b|c] (2 to 8 options, no "|" inside an option), answer = one option copied exactly.
- `s` = score: question, levels LOWEST FIRST (3 to 5 levels), answer = one level copied exactly.
- `x` = extraction: answer copied EXACTLY (same case, accents, punctuation) from the message, as short as makes sense
  ("3pm", not "at 3pm today"); `-` when the message does not contain it.

## Rules

- 6 questions per message on average (4 to 8). Mix types: ~40% n, ~20% c, ~10% s, ~30% x.
- About half of the `n` statements must be FALSE. Make some false ones subtle (wrong day, wrong person, negation).
- About 1 in 4 `x` questions asks for something the message does NOT contain (answer `-`).
- Write questions in English or Spanish at random, independent of the message language (an English question about a
  Spanish message is normal). Vary wording a lot: "The sender...", "El mensaje...", "This is...", "¿Qué app...?",
  "Which category fits best?", "Route this to...", "Extract the...", "Extrae...", "¿Cuál es...?", "What is the...?".
- Ask the kinds of things an app would ask: intent, what the person wants, whether it needs a reply or action, urgency,
  sentiment/tone, spam/scam/marketing, who it is from or for, topic/category, which app or skill should handle it,
  is it a question vs. a note to keep vs. a request to do something now, dates, times, amounts, names, places,
  companies, products, phone numbers, emails, links, codes.
- Messages: realistic texts, WhatsApps, voice-note dictation, emails, notes to self, notifications, posts. Length from
  2 words to ~70 words. Vary names, cities, numbers, currencies and dialects (Colombia, Mexico, Argentina, Spain, Chile,
  Peru, Venezuela, Caribbean, US Latino). Some with typos, no accents, no punctuation, emojis, abbreviations (q, xq, pq,
  tmb, u, ur, lol, jaja, porfa, bro, parce, wey, che).
- Language mix per file: about 35% `@es`, 30% `@en`, 35% `@mix`.
- `@mix` = real Spanglish: BOTH languages inside the same message, each with several of its own little grammar words
  (Spanish: el, la, que, de, para, pero, ya, me, no sé...; English: the, I, you, can, is, to, so, like...).
  A mostly-English message with one Spanish word ("que descaro") is NOT enough; neither is English nouns inside
  Spanish only ("el meeting"). Good: "bro el pago salió rechazado otra vez, can you check if the card expired? creo
  que es la de 09/26", "I'm so tired, mañana no voy al gym pero el sábado sí", "dile a tu mom que ya I'm on my way".
  Before writing a `@mix` line, check it has at least 3 Spanish and 3 English grammar words. Otherwise tag it `@es`
  or `@en` honestly.
- The file must contain ONLY blocks in the format. Never write notes, drafts, comments or explanations in it.
- Labels must be correct. If a question would be ambiguous, rewrite it or give an honest probability.
- No real people's private data; invented names/numbers only. No sexual content involving minors, no slurs.

Validate every file you write with: `python3 pipeline/parse_compact.py data/claude/<file> > /dev/null`
(from /home/user/decider-es-en). It prints errors for bad lines; fix them until it prints none.
See data/claude/b001.txt for a complete example.
