"""Turn MASSIVE (en-US, es-ES) into decision examples with gold labels.

Each utterance yields choice ("which app"), noul ("the user wants to ...") and span
("extract the ...") questions. Parallel utterances (same id in both locales) also
yield Spanglish by swapping slot values between the two languages.
Question wording is drawn in either language, independent of the message language.
"""
from __future__ import annotations

import json
import random
import re
import sys

import pandas as pd

from .massive_labels import INTENTS, SCENARIOS, SLOTS

SCEN = ['social', 'transport', 'calendar', 'play', 'news', 'datetime', 'recommendation', 'email', 'iot', 'general',
        'audio', 'lists', 'qa', 'cooking', 'takeaway', 'music', 'alarm', 'weather']
INT = ['datetime_query', 'iot_hue_lightchange', 'transport_ticket', 'takeaway_query', 'qa_stock', 'general_greet',
       'recommendation_events', 'music_dislikeness', 'iot_wemo_off', 'cooking_recipe', 'qa_currency', 'transport_traffic',
       'general_quirky', 'weather_query', 'audio_volume_up', 'email_addcontact', 'takeaway_order', 'email_querycontact',
       'iot_hue_lightup', 'recommendation_locations', 'play_audiobook', 'lists_createoradd', 'news_query', 'alarm_query',
       'iot_wemo_on', 'general_joke', 'qa_definition', 'social_query', 'music_settings', 'audio_volume_other',
       'calendar_remove', 'iot_hue_lightdim', 'calendar_query', 'email_sendemail', 'iot_cleaning', 'audio_volume_down',
       'play_radio', 'cooking_query', 'datetime_convert', 'qa_maths', 'iot_hue_lightoff', 'iot_hue_lighton',
       'transport_query', 'music_likeness', 'email_query', 'play_music', 'audio_volume_mute', 'social_post', 'alarm_set',
       'qa_factoid', 'calendar_set', 'play_game', 'alarm_remove', 'lists_remove', 'transport_taxi',
       'recommendation_movies', 'iot_coffee', 'music_query', 'play_podcasts', 'lists_query']

CHOICE_Q = [("Which app should handle this?", "¿Qué app debería encargarse de esto?"),
            ("What is this request about?", "¿De qué se trata esta petición?"),
            ("Route this message to one skill.", "Envía este mensaje a una función."),
            ("Which category fits best?", "¿Qué categoría encaja mejor?")]
NOUL_Q = [("The user wants to {}.", "La persona quiere {}."),
          ("This message asks to {}.", "Este mensaje pide {}."),
          ("They want to {}.", "Quiere {}.")]
SPAN_Q = [("Extract the {}.", "Extrae {}."), ("What is the {}?", "¿Cuál es {}?")]
SLOT_RE = re.compile(r"\[(\w+) : ([^\]]+)\]")


def parse(annot: str):
    """Return (plain text, [(slot, start, end)])."""
    out, spans, pos = [], [], 0
    for m in SLOT_RE.finditer(annot):
        out.append(annot[pos:m.start()])
        start = sum(len(x) for x in out)
        val = m.group(2).strip()
        out.append(val)
        spans.append((m.group(1), start, start + len(val)))
        pos = m.end()
    out.append(annot[pos:])
    return "".join(out), spans


def swap_slots(carrier: str, donor: str):
    """Fill the carrier's slots with the donor's values when both have the same slot sequence."""
    c = SLOT_RE.findall(carrier)
    d = SLOT_RE.findall(donor)
    if not c or [s for s, _ in c] != [s for s, _ in d]:
        return None
    it = iter(d)
    return SLOT_RE.sub(lambda m: f"[{m.group(1)} : {next(it)[1]}]", carrier)


def qlang(rng):
    return rng.randrange(2)


def examples_for(text, spans, scenario, intent, lang, src, rng):
    qs = []
    # choice: gold scenario + distractors
    k = rng.randint(3, 8)
    opts = [scenario] + rng.sample([s for s in SCEN if s != scenario], k - 1)
    rng.shuffle(opts)
    L = qlang(rng)
    qs.append({"type": "choice", "text": rng.choice(CHOICE_Q)[L],
               "options": [SCENARIOS[o][qlang(rng) if rng.random() < 0.3 else L] for o in opts],
               "target": [1.0 if o == scenario else 0.0 for o in opts]})
    # noul: one true, one or two false (one hard negative from the same scenario when possible)
    same = [i for i in INT if i.split("_")[0] == intent.split("_")[0] and i != intent]
    negs = ([rng.choice(same)] if same else []) + [rng.choice([i for i in INT if i != intent])]
    for it, y in [(intent, 1.0)] + [(n, 0.0) for n in negs]:
        L = qlang(rng)
        qs.append({"type": "noul", "text": rng.choice(NOUL_Q)[L].format(INTENTS[it][L]), "target": y})
    # span: present slots (one), plus one absent slot as null
    present = [s for s in spans if s[0] in SLOTS]
    if present:
        s, a, b = rng.choice(present)
        L = qlang(rng)
        qs.append({"type": "span", "text": rng.choice(SPAN_Q)[L].format(SLOTS[s][L]), "target": [a, b]})
    if rng.random() < 0.5:
        names = {s for s, _, _ in spans}
        absent = rng.choice([s for s in SLOTS if s not in names])
        L = qlang(rng)
        qs.append({"type": "span", "text": rng.choice(SPAN_Q)[L].format(SLOTS[absent][L]), "target": None})
    return {"state": text, "lang": lang, "source": src, "questions": qs}


def build(raw_dir: str, split: str, seed: int = 0):
    rng = random.Random(seed)
    en = pd.read_parquet(f"{raw_dir}/en-US.{split}.parquet").set_index("id")
    es = pd.read_parquet(f"{raw_dir}/es-ES.{split}.parquet").set_index("id")
    for df, lang in ((en, "en"), (es, "es")):
        for _, r in df.iterrows():
            text, spans = parse(r.annot_utt)
            yield examples_for(text, spans, SCEN[r.scenario], INT[r.intent], lang, f"massive-{lang}", rng)
    # Spanglish: carrier in one language, slot values from the other
    for i in en.index.intersection(es.index):
        a, b = en.loc[i], es.loc[i]
        for carrier, donor in ((b.annot_utt, a.annot_utt), (a.annot_utt, b.annot_utt)):
            mixed = swap_slots(carrier, donor)
            if mixed and rng.random() < 0.6:
                text, spans = parse(mixed)
                yield examples_for(text, spans, SCEN[a.scenario], INT[a.intent], "mix", "massive-mix", rng)


if __name__ == "__main__":
    raw, split, out = sys.argv[1:4]
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for ex in build(raw, split):
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
    print(n, "examples ->", out)
