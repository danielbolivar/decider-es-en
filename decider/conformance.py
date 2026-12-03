"""Write reference outputs of the NumPy engine for the other engines' tests.

python -m decider.conformance dist/decider-es-en dist/conformance.json
"""
import json
import sys

from .engine import Decider

CASES = [
    ("Recuérdame pagar el arriendo el viernes a las 8 am", [
        {"type": "noul", "text": "The person wants a reminder."},
        {"type": "choice", "text": "¿Qué app debería encargarse?", "options": ["calendario", "música", "notas", "clima"]},
        {"type": "span", "text": "Extract the time."},
        {"type": "score", "text": "How urgent is it?", "options": ["low", "medium", "high"]}]),
    ("hey bro, can you send me el link del meeting de mañana? 🙏", [
        {"type": "noul", "text": "El mensaje pide algo."},
        {"type": "span", "text": "Extrae el día."},
        {"type": "choice", "text": "Who is this for?", "options": ["a friend", "a client", "a bank"]}]),
    ("Your package was delivered. Tu paquete fue entregado en la portería.", [
        {"type": "noul", "text": "This is spam."}, {"type": "span", "text": "Extract the phone number."}]),
    ("ÑANDÚ   café\tcon   leche…  ¿cuánto vale? $4.50 USD", [
        {"type": "span", "text": "Extract the price."},
        {"type": "score", "text": "¿Qué tan positivo es el tono?", "options": ["negativo", "neutral", "positivo"]}]),
    ("", [{"type": "noul", "text": "The message is empty."}]),
]


def main(model_dir, out):
    m = Decider.load(model_dir)
    res = []
    for state, qs in CASES:
        r = m.answer(state, qs)
        res.append({"state": state, "questions": qs, "state_ids": m.tok.encode(state, limit=127)[0][:127],
                    "answers": r["answers"]})
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(res), "cases ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
