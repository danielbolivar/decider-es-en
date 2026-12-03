"""Rough es/en/mix tagger from function words, used to re-tag and audit written messages."""
import re

ES = set("""el la los las un una unos unas de del que y en por para con sin pero porque como cuando donde qué
quién cómo cuándo dónde es son está están estoy estás fue era ser estar hay tengo tiene tienes tenemos hacer
voy vas va vamos me te se le les nos mi mis tu tus su sus yo tú él ella nosotros ustedes muy más ya no sí también
mañana hoy ayer porfa gracias hola bueno pues entonces ahora esto eso este esta ese esa algo nada todo todos
necesito quiero puedes puede podemos al lo mucho poco aquí allá acá parce wey che jaja""".split())
EN = set("""the a an of and to in on for with without but because how when where what who is are was were be
been am i you he she we they my your his her our their it this that these those there here do does did don't
can can't could would should will won't have has had not no yes just so if or at from by about please thanks
hey hi ok okay lol today tomorrow yesterday now need want get got going gonna let me us them""".split())
WORD = re.compile(r"[a-záéíóúñü']+", re.I)


def tag(text: str) -> str:
    ws = [w.lower() for w in WORD.findall(text)]
    es = sum(w in ES and w not in EN for w in ws)
    en = sum(w in EN and w not in ES for w in ws)
    if es >= 2 and en >= 2:
        return "mix"
    if es >= en:
        return "es" if es else ("en" if en else "es")
    return "en"
