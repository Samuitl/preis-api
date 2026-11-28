"""Text-Hilfen: Suchbegriffe bilden, Zustand aus Text erkennen, einfache Ähnlichkeit (für quick und Fake-LLM)."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, Optional

STOPWORDS = {
    # deutsch
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "eines", "einem", "einen", "und", "oder",
    "mit", "ohne", "für", "fuer", "von", "vom", "zum", "zur", "im", "in", "am", "an", "auf", "aus", "bei", "bis",
    "sehr", "nur", "auch", "wie", "ist", "sind", "wird", "werden", "zu", "als", "ca", "inkl", "inklusive", "incl",
    "plus", "nr", "art", "typ", "type", "neu", "neuwertig", "gebraucht", "original", "orig", "top", "zustand",
    "gut", "guter", "gutem", "funktionsfähig", "funktionstüchtig", "voll", "komplett", "stück", "stk", "st",
    "x", "je", "pro", "farbe", "groß", "klein",
    # Aurena-typisch
    "los", "lot", "posten", "konvolut", "restposten", "sammlung", "auktion", "position", "pos", "nachlass",
    "überlagerung", "retoure", "retourware", "aussteller", "ausstellungsstück",
    # englisch
    "the", "and", "with", "for", "of", "new", "used", "set",
}

ACCESSORY_WORDS = ["hülle", "case", "cover", "schutzfolie", "folie", "ersatzteil", "ersatzteile", "akku leer",
                   "nur akku", "nur ladegerät", "ladekabel", "kabel", "adapter", "tasche", "koffer leer",
                   "attrappe", "dummy", "suche", "tausche", "defekt", "bastler"]

_TOKEN = re.compile(r"[0-9a-zäöüß]+(?:[-.][0-9a-zäöüß]+)*", re.IGNORECASE)


# Maß- und Speicherangaben: sind Eigenschaften, keine Modellnummern ("128gb", "18v", "5g", "4k", "55zoll")
UNITS = ("gb", "tb", "mb", "v", "w", "wh", "ah", "mah", "mm", "cm", "m", "kg", "g", "l", "ml", "zoll", "hz",
         "mhz", "ghz", "k", "mp", "nm", "ps", "kw", "bar", "x", "er", "tlg", "teilig", "stk", "st")
_UNIT_RE = re.compile(r"^(\d+(?:[.,]\d+)?)(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")$")
_JOIN_UNIT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s+(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")\b")
# Wörter, die eine andere Variante desselben Modells kennzeichnen (iPhone 13 ≠ iPhone 13 Pro/mini)
VARIANT_WORDS = {"pro", "max", "mini", "plus", "ultra", "lite", "fe", "se", "air", "xl", "xs", "neo", "slim",
                 "edge", "note", "compact", "solo"}


_VARIANT_RE = re.compile(r"(?<![a-zäöüß])(" + "|".join(sorted(VARIANT_WORDS, key=len, reverse=True)) + r")(?![a-zäöüß])")
# Fachbegriffe, deren zweiter Teil kein Variantenwort ist (SDS-Plus-Aufnahme, Wi-Fi Plus …)
_NOT_VARIANT_RE = re.compile(r"(?<![a-zäöüß])(sds[- ]?(plus|max|top)|wi[- ]?fi[- ]?plus|disney[- ]?plus|usb[- ]?c?[- ]?pro)(?![a-zäöüß])")
_FOR_RE = re.compile(r"(?<![a-zäöüß])(für|fuer|for|passend|kompatibel|geeignet)(?![a-zäöüß])")
# vor einem Zubehörwort: dann ist es Beigabe zum Gerät ("mit Hülle", "inkl. Ladekabel"), kein reines Zubehör
_WITH_WORDS = {"mit", "inkl", "inklusive", "incl", "samt", "plus", "und", "neue", "neuer", "neuem", "neues",
               "gratis", "zusätzlich", "zusätzliche", "dazu", "+", "&"}


def normalize(text: Optional[str]) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _JOIN_UNIT.sub(r"\1\2", text)                 # "128 GB" -> "128gb", "18 V" -> "18v"
    return " ".join(text.split())


def tokens(text: Optional[str]) -> list[str]:
    """Wörter; Bindestrich-Wörter ohne Ziffern werden geteilt ("akku-bohrhammer" -> "akku", "bohrhammer"),
    Modellnummern bleiben zusammen ("dhr-243", "rx-100")."""
    out = []
    for t in _TOKEN.findall(normalize(text)):
        if "-" in t and not any(c.isdigit() for c in t):
            out += [p for p in t.split("-") if p]
        else:
            out.append(t)
    return out


def unit_of(tok: str) -> Optional[tuple[str, str]]:
    """'128gb' -> ('128', 'gb'); sonst None."""
    m = _UNIT_RE.match(tok)
    return (m.group(1).replace(",", "."), m.group(2)) if m else None


def is_model_token(tok: str) -> bool:
    """Modellnummer: Ziffern und Buchstaben gemischt (dhr243, s23, ps5, rx-100) oder lang und numerisch (EAN).
    Maß-/Speicherangaben (128gb, 18v) zählen nicht."""
    if unit_of(tok):
        return False
    has_d = any(c.isdigit() for c in tok)
    has_a = any(c.isalpha() for c in tok)
    return (has_d and has_a and len(tok) >= 2) or (tok.isdigit() and len(tok) >= 8)


def is_number_token(tok: str) -> bool:
    """Kurze Zahl als Teil der Produktbezeichnung ("iPhone 13", "Canon 80", "Golf 7")."""
    return tok.isdigit() and len(tok) <= 4


def compact(tok: str) -> str:
    return re.sub(r"[-.\s]", "", tok)


def content_tokens(text: Optional[str]) -> list[str]:
    """Inhaltswörter ohne Stoppwörter. Eine kurze Zahl bleibt nur, wenn sie direkt auf ein Inhaltswort folgt
    ("iphone 13", "golf 7"); Mengen und Losnummern ("mit 2 Akkus", "Los 17") fallen weg."""
    out, seen = [], set()
    prev_word = False
    for t in tokens(text):
        if t in STOPWORDS:
            prev_word = False
            continue
        if is_number_token(t):
            keep = prev_word
            prev_word = False
            if not keep:
                continue
        else:
            if len(t) < 2:
                prev_word = False
                continue
            prev_word = t.isalpha()
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def search_terms(query: str) -> tuple[list[str], list[str]]:
    """Für die Datenbank-Suche: (Modellnummern, übrige Wörter inkl. kurzer Zahlen). Maßangaben fallen weg –
    sie werden nur bei der Bewertung der Treffer berücksichtigt."""
    toks = [t for t in content_tokens(query) if not unit_of(t)]
    return [t for t in toks if is_model_token(t)], [t for t in toks if not is_model_token(t)]


def build_query(title: str, max_terms: int = 6) -> str:
    """Suchbegriff aus einem Aurena-Titel: Stoppwörter weg, Reihenfolge bleibt ("apple iphone 13 128gb"),
    Mengenangaben ("2x", "3er") weg, höchstens max_terms Wörter."""
    toks = [t for t in content_tokens(title) if not re.fullmatch(r"\d+(x|er|tlg|teilig|stk|st)", t)]
    return " ".join(toks[:max_terms])


def query_variants(query: str) -> list[str]:
    """Schreibweisen einer Modellnummer: 'dhr243' -> 'dhr 243', 'dhr-243' (für die Zusatzrunde)."""
    out = []
    for t in tokens(query):
        if is_model_token(t):
            c = compact(t)
            m = re.fullmatch(r"([a-zäöü]+)(\d+.*)", c)
            if m:
                out += [f"{m.group(1)} {m.group(2)}", f"{m.group(1)}-{m.group(2)}", c]
    return list(dict.fromkeys(v for v in out if v != query))


def similarity(query: str, title: str) -> float:
    """Grobe Passgenauigkeit 0–1 ohne LLM.
    * Modellnummern und kurze Zahlen ("13") zählen doppelt und MÜSSEN vorkommen, sonst höchstens 0,3.
    * Maßangaben: gleiche Angabe zählt, abweichende (64gb statt 128gb) -> höchstens 0,4, fehlende halb.
    * Variantenwörter (pro, mini, max …), die nur im Titel oder nur in der Suche stehen -> × 0,6 je Wort.
    * übrige Wörter: Treffer oder Stammform (erste 5 Buchstaben)."""
    q = content_tokens(query)
    if not q:
        return 0.0
    tt = normalize(title)
    t_compact = compact(tt)
    t_list = tokens(tt)
    t_tokens = set(t_list)
    t_units = {u: n for u, n in ((x[1], x[0]) for x in map(unit_of, t_list) if x)}
    score = total = 0.0
    cap = 1.0
    for tok in q:
        u = unit_of(tok)
        if u:
            total += 1.0
            if tok in t_tokens:
                score += 1.0
            elif u[1] in t_units:                         # gleiche Einheit, anderer Wert
                cap = min(cap, 0.4)
            else:
                score += 0.5
            continue
        if is_model_token(tok):
            total += 2.0
            if tok in t_tokens or compact(tok) in t_compact:
                score += 2.0
            else:
                cap = min(cap, 0.3)
            continue
        if is_number_token(tok):
            total += 2.0
            if re.search(rf"(?<![0-9.,]){tok}(?![0-9]|[.,][0-9])", tt):
                score += 2.0
            else:
                cap = min(cap, 0.3)
            continue
        total += 1.0
        if tok in t_tokens:
            score += 1.0
        elif len(tok) >= 5 and any(x.startswith(tok[:5]) for x in t_tokens):
            score += 0.7                                  # Stammform: "bohrhammer" ~ "bohrhammers"
    # Eindeutige Modellnummer gefunden: fehlende allgemeine Wörter (Marke, "Akku", "Bohrhammer") zählen kaum noch
    models = [t for t in q if is_model_token(t)]
    if models and cap == 1.0 and all(m in t_tokens or compact(m) in t_compact for m in models):
        score = max(score, 0.85 * total)
    q_var = {t for t in q if t in VARIANT_WORDS}
    t_var = set(_VARIANT_RE.findall(_NOT_VARIANT_RE.sub(" ", tt)))
    factor = 0.6 ** len(q_var ^ t_var)
    # Zubehör "für iPhone 13": steht vor der Produktkennung ein "für/passend/kompatibel", ist es kein Gerät
    key = next((t for t in q if is_model_token(t) or is_number_token(t)), None) or next(
        (t for t in q if not unit_of(t)), None)
    if key:
        m = re.search(rf"(?<![0-9a-zäöüß]){re.escape(key)}", tt) or re.search(re.escape(compact(key)), t_compact)
        if m and _FOR_RE.search(tt[: m.start()]):
            cap = min(cap, 0.3)
    return round(min(cap, score / total * factor), 3)


def has_excluded(title: str, exclude_words: Iterable[str], lot_text: str = "") -> Optional[str]:
    """Erstes Ausschlusswort im Titel, das nicht auch im Lostext vorkommt. Steht direkt davor "mit", "inkl.",
    "neue" o. ä. (bis zu 3 Wörter vorher), ist es eine Beigabe ("iPhone 13 mit Hülle") und zählt nicht."""
    t, lot = normalize(title), normalize(lot_text)
    for w in exclude_words or []:
        w = normalize(w)
        if not w or w in lot:
            continue
        for m in re.finditer(r"(?<![0-9a-zäöüß])" + re.escape(w) + r"(?![0-9a-zäöüß])", t):
            before = re.findall(r"[0-9a-zäöüß]+|[+&]", t[: m.start()])[-3:]
            if not any(b in _WITH_WORDS for b in before):
                return w
    return None


_CONDITION_RULES = [
    ("defekt", r"\bdefekt|\bbastler|\bersatzteil|\bfür teile|\bnicht funktionsf|\bfunktioniert nicht|\bbeschädigt"),
    ("wie_neu", r"\bwie neu\b|\bneuwertig|\bunbenutzt\b.*\bgeöffnet|\bausgepackt|\bkaum benutzt|\bneuzustand"),
    ("neu", r"\bneu\b|\bovp\b|\boriginalverpackt|\bunbenutzt|\bfabrikneu|\bnagelneu|\bneuware"),
    ("gebraucht_gut", r"\bsehr gut|\bguter zustand|\bgutem zustand|\bgepflegt|\bfunktionsfähig|\bfunktionstüchtig|\bleichte gebrauchsspuren"),
    ("gebraucht", r"\bgebraucht|\bgebrauchsspuren|\bkratzer|\babgenutzt|\bverschlissen"),
]


def condition_from_text(*texts: Optional[str]) -> str:
    t = normalize(" ".join(x for x in texts if x))
    if not t:
        return "unbekannt"
    for cond, pattern in _CONDITION_RULES:
        if re.search(pattern, t):
            if cond == "neu" and re.search(r"\bwie neu\b", t):
                return "wie_neu"
            return cond
    return "unbekannt"


def identity_key(title: str, category_path: list[str], description: Optional[str]) -> str:
    base = normalize(title) + "|" + " > ".join(normalize(c) for c in category_path or []) + "|" + \
        normalize(description)[:500]
    return hashlib.sha256(base.encode("utf-8")).hexdigest()
