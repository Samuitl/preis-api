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


def normalize(text: Optional[str]) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return " ".join(text.split())


def tokens(text: Optional[str]) -> list[str]:
    return _TOKEN.findall(normalize(text))


def is_model_token(tok: str) -> bool:
    """Modellnummer: enthält Ziffern und Buchstaben (dhr243, s23, rx-100) oder ist lang und numerisch (EAN)."""
    has_d = any(c.isdigit() for c in tok)
    has_a = any(c.isalpha() for c in tok)
    return (has_d and has_a and len(tok) >= 3) or (tok.isdigit() and len(tok) >= 8)


def compact(tok: str) -> str:
    return re.sub(r"[-.\s]", "", tok)


def content_tokens(text: Optional[str]) -> list[str]:
    out, seen = [], set()
    for t in tokens(text):
        if t in STOPWORDS or len(t) < 2 or (t.isdigit() and len(t) < 3):
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def build_query(title: str, max_terms: int = 6) -> str:
    """Suchbegriff aus einem Aurena-Titel: Stoppwörter weg, Modellnummern zuerst, höchstens max_terms Wörter."""
    toks = content_tokens(title)
    models = [t for t in toks if is_model_token(t)]
    words = [t for t in toks if not is_model_token(t)]
    # typische Mengenangaben "2x", "3er" entfernen
    words = [w for w in words if not re.fullmatch(r"\d+(x|er|tlg|teilig)?", w)]
    return " ".join((models + words)[:max_terms])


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
    """Grobe Passgenauigkeit 0–1 ohne LLM: Anteil der Suchwörter im Titel; Modellnummern zählen doppelt
    und müssen (als kompakte Schreibweise) vorkommen."""
    q = content_tokens(query)
    if not q:
        return 0.0
    tt = normalize(title)
    t_compact = compact(tt)
    t_tokens = set(tokens(tt))
    score = total = 0.0
    for tok in q:
        w = 2.0 if is_model_token(tok) else 1.0
        total += w
        if tok in t_tokens or (is_model_token(tok) and compact(tok) in t_compact):
            score += w
        elif not is_model_token(tok) and len(tok) >= 5 and any(x.startswith(tok[:5]) for x in t_tokens):
            score += 0.7 * w                     # Stammform: "bohrhammer" ~ "bohrhammers"
    models = [t for t in q if is_model_token(t)]
    if models and not any(compact(m) in t_compact for m in models):
        return min(score / total, 0.3)           # Modellnummer fehlt -> höchstens schwach
    return score / total


def has_excluded(title: str, exclude_words: Iterable[str], lot_text: str = "") -> Optional[str]:
    """Erstes Ausschlusswort im Titel, das nicht auch im Lostext vorkommt."""
    t, lot = normalize(title), normalize(lot_text)
    for w in exclude_words or []:
        w = normalize(w)
        if w and re.search(r"(?<![0-9a-zäöüß])" + re.escape(w) + r"(?![0-9a-zäöüß])", t) and w not in lot:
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
