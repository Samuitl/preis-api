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
    text = re.sub(r"(?<![0-9a-zäöüß])f\s*/\s*(?=\d)", "f", text)                 # "f/1.8" -> "f1.8"
    text = re.sub(r"(?<![0-9.,])1\s*:\s*(\d+(?:[.,]\d+)?)", r"f\1", text)          # "1:1.8" -> "f1.8"
    text = re.sub(r"(?<![0-9])(\d+)\s*-\s*(\d+)\s*mm\b", r"\1-\2mm", text)       # "16 - 50 mm" -> "16-50mm"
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


_RANGE_RE = re.compile(r"^(\d+-\d+)(mm)$")           # Brennweitenbereich "16-50mm"
_APERTURE_RE = re.compile(r"^f(\d+(?:[.,]\d+)?)$")    # Blende "f1.8"


def unit_of(tok: str) -> Optional[tuple[str, str]]:
    """'128gb' -> ('128', 'gb'), '16-50mm' -> ('16-50', 'mm-zoom'), 'f1.8' -> ('1.8', 'blende'); sonst None."""
    m = _UNIT_RE.match(tok)
    if m:
        return m.group(1).replace(",", "."), m.group(2)
    m = _RANGE_RE.match(tok)
    if m:
        return m.group(1), "mm-zoom"
    m = _APERTURE_RE.match(tok)
    if m:
        return m.group(1).replace(",", "."), "blende"
    return None


_UNIT_FAMILY = {"mm-zoom": "mm"}


def model_pattern(tok: str) -> str:
    """Regex für eine Modellnummer in einem Titel, mit Wortgrenzen und optionalen Trennzeichen:
    'dhr243' -> findet "DHR243", "DHR 243", "DHR-243", "DHR243Z" (Buchstaben-Zusatz nach Ziffern erlaubt),
    aber nicht "DHR2430". '80d' -> "80D", "80 D", nicht "1680D" oder "80D074833".
    'x-t3' -> "X-T3", "XT3", "XT-3", nicht "X-T30". Kurze Buchstabengruppen dürfen getrennt sein (x-t)."""
    parts = re.findall(r"[a-zäöüß]+|\d+", compact(tok.lower()))
    pieces = []
    for p in parts:
        pieces.append(r"[-. ]?".join(re.escape(c) for c in p) if p.isalpha() and len(p) <= 2 else re.escape(p))
    body = r"[-. ]?".join(pieces)
    tail = r"(?![0-9])" if parts and parts[-1].isdigit() else r"(?![0-9a-zäöüß])"
    return r"(?<![0-9a-zäöüß])(?<![0-9a-zäöüß]-)" + body + tail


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


# Wörter, die nur die Gattung oder den Umfang beschreiben: in der Datenbank-Suche nicht verlangt,
# bei der Bewertung nur halb gezählt ("Objektiv", "Kamera") bzw. gesondert ausgewertet ("Gehäuse", "Body")
# gleiche Marke, andere Schreibweise (Suche und Bewertung behandeln sie gleich)
BRAND_ALIASES = {"fujifilm": ["fuji"], "fuji": ["fujifilm"], "volkswagen": ["vw"], "vw": ["volkswagen"],
                 "hewlett": ["hp"], "panasonic": ["lumix"], "lumix": ["panasonic"], "dewalt": ["de walt"],
                 "mercedes": ["mercedes-benz", "benz"], "playstation": ["ps"], "nintendo": ["switch"]}
GENERIC_WORDS = {"objektiv", "kamera", "camera", "digitalkamera", "systemkamera", "spiegelreflexkamera",
                 "spiegelreflex", "dslr", "dslm", "handy", "smartphone", "gerät", "maschine", "set", "kit"}
BODY_WORDS = {"gehäuse", "gehaeuse", "body", "nur gehäuse"}
_LENS_RE = re.compile(r"\d+-\d+mm|(?<![a-zäöüß])(objektiv\w*|kit|set|komplettset|komplettpaket|zoomobjektiv)"
                      r"(?![a-zäöüß])|\d+mm")
_MULTI_LENS_RE = re.compile(r"(?<![a-zäöüß0-9])(\d+|zwei|drei|vier|fünf|mehrere)\s*x?\s*objektiv\w*")


def search_terms(query: str, max_words: int = 3) -> tuple[list[str], list[str]]:
    """Für die Datenbank-Suche: (Modellnummern, höchstens max_words weitere Wörter in Titelreihenfolge).
    Nicht verlangt werden: Maßangaben, Dezimalzahlen, Gattungs- und Umfangswörter – sie zählen nur bei der
    Bewertung der Treffer. Kurze Modellnummern (≤ 4 Zeichen, z. B. "80d", "xt3") sind mehrdeutig, dann wird
    zusätzlich das erste Wort (meist die Marke) verlangt."""
    toks = [t for t in content_tokens(query) if not unit_of(t)]
    models = [t for t in toks if is_model_token(t)]
    words = [t for t in toks if not is_model_token(t) and "." not in t and "," not in t
             and t not in GENERIC_WORDS and t not in BODY_WORDS]
    if models:
        short = all(len(compact(m)) <= 4 for m in models)
        return models, (words[:1] if short and words and words[0].isalpha() else [])
    return models, words[:max_words]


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
    t_units: dict[str, str] = {}
    for x in map(unit_of, t_list):
        if x:
            t_units.setdefault(_UNIT_FAMILY.get(x[1], x[1]), x[0])
    if "blende" not in t_units:                           # "Canon 50mm 1.4 USM": nackte Zahl = Blende
        bare = next((t for t in t_list if re.fullmatch(r"[0-9][.,][0-9]", t)), None)
        if bare:
            t_units["blende"] = bare.replace(",", ".")
    score = total = 0.0
    cap = 1.0
    for tok in q:
        u = unit_of(tok)
        if u:
            total += 1.0
            if tok in t_tokens:
                score += 1.0
            elif _UNIT_FAMILY.get(u[1], u[1]) in t_units:  # gleiche Einheit, anderer Wert (50mm vs 18-55mm)
                cap = min(cap, 0.4)
            else:
                score += 0.5
            continue
        if is_model_token(tok):
            total += 2.0
            if re.search(model_pattern(tok), tt):
                score += 2.0
            else:
                cap = min(cap, 0.3)
            continue
        if tok in BODY_WORDS:
            continue                                      # wird unten als Gehäuse/Set-Regel ausgewertet
        if tok in GENERIC_WORDS:
            total += 0.5
            if tok in t_tokens or (len(tok) >= 5 and any(x.startswith(tok[:5]) for x in t_tokens)):
                score += 0.5
            continue
        if is_number_token(tok):
            total += 2.0
            if re.search(rf"(?<![0-9.,]){tok}(?![0-9]|[.,][0-9])", tt):
                score += 2.0
            else:
                cap = min(cap, 0.3)
            continue
        total += 1.0
        if tok in t_tokens or any(a in t_tokens for a in BRAND_ALIASES.get(tok, [])):
            score += 1.0
        elif len(tok) >= 5 and any(x.startswith(tok[:5]) for x in t_tokens):
            score += 0.7                                  # Stammform: "bohrhammer" ~ "bohrhammers"
    if total == 0:
        return 0.0
    # Eindeutige Modellnummer gefunden: fehlende allgemeine Wörter (Marke, "Akku", "Bohrhammer") zählen kaum noch.
    # Kurze Modellnummern ("80d", "xt3") sind mehrdeutig – dann muss zusätzlich das erste Wort (Marke) passen.
    models = [t for t in q if is_model_token(t)]
    first_word = next((t for t in q if t.isalpha() and t not in GENERIC_WORDS and t not in BODY_WORDS), None)
    long_model = any(len(compact(m)) >= 5 for m in models)
    brand_ok = first_word is not None and (first_word in t_tokens
                                           or any(a in t_tokens for a in BRAND_ALIASES.get(first_word, [])))
    if models and cap == 1.0 and all(re.search(model_pattern(m), tt) for m in models):
        if long_model or brand_ok:
            score = max(score, 0.85 * total)
        elif first_word is not None and not brand_ok:
            cap = min(cap, 0.5)                           # "80D" ohne "Canon": wahrscheinlich etwas anderes
    # Gehäuse oder Set: "Gehäuse/Body" gesucht, Treffer mit Objektiv -> anderer Umfang (und umgekehrt)
    tt_lens = re.sub(r"ohne\s+\S+", " ", tt)
    q_body = any(t in BODY_WORDS for t in q)
    q_lens = any((unit_of(t) or ("", ""))[1] == "mm-zoom" for t in q)
    t_lens = bool(_LENS_RE.search(tt_lens)) and not any(b in tt for b in ("gehäuse", "body")) \
        or bool(re.search(r"\d+-\d+mm|(?<![a-zäöüß])kit(?![a-zäöüß])", tt_lens))
    t_body = any(b in t_tokens for b in ("gehäuse", "gehaeuse", "body")) or "nur gehäuse" in tt
    if (q_body and t_lens) or (q_lens and t_body and not t_lens):
        cap = min(cap, 0.6)
    # mehrere Objektive im Treffer ("mit 2 Objektiven", "50mm & 24mm"), gesucht ist höchstens eins
    lens_specs = {x for x in re.findall(r"\d+(?:-\d+)?mm", tt)}
    q_specs = {t for t in q if (unit_of(t) or ("", ""))[1] in ("mm", "mm-zoom")}
    multi = bool(_MULTI_LENS_RE.search(tt)) or len(lens_specs - q_specs) >= 1 and len(lens_specs) >= 2
    if multi and len(q_specs) <= 1:
        cap = min(cap, 0.6)
    q_var = {t for t in q if t in VARIANT_WORDS}
    t_var = set(_VARIANT_RE.findall(_NOT_VARIANT_RE.sub(" ", tt)))
    factor = 0.6 ** len(q_var ^ t_var)
    if is_for_accessory(query, title):
        cap = min(cap, 0.3)
    return round(min(cap, score / total * factor), 3)


def is_for_accessory(query: str, title: str) -> bool:
    """Zubehör "für iPhone 13": steht vor der Produktkennung ein "für/passend/kompatibel", ist es kein Gerät."""
    q = content_tokens(query)
    tt = normalize(title)
    key = next((t for t in q if is_model_token(t) or is_number_token(t)), None) or next(
        (t for t in q if not unit_of(t)), None)
    if not key:
        return False
    m = re.search(rf"(?<![0-9a-zäöüß]){re.escape(key)}", tt) or re.search(re.escape(compact(key)), compact(tt))
    return bool(m and _FOR_RE.search(tt[: m.start()]))


_WANTED_RE = re.compile(r"(?<![a-zäöüß])(suche|gesucht|kaufe|tausche|ankauf)(?![a-zäöüß])")


def hard_exclusion(query: str, title: str, lot_text: str = "") -> Optional[str]:
    """Nur eindeutige Fälle (für den Vorfilter im Modus full, vor dem LLM): Gesuche, Tauschangebote und Zubehör
    "für …". Alles andere – Varianten, Umfang, Zubehör-Wörter – entscheidet das LLM."""
    t, lot = normalize(title), normalize(lot_text)
    m = _WANTED_RE.search(t)
    if m and m.group(1) not in lot:
        return f"Gesuch/Tausch ('{m.group(1)}')"
    if is_for_accessory(query, title):
        return "Zubehör ('für …')"
    return None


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


# Wortteile, an denen man Zubehör/Literatur auch in Zusammensetzungen erkennt ("Batteriegriff", "Kameratasche")
ACCESSORY_PARTS = ["griff", "handbuch", "buch", "anleitung", "cage", "schutzglas", "panzerglas", "displayschutz",
                   "folie", "blende", "wechselplatte", "ladegerät", "ladegeraet", "auslöser", "fernauslöser",
                   "tasche", "hülle", "huelle", "adapter", "kabel", "stativ", "akkupack", "netzteil", "dummy",
                   "objektivdeckel", "gehäusedeckel", "bajonettdeckel", "sonnenblende", "filter"]


def has_accessory_part(title: str, lot_text: str = "") -> Optional[str]:
    """Zubehör-Wortteil in einem Wort des Titels (nicht als Beigabe nach "mit/inkl./+", nicht im Lostext)."""
    t, lot = normalize(title), normalize(lot_text)
    words = re.findall(r"[0-9a-zäöüß]+|[+&]", t)
    for i, w in enumerate(words):
        for part in ACCESSORY_PARTS:
            if part in w and part not in lot:
                if not any(b in _WITH_WORDS for b in words[max(0, i - 3):i]):
                    return part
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
