"""Sicherheit (confidence) 0–1, nur Code.

confidence = Erkennung × Menge × Verkaufsanteil × Streuung × Datenalter × breitere Suche
  Erkennung        identification_confidence aus Schritt A (quick: 0,6)
  Menge            1 − exp(−n / n_scale)                       (n = genutzte Vergleiche; 6 Vergleiche ≈ 0,63)
  Verkaufsanteil   (1 − sold_bonus) + sold_bonus × Anteil verkaufter Preise am Gewicht
  Streuung         1 bei P75/P25 ≤ spread_ok, linear bis 0,3 bei ≥ spread_bad
  Datenalter       1 bei ≤ age_ok_h Stunden, linear bis 0,7 bei ≥ age_bad_h
  breitere Suche   1 − broader_penalty × Gewichtsanteil der Zusatzrunden-Treffer zu Familie/Nachfolger
Im Modus quick höchstens quick_confidence_cap.
"""
from __future__ import annotations

import math
from typing import Optional


def _lin(x: float, good: float, bad: float, floor: float) -> float:
    if x <= good:
        return 1.0
    if x >= bad:
        return floor
    return 1.0 - (1.0 - floor) * (x - good) / (bad - good)


def compute_confidence(cfg: dict, identification: float, n_used: int, sold_share: float,
                       spread: Optional[float], data_age_hours: Optional[float], broader_share: float = 0.0,
                       quick: bool = False) -> float:
    c = cfg["confidence"]
    if n_used <= 0:
        return 0.0
    f_ident = max(0.0, min(1.0, identification))
    f_n = 1.0 - math.exp(-n_used / float(c["n_scale"]))
    f_sold = (1.0 - c["sold_bonus"]) + c["sold_bonus"] * max(0.0, min(1.0, sold_share))
    f_spread = _lin(spread, c["spread_ok"], c["spread_bad"], 0.3) if spread else 0.5
    f_age = _lin(data_age_hours, c["age_ok_h"], c["age_bad_h"], 0.7) if data_age_hours is not None else 0.9
    f_broad = 1.0 - c["broader_penalty"] * max(0.0, min(1.0, broader_share))
    conf = f_ident * f_n * f_sold * f_spread * f_age * f_broad
    if quick:
        conf = min(conf, float(cfg["quick_confidence_cap"]))
    return round(max(0.0, min(1.0, conf)), 3)
