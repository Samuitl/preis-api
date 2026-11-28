"""Preisberechnung (nur Code, kein LLM).

Ablauf für eine Liste geprüfter Vergleiche:
1. nur Vergleiche mit relevance >= min_relevance und ohne Ausschlussgrund
2. Preis auf den Zustand des Loses umrechnen: preis × faktor[los] / faktor[vergleich]
3. Angebotspreise (willhaben aktiv, eBay aktiv) mit asking_to_sold_factor abwerten
4. Gewicht = Relevanz × Quellengewicht (× broader_match_weight bei Zusatzrunden-Treffern zu Modellfamilie/Nachfolger)
5. Ausreißer per IQR (1,5 × IQR) entfernen
6. gewichteter Median = expected, gewichtete Quantile 25/75 = p25/p75
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .models import Comparable, Price, SourceStats


def quantile(values: Sequence[float], q: float) -> float:
    """Ungewichtetes Quantil (lineare Interpolation)."""
    s = sorted(values)
    if not s:
        raise ValueError("leere Liste")
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """Gewichtetes Quantil: jeder Wert steht in der Mitte seines Gewichtsanteils (Hazen-Lage),
    dazwischen linear interpoliert, außerhalb auf Minimum/Maximum begrenzt.
    Der Median gleicher Gewichte entspricht dem gewöhnlichen Median."""
    pairs = sorted((v, w) for v, w in zip(values, weights) if w > 0)
    if not pairs:
        raise ValueError("keine positiven Gewichte")
    total = sum(w for _, w in pairs)
    cum, pts = 0.0, []
    for v, w in pairs:
        pts.append(((cum + w / 2) / total, v))
        cum += w
    if q <= pts[0][0]:
        return pts[0][1]
    if q >= pts[-1][0]:
        return pts[-1][1]
    for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
        if p0 <= q <= p1:
            return v0 if p1 == p0 else v0 + (v1 - v0) * (q - p0) / (p1 - p0)
    return pts[-1][1]                                  # pragma: no cover


def iqr_bounds(values: Sequence[float], k: float = 1.5) -> tuple[float, float]:
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


@dataclass
class PriceOutcome:
    price: Price
    by_source: dict[str, SourceStats]
    used: list[Comparable] = field(default_factory=list)
    n_relevant: int = 0
    sold_share: float = 0.0
    broader_share: float = 0.0
    spread: Optional[float] = None          # p75 / p25


def asking_factor(cfg: dict, category_path: list[str]) -> float:
    table = cfg.get("asking_to_sold_factor") or {}
    for n in range(len(category_path), 0, -1):
        key = " > ".join(category_path[:n])
        if key in table:
            return float(table[key])
    if category_path and category_path[0] in table:
        return float(table[category_path[0]])
    return float(cfg["asking_to_sold_factor_default"])


def compute_price(comps: list[Comparable], cfg: dict, target_condition: str = "unbekannt",
                  category_path: Optional[list[str]] = None, min_relevance: Optional[float] = None,
                  quantity: int = 1) -> PriceOutcome:
    factors = cfg["condition_factors"]
    weights = cfg["source_weights"]
    min_rel = cfg["min_relevance"] if min_relevance is None else min_relevance
    ask = asking_factor(cfg, category_path or [])
    target_f = float(factors.get(target_condition, factors["unbekannt"]))

    cand: list[Comparable] = []
    for c in comps:
        c.used = False
        c.adjusted_price = None
        c.weight = 0.0
        if c.exclude_reason or c.relevance < min_rel or c.price is None or c.price <= 0:
            continue
        comp_f = float(factors.get(c.condition, factors["unbekannt"])) or factors["unbekannt"]
        if c.condition == "defekt" and target_condition != "defekt":
            c.exclude_reason = c.exclude_reason or "defekt (Los nicht defekt)"
            continue
        price = c.price + (c.shipping or 0.0)
        adj = price * target_f / comp_f
        if not c.sold:
            adj *= ask
        w = c.relevance * float(weights.get(c.price_kind, 0.5))
        if c.broader_match:
            w *= float(cfg["broader_match_weight"])
        if w <= 0:
            continue
        c.adjusted_price, c.weight = adj, w
        cand.append(c)

    # Ausreißer
    if len(cand) >= 4:
        lo, hi = iqr_bounds([c.adjusted_price for c in cand])
        kept = []
        for c in cand:
            if lo <= c.adjusted_price <= hi:
                kept.append(c)
            else:
                c.exclude_reason = "Ausreißer (IQR)"
                c.weight = 0.0
        cand = kept
    for c in cand:
        c.used = True

    by_source = source_stats(cand)
    if not cand:
        return PriceOutcome(Price(basis="none", per_unit=True), by_source, [], 0)

    vals = [c.adjusted_price for c in cand]
    ws = [c.weight for c in cand]
    expected = weighted_quantile(vals, ws, 0.5)
    p25 = weighted_quantile(vals, ws, 0.25)
    p75 = weighted_quantile(vals, ws, 0.75)
    total_w = sum(ws)
    sold_w = sum(c.weight for c in cand if c.sold)
    broader_w = sum(c.weight for c in cand if c.broader_match)
    sold_share = sold_w / total_w if total_w else 0.0
    basis = "sold" if sold_share >= 0.999 else ("asking" if sold_share <= 0.001 else "mixed")
    q = max(1, int(quantity or 1))
    price = Price(expected=r2(expected), p25=r2(p25), p75=r2(p75), basis=basis, per_unit=True,
                  total_expected=r2(expected * q), total_p25=r2(p25 * q), total_p75=r2(p75 * q))
    return PriceOutcome(price, by_source, cand, len(cand), sold_share, broader_w / total_w if total_w else 0.0,
                        (p75 / p25) if p25 > 0 else None)


def source_stats(used: list[Comparable]) -> dict[str, SourceStats]:
    """Kennzahlen je Quelle aus den genutzten Vergleichen (Rohpreise, ohne Zustands-/Angebotsumrechnung)."""
    out: dict[str, SourceStats] = {}
    for src, kind in (("willhaben", "asking"), ("ebay_sold", "sold"), ("ebay_active", "asking")):
        prices = [c.price + (c.shipping or 0.0) for c in used if c.source == src]
        n_sold = sum(1 for c in used if c.source == src and c.sold)
        if src == "willhaben" and prices:
            kind = "sold" if n_sold == len(prices) else ("mixed" if n_sold else "asking")
        if not prices:
            out[src] = SourceStats(n=0, kind=kind)
            continue
        out[src] = SourceStats(n=len(prices), median=r2(quantile(prices, 0.5)), p25=r2(quantile(prices, 0.25)),
                               p75=r2(quantile(prices, 0.75)), kind=kind, n_sold=n_sold)
    return out


def combine_components(parts: list[tuple[int, Price]]) -> Price:
    """Bündel: Summe der Bestandteile (Menge × Stückpreis). Quantile werden vereinfacht addiert
    (= vorsichtige Annahme, dass die Bestandteile gemeinsam schwanken)."""
    have = [(q, p) for q, p in parts if p.expected is not None]
    if not have:
        return Price(basis="none", per_unit=False)
    exp = sum(q * p.expected for q, p in have)
    p25 = sum(q * (p.p25 if p.p25 is not None else p.expected) for q, p in have)
    p75 = sum(q * (p.p75 if p.p75 is not None else p.expected) for q, p in have)
    bases = {p.basis for _, p in have}
    basis = bases.pop() if len(bases) == 1 else "mixed"
    return Price(expected=r2(exp), p25=r2(p25), p75=r2(p75), basis=basis, per_unit=False,
                 total_expected=r2(exp), total_p25=r2(p25), total_p75=r2(p75))


def r2(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 2)
