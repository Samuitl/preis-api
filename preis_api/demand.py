"""Nachfrage-Kennzahl (Wiederverkaufs-Wahrscheinlichkeit), nur Code.

Teilwerte (je 0–1, höher = bessere Nachfrage):
  sell_through     verkauft_90T / (verkauft_90T + aktiv)  – eBay verkauft, willhaben "wahrscheinlich verkauft"
  days_to_sell     1 − Median-Verweildauer / demand_days_bad (willhaben: inactive_since − Einstelldatum)
  supply_pressure  1 − (0,5 × min(aktiv / demand_supply_high, 1) + 0,5 × Anteil aktiver Angebote mit Preissenkung)
Score = gewichteter Mittelwert der vorhandenen Teilwerte (Gewichte demand_weights, fehlende Teile werden
herausgerechnet und erzeugen eine Warnung).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional

from .models import Comparable, Demand
from .pricing import quantile


def compute_demand(comps: list[Comparable], cfg: dict, warnings: Optional[list[str]] = None,
                   min_relevance: Optional[float] = None, sold_history: Optional[bool] = None) -> Demand:
    """sold_history=False: Die Quelle hat für diese Kategorien noch gar keine Verkaufsdaten. Dann werden
    Abverkaufsquote und Verweildauer nicht berechnet (0 verkauft hieße sonst fälschlich "keine Nachfrage")."""
    warnings = warnings if warnings is not None else []
    min_rel = cfg["min_relevance"] if min_relevance is None else min_relevance
    # relevante Vergleiche – unabhängig davon, ob sie als Ausreißer aus der Preisrechnung fielen
    rel = [c for c in comps if c.relevance >= min_rel and not (c.exclude_reason and c.exclude_reason != "Ausreißer (IQR)")]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=90)).date()

    def in_90d(c: Comparable) -> bool:
        if not c.date:
            return True
        try:
            return date.fromisoformat(c.date[:10]) >= cutoff
        except ValueError:
            return True

    sold = [c for c in rel if c.sold and in_90d(c)]
    active = [c for c in rel if not c.sold]
    parts: dict[str, float] = {}

    sell_through = None
    if sold_history is False and not sold:
        warnings.append("willhaben: für diese Kategorie noch keine Verkaufsdaten (Full-Läufe noch nicht abgeschlossen) – "
                        "Nachfrage nur aus dem Angebot geschätzt")
    elif sold or active:
        sell_through = len(sold) / (len(sold) + len(active))
        parts["sell_through"] = sell_through

    days = [c.days_listed for c in sold if c.source == "willhaben" and c.days_listed is not None]
    median_days = quantile(days, 0.5) if days else None
    if median_days is not None:
        parts["days_to_sell"] = max(0.0, 1.0 - median_days / float(cfg["demand_days_bad"]))

    if active:
        drop_share = sum(1 for c in active if c.price_drops > 0) / len(active)
        load = min(len(active) / float(cfg["demand_supply_high"]), 1.0)
        parts["supply_pressure"] = 1.0 - (0.5 * load + 0.5 * drop_share)

    weights = cfg["demand_weights"]
    total_w = sum(float(weights.get(k, 0)) for k in parts)
    if not parts or total_w <= 0:
        warnings.append("Nachfrage: keine Daten")
        return Demand(active_listings=len(active), sold_90d=len(sold))
    missing = [k for k in weights if k not in parts and float(weights[k]) > 0]
    if missing:
        warnings.append("Nachfrage nur teilweise berechnet (fehlt: " + ", ".join(missing) + ")")
    score = sum(parts[k] * float(weights.get(k, 0)) for k in parts) / total_w
    th = cfg["demand_thresholds"]
    basis = "sold" if ("sell_through" in parts or "days_to_sell" in parts) else "supply_only"
    if basis == "supply_only":
        # Nur das Angebot ist bekannt: wenig Konkurrenz heißt nicht, dass jemand kauft. Wert zur Mitte hin
        # dämpfen und höchstens "mittel" melden; viel Angebot mit Preissenkungen darf weiter "niedrig" ergeben.
        score = 0.5 + float(cfg.get("demand_supply_only_damping", 0.4)) * (score - 0.5)
        label = "mittel" if score >= th["mittel"] else "niedrig"
        note = "Nachfrage ohne Verkaufsdaten nur geschätzt (höchstens 'mittel')"
        if note not in warnings:
            warnings.append(note)
    else:
        label = "hoch" if score >= th["hoch"] else ("mittel" if score >= th["mittel"] else "niedrig")
    note = "Verweildauer willhaben grob (Auflösung 1–2 Wochen, gelöschte Anzeigen zählen als verkauft)"
    if median_days is not None and note not in warnings:
        warnings.append(note)
    return Demand(score=round(score, 3), label=label,
                  sell_through_90d=None if sell_through is None else round(sell_through, 3),
                  median_days_to_sell=None if median_days is None else round(median_days, 1),
                  active_listings=len(active), sold_90d=len(sold), basis=basis)
