"""Datenmodelle: Schnittstellenvertrag Kopf ↔ Preis-API (v1) und interne Objekte.

Erweiterung gegenüber v1 (abwärtskompatibel, nur zusätzliche Felder):
  result.price.total_expected / total_p25 / total_p75   Wert des ganzen Loses (Stückpreis × Menge bzw. Summe der Bestandteile)
  result.components                                     bei Bündeln: Bewertung je Bestandteil
  result.product.components                             bei Bündeln: erkannte Bestandteile
  result.by_source.<quelle>.n_sold                      davon verkaufte bzw. wahrscheinlich verkaufte Vergleiche
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Condition = Literal["neu", "wie_neu", "gebraucht_gut", "gebraucht", "defekt", "unbekannt"]
CONDITIONS = ("neu", "wie_neu", "gebraucht_gut", "gebraucht", "defekt", "unbekannt")
SOURCES = ("willhaben", "ebay_sold", "ebay_active")
STATUSES = ("queued", "running", "done", "insufficient_data", "failed")


# --------------------------------------------------------------------------- #
# Anfrage
# --------------------------------------------------------------------------- #
class Location(BaseModel):
    postcode: Optional[str] = None
    country: Optional[str] = None


class Item(BaseModel):
    model_config = ConfigDict(extra="ignore")
    source: str = "aurena"
    source_id: str
    url: Optional[str] = None
    title: str = Field(min_length=1, max_length=1000)
    description: Optional[str] = None
    category_path: list[str] = Field(default_factory=list)
    quantity: Optional[int] = Field(default=None, ge=1)
    condition_text: Optional[str] = None
    image_urls: list[str] = Field(default_factory=list)
    location: Optional[Location] = None


class Options(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sources: list[str] = Field(default_factory=lambda: list(SOURCES))
    max_data_age_hours: Optional[float] = None


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    external_id: str = Field(min_length=1, max_length=300)
    mode: Literal["quick", "full"] = "full"
    priority: int = Field(default=5, ge=1, le=9)
    deadline: Optional[str] = None           # ISO-8601 mit Zeitzone (Auktionsende)
    callback_url: Optional[str] = None
    item: Item
    options: Options = Field(default_factory=Options)


# --------------------------------------------------------------------------- #
# Ergebnis
# --------------------------------------------------------------------------- #
class Component(BaseModel):
    name: str
    brand: Optional[str] = None
    model: Optional[str] = None
    quantity: int = 1


class Product(BaseModel):
    brand: Optional[str] = None
    model: Optional[str] = None
    variant: Optional[str] = None
    ean: Optional[str] = None
    condition: Condition = "unbekannt"
    quantity: int = 1
    is_bundle: bool = False
    identification_confidence: float = 0.0
    components: list[Component] = Field(default_factory=list)


class Price(BaseModel):
    currency: str = "EUR"
    expected: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    basis: Literal["sold", "asking", "mixed", "none"] = "none"
    per_unit: bool = True
    total_expected: Optional[float] = None
    total_p25: Optional[float] = None
    total_p75: Optional[float] = None


class SourceStats(BaseModel):
    n: int = 0
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    kind: Literal["sold", "asking", "mixed"] = "asking"
    n_sold: int = 0


class Demand(BaseModel):
    score: Optional[float] = None
    label: Optional[Literal["hoch", "mittel", "niedrig"]] = None
    sell_through_90d: Optional[float] = None
    median_days_to_sell: Optional[float] = None
    active_listings: int = 0
    sold_90d: int = 0
    basis: Literal["sold", "supply_only", "none"] = "none"   # sold = mit Verkaufsdaten; supply_only = nur Angebot


class ComparableOut(BaseModel):
    source: str
    id: str
    url: Optional[str] = None
    title: Optional[str] = None
    price: Optional[float] = None
    condition: str = "unbekannt"
    sold: bool = False
    date: Optional[str] = None
    relevance: float = 0.0


class ComponentResult(BaseModel):
    component: Component
    price: Price
    n_relevant: int = 0
    confidence: float = 0.0


class Result(BaseModel):
    product: Product
    price: Price
    by_source: dict[str, SourceStats]
    demand: Demand
    confidence: float = 0.0
    comparables: list[ComparableOut] = Field(default_factory=list)
    components: list[ComponentResult] = Field(default_factory=list)
    reasoning: str = ""
    warnings: list[str] = Field(default_factory=list)
    data_as_of: Optional[str] = None
    model: Optional[str] = None
    duration_ms: int = 0


class EvaluationOut(BaseModel):
    id: str
    external_id: str
    status: str
    result: Optional[Result] = None
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# Intern
# --------------------------------------------------------------------------- #
@dataclass
class Comparable:
    """Ein Vergleichsangebot aus einer Quelle (vor und nach der Prüfung)."""
    source: str                      # willhaben | ebay_sold | ebay_active
    ref_id: str
    title: str
    price: float
    url: Optional[str] = None
    sold: bool = False               # verkauft bzw. "wahrscheinlich verkauft" (willhaben inaktiv)
    condition: str = "unbekannt"
    date: Optional[str] = None       # Verkaufs-/Inaktiv-Datum oder Einstelldatum
    shipping: Optional[float] = None
    days_listed: Optional[float] = None
    price_drops: int = 0
    is_active: bool = True
    query: Optional[str] = None
    round: int = 1
    seen_at: Optional[str] = None    # wann die Quelle das Angebot zuletzt gesehen hat (Datenalter)
    marketplace_id: Optional[int] = None
    # nach der Prüfung
    relevance: float = 0.0
    exclude_reason: Optional[str] = None
    broader_match: bool = False
    used: bool = False
    adjusted_price: Optional[float] = None
    weight: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.source}:{self.ref_id}"

    @property
    def price_kind(self) -> str:
        """Quelle für die Gewichtung: ebay_sold, willhaben_sold, willhaben, ebay_active."""
        if self.source == "willhaben":
            return "willhaben_sold" if self.sold else "willhaben"
        return self.source

    def out(self) -> ComparableOut:
        return ComparableOut(source=self.source, id=self.ref_id, url=self.url, title=self.title,
                             price=round(self.price, 2), condition=self.condition, sold=self.sold,
                             date=(self.date or "")[:10] or None, relevance=round(self.relevance, 2))


@dataclass
class SearchFilters:
    marketplace_ids: list[int] = field(default_factory=list)
    price_min: Optional[float] = None
    price_max: Optional[float] = None
