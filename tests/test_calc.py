"""pricing, demand, confidence, text."""
import pytest

from preis_api.confidence import compute_confidence
from preis_api.demand import compute_demand
from preis_api.models import Comparable, Price
from preis_api.pricing import combine_components, compute_price, iqr_bounds, quantile, weighted_quantile
from preis_api.text import build_query, condition_from_text, has_excluded, query_variants, similarity


def comp(price, sold=False, rel=1.0, cond="unbekannt", src="willhaben", **kw):
    return Comparable(source=src, ref_id=str(id(object())) + str(price), title="x", price=price, sold=sold,
                      relevance=rel, condition=cond, **kw)


# ---- Statistik ------------------------------------------------------------ #
def test_weighted_quantile_equal_weights():
    vals = [10, 20, 30, 40, 50]
    assert weighted_quantile(vals, [1] * 5, 0.5) == pytest.approx(quantile(vals, 0.5))
    assert 10 < weighted_quantile(vals, [1] * 5, 0.25) < 30
    assert weighted_quantile(vals, [1] * 5, 0) == 10 and weighted_quantile(vals, [1] * 5, 1) == 50


def test_weighted_quantile_pulls_towards_heavy_values():
    assert weighted_quantile([100, 200], [3, 1], 0.5) < 150
    assert weighted_quantile([100, 200], [1, 3], 0.5) > 150
    assert weighted_quantile([42], [1], 0.5) == 42


def test_iqr_bounds():
    lo, hi = iqr_bounds([10, 11, 12, 13, 100])
    assert hi < 100 and lo < 10


# ---- Preis ---------------------------------------------------------------- #
def test_price_sold_only_basis_and_values(cfg):
    comps = [comp(p, sold=True, cond="gebraucht") for p in (100, 110, 120, 130, 140)]
    out = compute_price(comps, cfg, "gebraucht")
    assert out.price.basis == "sold"
    assert out.price.expected == pytest.approx(120)
    assert 100 < out.price.p25 < 120 < out.price.p75 < 140
    assert out.n_relevant == 5 and out.sold_share == 1.0


def test_asking_prices_are_discounted(cfg):
    comps = [comp(p) for p in (100, 100, 100)]
    out = compute_price(comps, cfg, "unbekannt")
    assert out.price.basis == "asking"
    assert out.price.expected == pytest.approx(100 * cfg["asking_to_sold_factor_default"])


def test_asking_factor_per_category(cfg):
    cfg["asking_to_sold_factor"] = {"Werkzeug": 0.5}
    out = compute_price([comp(100)], cfg, "unbekannt", ["Werkzeug", "Akku"])
    assert out.price.expected == pytest.approx(50)


def test_condition_adjustment(cfg):
    # Vergleich "neu" 200 €, Los "gebraucht": 200 × 0,7 / 1,0
    out = compute_price([comp(200, sold=True, cond="neu")], cfg, "gebraucht")
    assert out.price.expected == pytest.approx(140)


def test_irrelevant_and_defect_excluded(cfg):
    comps = [comp(100, sold=True), comp(50, sold=True, rel=0.3), comp(30, sold=True, cond="defekt")]
    out = compute_price(comps, cfg, "gebraucht")
    assert out.n_relevant == 1
    assert comps[2].exclude_reason.startswith("defekt")


def test_outlier_removed(cfg):
    comps = [comp(p, sold=True) for p in (100, 105, 110, 115, 900)]
    out = compute_price(comps, cfg, "unbekannt")
    assert comps[-1].exclude_reason == "Ausreißer (IQR)" and not comps[-1].used
    assert out.price.p75 < 200


def test_broader_matches_weigh_less(cfg):
    a = [comp(100, sold=True), comp(200, sold=True, broader_match=True)]
    out = compute_price(a, cfg, "unbekannt")
    assert out.price.expected < 150
    assert out.broader_share == pytest.approx(1 / 3)


def test_quantity_total(cfg):
    out = compute_price([comp(100, sold=True)], cfg, "unbekannt", quantity=3)
    assert out.price.total_expected == pytest.approx(300) and out.price.per_unit


def test_shipping_added(cfg):
    out = compute_price([comp(100, sold=True, src="ebay_sold", shipping=5.0)], cfg, "unbekannt")
    assert out.price.expected == pytest.approx(105)


def test_combine_components():
    p = combine_components([(1, Price(expected=100, p25=90, p75=110, basis="sold")),
                            (2, Price(expected=50, p25=40, p75=60, basis="mixed"))])
    assert p.expected == 200 and p.p25 == 170 and p.p75 == 230 and not p.per_unit and p.basis == "mixed"


def test_no_comparables(cfg):
    out = compute_price([], cfg, "unbekannt")
    assert out.price.expected is None and out.price.basis == "none"


# ---- Nachfrage ------------------------------------------------------------ #
def test_demand_high_when_most_sold_fast(cfg):
    comps = [comp(100, sold=True, days_listed=5, date="2026-11-20") for _ in range(8)] + [comp(100) for _ in range(2)]
    for c in comps:
        c.date = None
    d = compute_demand(comps, cfg)
    assert d.sell_through_90d == pytest.approx(0.8)
    assert d.label == "hoch" and d.sold_90d == 8 and d.active_listings == 2 and d.basis == "sold"


def test_demand_low_with_many_offers_and_price_drops(cfg):
    comps = [comp(100, price_drops=1) for _ in range(60)]
    w = []
    d = compute_demand(comps, cfg, w)
    assert d.label == "niedrig"
    assert any("teilweise" in x for x in w)


def test_demand_no_data(cfg):
    w = []
    d = compute_demand([], cfg, w)
    assert d.score is None and "Nachfrage: keine Daten" in w


# ---- Sicherheit ----------------------------------------------------------- #
def test_confidence_grows_with_n_and_caps_quick(cfg):
    a = compute_confidence(cfg, 0.9, 3, 1.0, 1.2, 2)
    b = compute_confidence(cfg, 0.9, 20, 1.0, 1.2, 2)
    assert 0 < a < b <= 1
    assert compute_confidence(cfg, 1.0, 50, 1.0, 1.0, 1, quick=True) <= cfg["quick_confidence_cap"]
    assert compute_confidence(cfg, 0.9, 0, 1.0, 1.0, 1) == 0.0


def test_confidence_penalises_spread_age_asking(cfg):
    base = compute_confidence(cfg, 0.9, 10, 1.0, 1.2, 2)
    assert compute_confidence(cfg, 0.9, 10, 1.0, 3.0, 2) < base
    assert compute_confidence(cfg, 0.9, 10, 1.0, 1.2, 500) < base
    assert compute_confidence(cfg, 0.9, 10, 0.0, 1.2, 2) < base
    assert compute_confidence(cfg, 0.9, 10, 1.0, 1.2, 2, broader_share=1.0) < base


# ---- Text ----------------------------------------------------------------- #
def test_build_query_removes_noise():
    q = build_query("Los 17: Makita DHR243 Akku-Bohrhammer inkl. 2 Akkus, gebraucht")
    assert "dhr243" in q.split() and "makita" in q.split()
    assert not {"los", "17", "2", "gebraucht", "inkl"} & set(q.split())
    assert build_query("Apple iPhone 13 128 GB") == "apple iphone 13 128gb"


def test_units_are_not_model_numbers():
    from preis_api.text import is_model_token, search_terms
    assert not is_model_token("128gb") and not is_model_token("18v") and not is_model_token("5g")
    assert is_model_token("dhr243") and is_model_token("ps5") and is_model_token("s23")
    assert search_terms("apple iphone 13 128gb") == ([], ["apple", "iphone", "13"])


@pytest.mark.parametrize("title,ok", [
    ("Apple iPhone 13 - 128 GB - Mitternacht", True),
    ("iPhone 13 128GB Rot, sehr guter Zustand", True),
    ("Apple iPhone 13 Pro 128GB grün", False),       # andere Variante
    ("iPhone 13 Mini 128 GB", False),
    ("Apple iPhone 14 128GB", False),                # andere Zahl
    ("iPhone 13 64GB", False),                       # anderer Speicher
    ("Samsung Galaxy S26 FE 128GB", False),
    ("SanDisk 128GB microSDXC Karte", False),
    ("APPLE IPHONE 13 Pro.Batterie 100% . Neuwertig. 128GB", False),   # "Pro" hinter einem Punkt
    ("Apple iPhone 14Pro / 128 GB", False),
    ("NEU Apple AirTag für iPhone 13 14 15 16", False),                # Zubehör "für …"
    ("Spigen Schutzglas für Apple iPhone 13 128GB", False),
    ("Apple iPhone 13 128GB - Frei für alle Netze", True),             # "für" erst nach der Kennung
])
def test_similarity_iphone(title, ok):
    assert (similarity("apple iphone 13 128gb", title) >= 0.7) is ok


def test_similarity_requires_model_number():
    assert similarity("makita dhr243", "Makita DHR 243 Bohrhammer") == pytest.approx(1.0)
    assert similarity("makita dhr243", "Makita DHR264 Bohrhammer") <= 0.3


def test_query_variants():
    assert "dhr 243" in query_variants("dhr243") and "dhr-243" in query_variants("dhr243")


@pytest.mark.parametrize("text,cond", [
    ("Neu und OVP", "neu"), ("wie neu, kaum benutzt", "wie_neu"), ("defekt, für Bastler", "defekt"),
    ("gebraucht, funktionsfähig", "gebraucht_gut"), ("starke Gebrauchsspuren", "gebraucht"), ("", "unbekannt")])
def test_condition_from_text(text, cond):
    assert condition_from_text(text) == cond


def test_has_excluded_accepts_accessories_as_extras():
    assert has_excluded("Apple iPhone 13 Silikon Case - Midnight", ["case"]) == "case"
    assert has_excluded("Apple iPhone 13 Pro Max (128 GB) mit der Hülle", ["hülle"]) is None
    assert has_excluded("iPhone 13 - Top Zustand inkl. Panzerglas & Ladekabel", ["ladekabel"]) is None
    assert has_excluded("iPhone 13 mini - Top-Zustand, neue Folie", ["folie"]) is None


def test_has_excluded_ignores_words_of_lot():
    assert has_excluded("Hülle für iPhone 13", ["hülle"]) == "hülle"
    assert has_excluded("Hülle für iPhone 13", ["hülle"], lot_text="iPhone 13 mit Hülle") is None


def test_demand_without_sold_history(cfg):
    w = []
    d = compute_demand([comp(100) for _ in range(19)], cfg, w, sold_history=False)
    assert d.sell_through_90d is None and d.basis == "supply_only"
    assert d.label == "mittel" and 0.5 <= d.score < 0.65          # nicht "hoch", nur weil wenig Angebot da ist
    w2 = []
    d2 = compute_demand([comp(100, price_drops=1) for _ in range(80)], cfg, w2, sold_history=False)
    assert d2.label == "niedrig"                                  # viel Angebot mit Preissenkungen bleibt niedrig
    assert any("noch keine Verkaufsdaten" in x for x in w)


@pytest.mark.parametrize("title,ok", [
    ("MAKITA DHR243Z AKKU-BOHRHAMMER", True),
    ("Makita Bohrhammer DHR243", True),
    ("Makita Akku Bohrhammer Dhr243z ( DX07 Absaugung)", True),
    ("Makita DHR 243 Hammer", True),
    ("18V Makita Akku-Bohrhammer LXT DHR243 18 V SDS-PLUS", True),
    ("Schlagbohrhammer DHR243 18V", True),                   # ohne Marke, Modellnummer eindeutig
    ("Griffstück für Makita DHR 243 Akkuschlagbohrmaschine", False),
    ("Makita DHR264 Akku-Bohrhammer", False),                # anderes Modell
    ("Makita Akku-Bohrhammer 18V", False),                   # Modellnummer fehlt
])
def test_similarity_makita(title, ok):
    assert (similarity(build_query("Makita DHR243 Akku-Bohrhammer"), title) >= 0.7) is ok


@pytest.mark.parametrize("lot,title,ok", [
    ("Canon EOS 80D Gehäuse", "Canon EOS 80D Body", True),
    ("Canon EOS 80D Gehäuse", "Canon EOS 80D Gehäuse ohne Objektiv", True),
    ("Canon EOS 80D Gehäuse", "Canon EOS 80D mit 18-135mm Objektiv", False),   # Set statt Gehäuse
    ("Canon EOS 80D Gehäuse", "Canon EOS 800D Body", False),
    ("Canon EOS 80D Gehäuse", "Werkzeugrucksack 1680D PROMAT", False),          # Wortgrenzen
    ("Canon EOS 80D Gehäuse", "Typenschein Mercedes Benz 180 D", False),
    ("Canon EOS 80D Gehäuse", "Halter Kotflügel Cagiva Elephant 900 80D074833", False),
    ("Fujifilm X-T3 Body", "Fujifilm XT3 Gehäuse", True),
    ("Fujifilm X-T3 Body", "Fuji X-T3 silber", True),                           # Markenvariante
    ("Fujifilm X-T3 Body", "Fujifilm X-T30 Body", False),
    ("Fujifilm X-T3 Body", "Yamaha XT 350 Kupplungsdeckel", False),
    ("Fujifilm X-T3 Body", "Sony HT-XT3 Soundbase", False),                     # kurze Nummer ohne Marke
    ("Fujifilm X-T3 Body", "Fujifilm XT-3 Gehäuse mit Zoom Objektiv Fujinon 50-230 mm", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony Alpha 6000 inkl. 16-50 mm Kit", True),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony a6000 + 16-50mm", True),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony Alpha 6400 16-50mm", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony A6000 Body", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Forstmulcher 1650mm Eigenkonstruktion", False),
    ("Canon EF 50mm f/1.8 STM Objektiv", "Canon EF 50mm 1:1.8 STM", True),
    ("Canon EF 50mm f/1.8 STM Objektiv", "Canon EF 50mm f1.8 STM", True),
    ("Canon EF 50mm f/1.8 STM Objektiv", "Canon EF 50mm 1.4 USM", False),
    ("Canon EF 50mm f/1.8 STM Objektiv", "Canon EF-S 18-55mm STM", False),
    # Runde 2 mit echten Daten (29.11.)
    ("Fujifilm X-T3 Body", "Fujifilm Batteriegriff VG-XT3", False),            # Zubehör-Modellnummer
    ("Fujifilm X-T3 Body", "LB-XT3 vertikale Schnellwechselplatte", False),
    ("Fujifilm X-T3 Body", "Fujifilm X-T3 Set inkl Objektiven & Zubehör", False),
    ("Fujifilm X-T3 Body", "SEHR GUTER ZUSTAND | FUJIFILM XT-3 |", True),
    ("Canon EOS 80D Gehäuse", "CANON EOS 80D mit 5 Objektiven und Tasche", False),
    ("Canon EOS 80D Gehäuse", "Canon eos 80D Set", False),
    ("Canon EOS 80D Gehäuse", "Canon EOS 80D - Komplettpaket", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony Alpha 6000 (a6000) mit 2 Objektiven, Fotobuch und Tasche", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony Alpha 6000 Kit mit 16-50mm und 55-210mm Objektiv", False),
    ("Sony Alpha 6000 mit 16-50mm Objektiv", "Sony Alpha 6000 + 16-50 mm OSS - nur 2.000 Auslösungen", True),
    ("Canon EF 50mm f/1.8 STM Objektiv", "Canon STM Objektive: EF 50mm f/1.8 & EF-S 24mm", False),
])
def test_similarity_cameras(lot, title, ok):
    assert (similarity(build_query(lot), title) >= 0.7) is ok


def test_search_terms_cameras():
    from preis_api.text import search_terms
    assert search_terms(build_query("Canon EOS 80D Gehäuse")) == (["80d"], ["canon"])
    assert search_terms(build_query("Sony Alpha 6000 mit 16-50mm Objektiv")) == ([], ["sony", "alpha", "6000"])
    assert search_terms(build_query("Canon EF 50mm f/1.8 STM Objektiv")) == ([], ["canon", "ef", "stm"])
    assert search_terms(build_query("Makita DHR243 Akku-Bohrhammer")) == (["dhr243"], [])


@pytest.mark.parametrize("title,part", [
    ("Batteriegriff Canon EOS 70D/80D", "griff"),
    ("Fujifilm X-T3 Das Handbuch zur Kamera", "handbuch"),
    ("Camera Cage Fujifilm XT-3 Small Rig", "cage"),
    ("Gegenlichtblende ET-63 für CANON EF-S 55-250mm", "blende"),
    ("Canon EF 50mm f/1.8 STM - Top Zustand - inkl. Streulichtblende", None),   # Beigabe
    ("Sony Alpha 6000 (a6000) mit 2 Objektiven, Fotobuch und Tasche", None),
    ("Fujifilm X-T3 Body", None),
])
def test_accessory_parts(title, part):
    from preis_api.text import has_accessory_part
    assert has_accessory_part(title) == part
