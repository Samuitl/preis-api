#!/usr/bin/env python3
"""preis.py – Befehle der Preis-API.

  python preis.py api                        HTTP-API starten (Standard im Container "api")
  python preis.py worker                     Warteschlange abarbeiten (Standard im Container "worker")
  python preis.py init-db                    Tabellen in der Datenbank "preis" anlegen
  python preis.py evaluate --title "…"       Bewertung direkt, ohne Kopf (--mode quick|full, --json)
  python preis.py explain <id|external_id>   Vergleiche (genutzt/verworfen mit Grund), LLM-Aufrufe, Rechenweg
  python preis.py status                     Warteschlange, Callbacks, LLM-Zustand
  python preis.py llm-test                   Erreichbarkeit und Antwortzeit des LLM
  python preis.py llm-bench lose.jsonl       Schritt A mit echten Losen testen (Erkennung, JSON-Gültigkeit, Dauer)
  python preis.py probe-condition            Feldnamen für den Zustand in willhaben ad_details finden
  python preis.py category-map list|set|delete   Aurena-Kategorie -> willhaben-Marktplätze
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from collections import Counter, defaultdict

from preis_api.config import load_config
from preis_api.llm import LLMInvalid, LLMUnavailable, make_steps
from preis_api.models import EvaluationRequest
from preis_api.pipeline import Pipeline, run_and_store
from preis_api.service import evaluation_out
from preis_api.sources.willhaben import WillhabenSource
from preis_api.store import Store

log = logging.getLogger("preis")


def setup_logging(cfg: dict, verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else getattr(logging, str(cfg["log_level"]).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", force=True)


def cmd_api(cfg: dict) -> int:
    import uvicorn
    from preis_api.app import create_app
    uvicorn.run(create_app(cfg), host=cfg["api_host"], port=int(cfg["api_port"]), log_level="info",
                access_log=False)
    return 0


def cmd_worker(cfg: dict) -> int:
    from preis_api.worker import Worker, install_signal_handlers
    install_signal_handlers()
    Worker(cfg).run_forever()
    return 0


def cmd_evaluate(cfg: dict, a: argparse.Namespace) -> int:
    store = Store(cfg)
    steps = make_steps(cfg, store.log_llm_call)
    pipe = Pipeline(cfg, store, {"willhaben": WillhabenSource(cfg)}, steps)
    req = EvaluationRequest.model_validate({
        "external_id": f"cli:{uuid.uuid4()}", "mode": a.mode,
        "item": {"source": "cli", "source_id": "cli", "title": a.title, "description": a.description,
                 "category_path": [c.strip() for c in (a.category or "").split(">") if c.strip()],
                 "quantity": a.quantity, "condition_text": a.condition}})
    ev, _ = store.create(req.model_dump(mode="json"))
    store.mark_running(ev["id"])
    try:
        out = run_and_store(pipe, store, ev)
    except LLMUnavailable as e:
        store.finish(ev["id"], "failed", None, str(e))
        print(f"LLM nicht erreichbar: {e}")
        return 1
    store.finish(ev["id"], out.status, out.result.model_dump(mode="json"), None, out.retry_used)
    body = evaluation_out(store.get(ev["id"]))
    if a.json:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0
    r = body["result"]
    p = r["price"]
    print(f"id: {body['id']}  Status: {body['status']}  Dauer: {r['duration_ms']} ms  Modell: {r['model']}")
    print(f"Produkt: {r['product']['brand'] or '-'} {r['product']['model'] or '-'} {r['product']['variant'] or ''} "
          f"| Zustand {r['product']['condition']} | Bündel {r['product']['is_bundle']}")
    print(f"Preis: {p['expected']} € (P25 {p['p25']} – P75 {p['p75']}), Basis {p['basis']}, gesamt {p['total_expected']} €")
    d = r["demand"]
    print(f"Nachfrage: {d['label']} ({d['score']}), aktiv {d['active_listings']}, verkauft 90T {d['sold_90d']}, "
          f"Median Tage {d['median_days_to_sell']}")
    print(f"Sicherheit: {r['confidence']}  Warnungen: {'; '.join(r['warnings']) or '-'}")
    print(f"Begründung: {r['reasoning']}")
    for c in r["comparables"]:
        print(f"  {c['relevance']:.2f}  {c['price']:>8.2f} €  {'verk.' if c['sold'] else 'Angeb'}  {c['title'][:70]}")
    print(f"\nDetails: python preis.py explain {body['id']}")
    return 0


def cmd_explain(cfg: dict, ref: str) -> int:
    store = Store(cfg)
    ev = store.get(ref) or store.get_by_external(ref)
    if not ev:
        print("Unbekannte id/external_id")
        return 1
    print(f"Auftrag {ev['id']}  external_id {ev['external_id']}  Modus {ev['mode']}  Status {ev['status']}  "
          f"Versuche {ev['attempts']}  Zusatzrunde {'ja' if ev['retry_round_used'] else 'nein'}")
    print(f"Titel: {ev['request']['item']['title']}")
    print(f"Callback: {ev.get('callback_status') or '-'} ({ev.get('callback_attempts')} Versuche) {ev.get('callback_error') or ''}")
    if ev.get("error"):
        print(f"Fehler: {ev['error']}")
    r = ev.get("result") or {}
    if r:
        p = r["price"]
        print(f"Ergebnis: {p.get('expected')} € ({p.get('p25')}–{p.get('p75')}), Basis {p.get('basis')}, "
              f"Sicherheit {r.get('confidence')}, Nachfrage {r['demand'].get('label')}")
        print(f"Warnungen: {'; '.join(r.get('warnings') or []) or '-'}")
    comps = store.comparables_of(ev["id"])
    print(f"\nVergleiche ({len(comps)}):  genutzt = *   Spalten: Bestandteil Runde Relevanz Preis→angepasst Gewicht Zustand Grund")
    for c in comps:
        adj = f"{c['adjusted_price']:.0f}" if c["adjusted_price"] is not None else "-"
        print(f" {'*' if c['used'] else ' '} {c['component']} R{c['round']} {c['relevance'] or 0:.2f} "
              f"{c['price']:>8.0f}→{adj:>6} w{(c['weight'] or 0):.2f} {'verk ' if c['sold'] else 'angeb'} "
              f"{(c['condition'] or '-'):<13} {(c['exclude_reason'] or ''):<26} {c['title'][:60]}  [{c['source']}:{c['ref_id']}]")
    calls = store.llm_calls_of(ev["id"])
    if calls:
        print("\nLLM-Aufrufe:")
        for c in calls:
            print(f"  {c['step']:<3} {'ok ' if c['ok'] else 'FEH'} {c['duration_ms']:>6} ms  in {c['input_tokens']} "
                  f"out {c['output_tokens']}  {c['error'] or ''}")
    return 0


def cmd_status(cfg: dict) -> int:
    store = Store(cfg)
    rows = store.queue_stats()
    print("Aufträge:" if rows else "Keine Aufträge.")
    for r in rows:
        print(f"  {r['mode']:<6} {r['status']:<18} {r['n']:>6}")
    for r in store.query("SELECT callback_status, COUNT(*) AS n FROM evaluations WHERE callback_status IS NOT NULL "
                         "GROUP BY callback_status"):
        print(f"  Callback {r['callback_status']:<10} {r['n']:>6}")
    val, at = store.get_state("llm")
    print(f"LLM: {val} (Stand {at})")
    rows = store.query("SELECT step, COUNT(*) AS n, SUM(ok) AS ok, AVG(duration_ms) AS ms FROM llm_calls "
                       "GROUP BY step ORDER BY step")
    for r in rows:
        print(f"  Schritt {r['step']:<3} {r['n']:>5} Aufrufe, {r['ok']} gültig, Ø {float(r['ms'] or 0):.0f} ms")
    return 0


def cmd_llm_test(cfg: dict) -> int:
    steps = make_steps(cfg)
    names = getattr(getattr(steps, "client", None), "header_names", [])
    print(f"Zusätzliche Header: {', '.join(names) if names else 'keine'} (Werte werden nie angezeigt)")
    ok, info = steps.healthy()
    print(f"LLM ({cfg['llm_api']}, {cfg['llm_base_url']}, Modell {cfg['llm_model']}): {'OK' if ok else 'NICHT OK'} – {info}")
    if not ok:
        return 1
    t0 = time.monotonic()
    try:
        a = steps.identify({"title": "Makita DHR243 Akku-Bohrhammer 18V mit 2 Akkus und Koffer",
                            "category_path": ["Werkzeug"], "condition_text": "gebraucht, funktionsfähig"})
    except (LLMInvalid, LLMUnavailable) as e:
        print(f"Testanfrage fehlgeschlagen: {e}")
        return 1
    print(f"Testanfrage Schritt A: {time.monotonic() - t0:.1f} s")
    print(json.dumps(a.model_dump(), ensure_ascii=False, indent=2))
    return 0


def cmd_llm_bench(cfg: dict, path: str) -> int:
    """Jede Zeile: {"title": …, "description": …, "category_path": […], "expect": {"brand": …, "model": …}}"""
    steps = make_steps(cfg)
    n = valid = brand_ok = model_ok = 0
    total_s = 0.0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            n += 1
            t0 = time.monotonic()
            try:
                a = steps.identify(item)
                valid += 1
            except (LLMInvalid, LLMUnavailable) as e:
                print(f"[{n}] FEHLER {e}  – {item['title'][:60]}")
                continue
            finally:
                total_s += time.monotonic() - t0
            exp = item.get("expect") or {}
            b = (a.brand or "").lower() == str(exp.get("brand", "")).lower() if "brand" in exp else None
            m = str(exp.get("model", "")).lower().replace(" ", "") in (a.model or "").lower().replace(" ", "") \
                if "model" in exp else None
            brand_ok += bool(b)
            model_ok += bool(m)
            print(f"[{n}] {a.brand} | {a.model} | {a.variant} | Bündel {a.is_bundle} | {a.identification_confidence:.2f} "
                  f"| Marke {'✓' if b else ('–' if b is None else '✗')} Modell {'✓' if m else ('–' if m is None else '✗')}"
                  f" | {a.search_queries}")
    if n:
        print(f"\n{n} Lose: JSON gültig {valid}/{n}, Marke richtig {brand_ok}, Modell richtig {model_ok}, "
              f"Ø {total_s / n:.1f} s je Los (Modell {steps.model_name})")
    return 0


def cmd_probe_condition(cfg: dict, limit: int) -> int:
    """Durchsucht gespeicherte willhaben-Detailantworten nach Feldern, die nach Zustand aussehen."""
    src = WillhabenSource(cfg)
    samples = src.sample_details(limit)
    if not samples:
        print("Keine Einträge in ad_details. Zuerst einige Detail-Abrufe anlegen, z. B.:\n"
              "  docker compose run --rm head python head.py enqueue --kind detail --marketplace <ID> --limit 20 --priority 1")
        return 1
    keys: Counter = Counter()
    values: dict[str, Counter] = defaultdict(Counter)

    def walk(obj, path=""):
        if isinstance(obj, dict):
            if "name" in obj and "values" in obj and isinstance(obj.get("values"), list):
                nm = str(obj["name"])
                keys[f"attribute:{nm}"] += 1
                if obj["values"]:
                    values[f"attribute:{nm}"][str(obj["values"][0])[:40]] += 1
            for k, v in obj.items():
                p = f"{path}.{k}" if path else k
                if not isinstance(v, (dict, list)):
                    keys[p] += 1
                    values[p][str(v)[:40]] += 1
                walk(v, p)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, path)

    for s in samples:
        walk(s)
    hints = ("zustand", "condition", "state", "used", "neu", "gebraucht")
    print(f"{len(samples)} Detailantworten untersucht.\n\nKandidaten für den Zustand:")
    found = False
    for k, n in keys.most_common():
        vals = values[k]
        if any(h in k.lower() for h in hints) or any(any(h in v.lower() for h in ("neu", "gebraucht", "defekt"))
                                                      for v in list(vals)[:10]):
            found = True
            print(f"  {k}  ({n}×)  Werte: {', '.join(f'{v} ({c})' for v, c in vals.most_common(6))}")
    if not found:
        print("  (nichts Eindeutiges gefunden – häufigste Felder:)")
        for k, n in keys.most_common(40):
            print(f"  {k} ({n}×)")
    print('\nIn config.json eintragen, z. B.:\n  "wh_condition_fields": ["CONDITION"],\n'
          '  "wh_condition_values": {"Neu": "neu", "Gebraucht": "gebraucht", "Defekt": "defekt"}\n'
          "Bei 'attribute:NAME' nur NAME eintragen; verschachtelte Felder als Pfad mit Punkten (a.b.c).")
    return 0


def cmd_category_map(cfg: dict, a: argparse.Namespace) -> int:
    store = Store(cfg)
    if a.action == "list":
        rows = store.categories()
        for r in rows:
            print(f"  {'✓' if r['confirmed'] else '?'} {r['category_path']} -> {r['marketplace_ids']} ({r['source']})")
        if not rows:
            print("Keine Zuordnungen. Beispiel: python preis.py category-map set \"Werkzeug > Elektrowerkzeug\" 2771,2772")
        return 0
    if not a.path:
        print("Kategoriepfad fehlt")
        return 1
    path = " > ".join(p.strip() for p in a.path.split(">"))
    if a.action == "delete":
        store.execute("DELETE FROM category_map WHERE category_path = ?", (path,))
        print(f"gelöscht: {path}")
        return 0
    ids = [int(x) for x in (a.ids or "").split(",") if x.strip()]
    if not ids:
        print("Marktplatz-IDs fehlen (Komma-getrennt; Liste: willhaben_scraper.py list)")
        return 1
    store.set_category(path, ids, confirmed=not a.unconfirmed, source="manuell")
    print(f"gespeichert: {path} -> {ids}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Preis-API des Aurena-Bots")
    p.add_argument("--config")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("api")
    sub.add_parser("worker")
    sub.add_parser("init-db")
    e = sub.add_parser("evaluate")
    e.add_argument("--title", required=True)
    e.add_argument("--description")
    e.add_argument("--category", help='z. B. "Werkzeug > Elektrowerkzeug"')
    e.add_argument("--condition", help="Zustandstext wie bei Aurena")
    e.add_argument("--quantity", type=int)
    e.add_argument("--mode", choices=["quick", "full"], default="full")
    e.add_argument("--json", action="store_true")
    x = sub.add_parser("explain")
    x.add_argument("ref")
    sub.add_parser("status")
    sub.add_parser("llm-test")
    b = sub.add_parser("llm-bench")
    b.add_argument("file")
    pc = sub.add_parser("probe-condition")
    pc.add_argument("--limit", type=int, default=200)
    c = sub.add_parser("category-map")
    c.add_argument("action", choices=["list", "set", "delete"])
    c.add_argument("path", nargs="?")
    c.add_argument("ids", nargs="?")
    c.add_argument("--unconfirmed", action="store_true")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    setup_logging(cfg, a.verbose)
    cmd = a.command
    if cmd == "api":
        return cmd_api(cfg)
    if cmd == "worker":
        return cmd_worker(cfg)
    if cmd == "init-db":
        Store(cfg).close()
        print("Tabellen angelegt bzw. vorhanden.")
        return 0
    if cmd == "evaluate":
        return cmd_evaluate(cfg, a)
    if cmd == "explain":
        return cmd_explain(cfg, a.ref)
    if cmd == "status":
        return cmd_status(cfg)
    if cmd == "llm-test":
        return cmd_llm_test(cfg)
    if cmd == "llm-bench":
        return cmd_llm_bench(cfg, a.file)
    if cmd == "probe-condition":
        return cmd_probe_condition(cfg, a.limit)
    if cmd == "category-map":
        return cmd_category_map(cfg, a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
