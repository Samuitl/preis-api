"""Konfiguration.

Vorrang: Standardwerte (DEFAULT_CONFIG) < config.json < Umgebungsvariable PREIS_<SCHLÜSSEL> < Kommandozeile.
Geheimnisse (Passwörter, Token) stehen nie in der config.json, sondern in Dateien (Docker-Secrets),
deren Pfad über die Schlüssel *_file angegeben wird.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG: dict[str, Any] = {
    # --- API ---
    "api_host": "0.0.0.0",
    "api_port": 8000,
    "api_token_file": None,            # Bearer-Token für den Kopf (Docker-Secret)
    "api_token": None,                 # nur für Tests; im Betrieb api_token_file verwenden
    "callback_secret_file": None,      # gemeinsames Secret für X-Signature (HMAC-SHA256)
    "callback_secret": None,
    "callback_max_attempts": 5,
    "callback_timeout_s": 10,
    "callback_base_wait_s": 10,        # 10, 20, 40, 80 … Sekunden zwischen Wiederholungen
    "quick_sync": True,                # quick direkt in der POST-Anfrage berechnen (Antwort 200 mit Ergebnis)
    "fresh_result_hours": 6,           # gleiche external_id + Ergebnis jünger als das -> 200 mit Ergebnis
    # --- eigene Datenbank "preis" ---
    "db_backend": "sqlite",            # sqlite | postgres
    "db_path": "preis.db",
    "db_host": "db",
    "db_port": 5432,
    "db_name": "preis",
    "db_user": "preis_app",
    "db_password_file": None,
    # --- willhaben-Datenbank (nur lesen + enrichment_tasks) ---
    "wh_db_backend": "sqlite",
    "wh_db_path": "willhaben.db",
    "wh_db_host": "db",
    "wh_db_port": 5432,
    "wh_db_name": "willhaben",
    "wh_db_user": "willhaben_api",
    "wh_db_password_file": None,
    "wh_statement_timeout_ms": 8000,   # Schutz gegen langsame Suchen auf der großen Tabelle
    "wh_inactive_max_days": 120,       # inaktive Anzeigen (= wahrscheinlich verkauft) höchstens so alt
    "wh_enqueue_details": True,        # für die besten Vergleiche Detail-Abrufe beim willhaben-head bestellen
    "wh_enqueue_details_max": 10,
    "wh_condition_fields": [],         # Feldnamen in ad_details.data für den Zustand (mit "preis.py probe-condition" finden)
    "wh_condition_values": {},         # Wert -> Zustandsstufe, z. B. {"Neu": "neu", "Gebraucht": "gebraucht"}
    # --- LLM ---
    "llm_api": "fake",                 # fake | ollama | openai
    "llm_base_url": "http://10.8.0.2:11434",   # ollama: ohne /v1; openai-kompatibel: mit /v1
    "llm_model": "OFFEN",
    "llm_timeout_s": 180,
    "llm_max_concurrency": 1,
    # Optionale Anmeldung am Reverse-Proxy (z. B. Pangolin) – leer lassen, wenn der LLM-Server direkt erreichbar ist
    "llm_extra_headers": {},           # feste Header; Werte "file:/run/secrets/x" werden aus der Datei gelesen
    "llm_headers_file": None,          # Secret-Datei mit Zeilen "Name: Wert" (leer/fehlend = keine Header)
    "llm_verify_tls": True,            # false = Zertifikat nicht prüfen (nur zum Testen), oder Pfad zu einer CA-Datei
    "llm_trust_env": False,            # true = HTTP(S)_PROXY-Umgebungsvariablen für LLM-Anfragen verwenden
    "llm_num_ctx": 8192,
    "llm_max_prompt_tokens": 6000,
    "llm_temperature": 0.0,
    "llm_response_format": "json_schema",   # json_schema | json_object | none (nur openai-kompatibel)
    "llm_health_interval_s": 60,
    "llm_down_waits": [30, 60, 120, 300, 600],
    "max_chars_description": 2000,
    "llm_batch_size": 30,              # Kandidaten je Aufruf in Schritt B
    "llm_sources": ["willhaben"],      # Quellen, deren Daten an das LLM gehen dürfen (eBay erst nach Lizenzprüfung)
    # --- Bewertung ---
    "min_relevance": 0.6,
    "min_relevance_quick": 0.7,
    "min_comparables": 5,
    "retry_enabled": True,
    "retry_min_relevant": 5,
    "retry_min_minutes_to_deadline": 15,
    "broader_match_weight": 0.5,
    "max_candidates_per_source": 90,
    "max_candidates_per_query": 60,
    "max_data_age_hours": 24,
    "max_bundle_components": 4,
    "full_prefilter": "light",         # light = vor dem LLM nur Eindeutiges raus; strict = alle Regeln wie bei quick
    "full_prefilter_min_similarity": 0.15,   # darunter (fast keine Wortübereinstimmung) bekommt das LLM den Treffer nicht
    "quick_confidence_cap": 0.5,
    "condition_factors": {"neu": 1.0, "wie_neu": 0.9, "gebraucht_gut": 0.8, "gebraucht": 0.7,
                          "defekt": 0.3, "unbekannt": 0.75},
    "source_weights": {"ebay_sold": 1.0, "willhaben_sold": 0.8, "willhaben": 0.5, "ebay_active": 0.4},
    "asking_to_sold_factor_default": 0.85,
    "asking_to_sold_factor": {},       # je Kategorie (erstes Element des Aurena-Pfads), z. B. {"Werkzeug": 0.8}
    "demand_weights": {"sell_through": 0.5, "days_to_sell": 0.3, "supply_pressure": 0.2},
    "demand_thresholds": {"hoch": 0.6, "mittel": 0.35},
    "demand_days_bad": 60,             # ab so vielen Tagen Verweildauer ist der Teilwert 0
    "demand_supply_high": 50,
    "demand_supply_only_damping": 0.4, # ohne Verkaufsdaten: Score = 0,5 + 0,4 × (Score − 0,5), Label höchstens "mittel"          # ab so vielen aktiven Angeboten ist der Angebotsdruck maximal
    "confidence": {"n_scale": 6.0, "sold_bonus": 0.4, "spread_ok": 1.3, "spread_bad": 2.5,
                   "age_ok_h": 24, "age_bad_h": 336, "broader_penalty": 0.3},
    "comparables_in_result": 10,
    # --- Worker ---
    "worker_poll_seconds": 2,
    "worker_max_attempts": 3,
    "stale_minutes": 15,
    # --- Allgemein ---
    "log_level": "INFO",
    "heartbeat_file": None,
}

SECRET_KEYS = {"api_token", "callback_secret"}


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))     # tiefe Kopie
    p = Path(path) if path else BASE_DIR / "config.json"
    if p.exists():
        try:
            cfg.update(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise SystemExit(f"Fehler in {p}: kein gültiges JSON ({e})")
    elif path:
        raise SystemExit(f"Konfigurationsdatei nicht gefunden: {p}")
    for key in DEFAULT_CONFIG:
        raw = os.environ.get("PREIS_" + key.upper())
        if raw is None:
            continue
        if raw == "":
            cfg[key] = None
            continue
        try:
            cfg[key] = json.loads(raw)
        except ValueError:
            cfg[key] = raw
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    for key in SECRET_KEYS:
        f = cfg.get(key + "_file")
        if f:
            cfg[key] = read_secret(f)
    return cfg


def read_secret(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        return Path(path).read_text(encoding="utf-8").strip() or None
    except OSError as e:
        raise SystemExit(f"Secret-Datei nicht lesbar ({path}): {e}")


def parse_header_lines(text: str) -> dict:
    """'Name: Wert' je Zeile; leere Zeilen und Zeilen mit # werden übersprungen."""
    out = {}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise SystemExit(f"Header-Datei Zeile {n}: erwartet 'Name: Wert'")
        name, value = line.split(":", 1)
        name, value = name.strip(), value.strip()
        if not name or any(c in name for c in " \t\r\n") or any(c in value for c in "\r\n"):
            raise SystemExit(f"Header-Datei Zeile {n}: ungültiger Header")
        out[name] = value
    return out


def llm_headers(cfg: dict) -> dict:
    """Alle Header für LLM-Anfragen: llm_extra_headers + llm_headers_file. Ohne Einträge: keine."""
    headers = resolve_headers(cfg.get("llm_extra_headers") or {})
    path = cfg.get("llm_headers_file")
    if path and Path(path).exists():
        headers.update(parse_header_lines(Path(path).read_text(encoding="utf-8")))
    return {k: v for k, v in headers.items() if v not in (None, "")}


def resolve_headers(headers: dict) -> dict:
    """Header-Werte der Form 'file:/run/secrets/x' werden aus der Datei gelesen (nie geloggt)."""
    out = {}
    for k, v in (headers or {}).items():
        if isinstance(v, str) and v.startswith("file:"):
            v = read_secret(v[5:]) or ""
        out[k] = v
    return out
