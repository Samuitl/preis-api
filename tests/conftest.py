import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json  # noqa: E402

from preis_api.config import DEFAULT_CONFIG  # noqa: E402

WH_SCHEMA = """
CREATE TABLE ads (id INTEGER PRIMARY KEY, marketplace_id INTEGER, url TEXT, title TEXT, description TEXT,
  price REAL, is_active INTEGER NOT NULL DEFAULT 1, first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
  inactive_since TEXT, published_at TEXT);
CREATE TABLE price_history (id INTEGER PRIMARY KEY AUTOINCREMENT, ad_id INTEGER, old_price REAL, new_price REAL,
  recorded_at TEXT);
CREATE TABLE ad_details (ad_id INTEGER PRIMARY KEY, fetched_at TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE enrichment_tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, ad_id INTEGER NOT NULL, kind TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 5, status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
  next_try_at TEXT, started_at TEXT, finished_at TEXT, error TEXT, created_at TEXT NOT NULL, UNIQUE (ad_id, kind));
"""


def iso_days_ago(d: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=d)).isoformat()


# (id, title, price, active, published_days_ago, inactive_days_ago)
ADS = [
    (1, "Makita DHR243 Akku-Bohrhammer 18V", 230, 1, 10, None),
    (2, "Makita DHR 243 Bohrhammer mit 2 Akkus", 260, 1, 20, None),
    (3, "Makita DHR243Z Solo ohne Akku", 170, 1, 5, None),
    (4, "Makita DHR-243 SDS-Plus Bohrhammer", 240, 0, 40, 20),
    (5, "Makita DHR243 Akkubohrhammer wie neu", 280, 0, 30, 15),
    (6, "Makita DHR243 Bohrhammer top", 250, 0, 25, 10),
    (7, "Hülle für Makita DHR243", 15, 1, 3, None),
    (8, "Makita DHR243 defekt Bastler", 60, 1, 8, None),
    (9, "Bosch GBH 18V-26 Bohrhammer", 210, 1, 12, None),
    (10, "Makita DHR243 Bohrhammer 18 Volt", 900, 1, 2, None),          # Ausreißer
    (11, "Makita DHR243 alt", 200, 0, 400, 300),                       # zu alt (inaktiv vor 300 Tagen)
    (12, "Makita DHR243 Akku Bohrhammer Koffer", 245, 1, 15, None),
    (20, "Canon EOS 80D Body", 450, 1, 10, None),
    (21, "Canon EOS 80D Gehäuse", 480, 0, 30, 12),
    (22, "Canon 80D Kamera Body", 430, 1, 5, None),
    (23, "Canon EF 50mm 1.8 STM Objektiv", 90, 1, 7, None),
    (24, "Canon EF 50mm f1.8 STM", 95, 0, 20, 9),
    (25, "Canon 50mm 1.8 STM", 85, 1, 4, None),
    (26, "Canon EOS 80D", 460, 1, 9, None),
    (27, "Canon EOS 80D Kamera", 440, 0, 22, 8),
    (28, "Canon EF 50 mm 1.8 STM Festbrennweite", 100, 1, 3, None),
    (29, "Canon EF50mm STM", 92, 0, 15, 6),
]


@pytest.fixture
def wh_db(tmp_path):
    path = tmp_path / "willhaben.db"
    conn = sqlite3.connect(path)
    conn.executescript(WH_SCHEMA)
    for ad_id, title, price, active, pub, inact in ADS:
        conn.execute("INSERT INTO ads (id, marketplace_id, url, title, price, is_active, first_seen_at, last_seen_at, "
                     "inactive_since, published_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (ad_id, 100 if ad_id < 20 else 200, f"https://www.willhaben.at/iad/{ad_id}", title, price, active,
                      iso_days_ago(pub), iso_days_ago(0.1 if active else (inact or 0) + 7),
                      iso_days_ago(inact) if inact is not None else None, iso_days_ago(pub)))
    conn.execute("INSERT INTO price_history (ad_id, old_price, new_price, recorded_at) VALUES (1, 260, 230, ?)",
                 (iso_days_ago(2),))
    conn.execute("INSERT INTO ad_details (ad_id, fetched_at, data) VALUES (2, ?, ?)",
                 (iso_days_ago(1), '{"attributes": {"attribute": [{"name": "CONDITION", "values": ["Gebraucht"]}]}}'))
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def cfg(tmp_path, wh_db):
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c.update({"db_backend": "sqlite", "db_path": str(tmp_path / "preis.db"),
              "wh_db_backend": "sqlite", "wh_db_path": str(wh_db), "llm_api": "fake",
              "wh_condition_fields": ["CONDITION"], "wh_condition_values": {"Gebraucht": "gebraucht"},
              "api_token": "testtoken", "callback_secret": "geheim", "min_comparables": 3,
              "retry_min_relevant": 3})
    return c


def make_request(title="Makita DHR243 Akku-Bohrhammer", mode="full", ext="aurena:L1:full:1", **item):
    body = {"external_id": ext, "mode": mode, "priority": 3,
            "item": {"source": "aurena", "source_id": "L1", "title": title, "category_path": ["Werkzeug"],
                     "condition_text": "gebraucht, funktionsfähig", **item}}
    return body
