"""Quelle willhaben: liest die Datenbank des willhaben-Scrapers (Rolle willhaben_api).

* Aktive Anzeigen = Angebotspreise.
* Inaktiv gewordene Anzeigen (höchstens wh_inactive_max_days alt) = "wahrscheinlich verkauft".
* Suche: Enthält der Suchbegriff eine Modellnummer (dhr243), wird per Trigramm-Index auf
  `lower(title) ~ 'dhr[-. ]?243'` gesucht, sonst per Volltext auf `to_tsvector('german', coalesce(title, ''))`.
  Die Ausdrücke müssen exakt denen der Indizes entsprechen (sql/willhaben_indexes.sql).
* Für die besten Vergleiche können Detail-Abrufe beim willhaben-head bestellt werden (enrichment_tasks),
  damit beim nächsten Mal der Zustand aus ad_details bekannt ist.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from ..models import CONDITIONS, Comparable, SearchFilters
from ..store import connect_pg, jload, ts, utcnow
from ..text import BRAND_ALIASES, model_pattern, normalize, search_terms

log = logging.getLogger("preis.willhaben")


def model_regex(tok: str) -> str:
    """Regex für die Modellnummer in der Datenbank-Suche (gleiche Regeln wie bei der Bewertung)."""
    return model_pattern(tok)


def find_field(data: Any, field: str) -> Optional[str]:
    """Sucht im Detail-JSON nach einem Feld: Schlüssel `field` oder Attribut {"name": field, "values": [...]}.
    Ein Pfad mit Punkten ("a.b.c") wird direkt verfolgt."""
    if "." in field:
        cur = data
        for part in field.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return _scalar(cur)
    stack = [data]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if cur.get("name") == field and "values" in cur:
                return _scalar(cur["values"])
            if field in cur:
                return _scalar(cur[field])
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return None


def _scalar(v: Any) -> Optional[str]:
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        v = v.get("value") or v.get("label") or v.get("name")
    return None if v is None else str(v)


class WillhabenSource:
    name = "willhaben"

    def __init__(self, cfg: dict, conn: Any = None):
        self.cfg = cfg
        self.pg = cfg.get("wh_db_backend") == "postgres"
        self._local = threading.local()
        self._fixed = conn                       # für Tests: vorhandene Verbindung

    # ---- Verbindung ---------------------------------------------------------- #
    @property
    def conn(self):
        if self._fixed is not None:
            return self._fixed
        c = getattr(self._local, "conn", None)
        if c is None or (self.pg and c.closed):
            if self.pg:
                c = connect_pg(self.cfg, prefix="wh_db_", autocommit=True,
                               options=f"-c statement_timeout={int(self.cfg['wh_statement_timeout_ms'])}")
            else:
                c = sqlite3.connect(self.cfg["wh_db_path"], timeout=30, check_same_thread=False)
                c.row_factory = sqlite3.Row
            self._local.conn = c
        if not self.pg and not getattr(self._local, "regexp", False):
            c.create_function("REGEXP", 2, lambda p, s: s is not None and re.search(p, s) is not None)
            self._local.regexp = True
        return c

    def _rows(self, sql: str, params: Any) -> list[dict]:
        if self.pg:
            sql = re.sub(r"(?<![:\w]):(\w+)", r"%(\1)s", sql).replace("?", "%s")
        cur = self.conn.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
        if not self.pg:
            self.conn.commit()
        return rows

    def healthy(self) -> bool:
        try:
            self._rows("SELECT 1 AS ok", ())
            return True
        except Exception as e:
            log.warning("willhaben-DB nicht erreichbar: %s", e)
            self._drop_conn()
            return False

    def _drop_conn(self) -> None:
        c = getattr(self._local, "conn", None)
        self._local.conn = None
        self._local.regexp = False
        if c is not None and self._fixed is None:
            try:
                c.close()
            except Exception:                        # pragma: no cover
                pass

    # ---- Suche --------------------------------------------------------------- #
    def search(self, queries: list[str], filters: Optional[SearchFilters] = None,
               max_age_hours: Optional[float] = None, limit_per_query: Optional[int] = None) -> list[Comparable]:
        filters = filters or SearchFilters()
        limit = int(limit_per_query or self.cfg["max_candidates_per_query"])
        found: dict[str, Comparable] = {}
        seen_offers: set[tuple[str, float]] = set()
        for q in queries:
            try:
                rows = self._search_one(q, filters, limit)
            except Exception as e:
                log.warning("willhaben-Suche '%s' fehlgeschlagen: %s", q, str(e)[:200])
                if self.pg:
                    self._drop_conn()
                continue
            for r in rows:
                c = self._to_comparable(r, q)
                if not c or c.key in found:
                    continue
                dup = (normalize(c.title), round(c.price))
                if dup in seen_offers:                  # gleiche Anzeige mehrfach eingestellt -> einmal zählen
                    continue
                seen_offers.add(dup)
                found[c.key] = c
            if len(found) >= self.cfg["max_candidates_per_source"]:
                break
        comps = list(found.values())[: int(self.cfg["max_candidates_per_source"])]
        self._add_price_drops(comps)
        self._add_conditions(comps)
        return comps

    def _search_one(self, query: str, f: SearchFilters, limit: int) -> list[dict]:
        """Eine Suche, getrennt nach "wahrscheinlich verkauft" (inaktiv) und aktiv, damit verkaufte Anzeigen
        nicht von den vielen aktiven verdrängt werden. Höchstens die Hälfte des Limits für inaktive."""
        models, words = search_terms(query)
        if not models and not words:
            return []
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(self.cfg["wh_inactive_max_days"]))).isoformat()
        where: list[str] = []
        params: dict[str, Any] = {"cutoff": cutoff}
        for i, m in enumerate(models):
            where.append(f"lower(a.title) {'~' if self.pg else 'REGEXP'} :m{i}")
            params[f"m{i}"] = model_regex(m)
        if not words:
            pass
        elif self.pg:
            # jedes Wort muss vorkommen (je Wort eine Bedingung, Postgres kombiniert die Index-Treffer);
            # Markennamen-Varianten als "oder": plainto_tsquery('fujifilm') || plainto_tsquery('fuji')
            fts = "to_tsvector('german', coalesce(a.title, ''))"
            for i, t in enumerate(words):
                alts = [t] + BRAND_ALIASES.get(t, [])
                q_or = " || ".join(f"plainto_tsquery('german', :w{i}_{j})" for j in range(len(alts)))
                where.append(f"{fts} @@ ({q_or})")
                params.update({f"w{i}_{j}": a for j, a in enumerate(alts)})
        else:
            for i, t in enumerate(words):
                alts = [t] + BRAND_ALIASES.get(t, [])
                ors = []
                for j, a in enumerate(alts):
                    ors.append(f"(' ' || lower(a.title) || ' ') LIKE :w{i}_{j}")
                    params[f"w{i}_{j}"] = f"%{a}%" if not a.isdigit() else f"% {a} %"
                where.append("(" + " OR ".join(ors) + ")")
        where.append("a.price > 0")
        if f.marketplace_ids:
            if self.pg:
                where.append("a.marketplace_id = ANY(:mps)")
                params["mps"] = list(f.marketplace_ids)
            else:
                marks = ",".join(f":mp{i}" for i in range(len(f.marketplace_ids)))
                where.append(f"a.marketplace_id IN ({marks})")
                params.update({f"mp{i}": v for i, v in enumerate(f.marketplace_ids)})
        if f.price_min is not None:
            where.append("a.price >= :pmin")
            params["pmin"] = f.price_min
        if f.price_max is not None:
            where.append("a.price <= :pmax")
            params["pmax"] = f.price_max
        base = f"""SELECT a.id, a.title, a.price, a.url, a.is_active, a.first_seen_at, a.last_seen_at,
                          a.inactive_since, a.published_at, a.marketplace_id
                   FROM ads a WHERE {' AND '.join(where)} AND """
        sold = self._run(base + "a.is_active = 0 AND a.inactive_since >= :cutoff ORDER BY a.inactive_since DESC LIMIT :limit",
                         {**params, "limit": max(1, limit // 2)}, query)
        active = self._run(base + "a.is_active = 1 ORDER BY a.last_seen_at DESC LIMIT :limit",
                           {**params, "limit": max(1, limit - len(sold))}, query)
        return sold + active

    def _run(self, sql: str, params: dict, query: str) -> list[dict]:
        try:
            return self._rows(sql, params)
        except Exception as e:
            if self.pg and "statement timeout" in str(e).lower():
                # sehr allgemeiner Begriff: ohne Sortierung erneut (Postgres kann dann früh aufhören)
                log.info("willhaben-Suche '%s' zu langsam – erneut ohne Sortierung", query)
                self._drop_conn()
                return self._rows(re.sub(r"ORDER BY \S+ DESC ", "", sql), params)
            raise

    def _to_comparable(self, r: dict, query: str) -> Optional[Comparable]:
        if r.get("price") is None:
            return None
        active = bool(int(r["is_active"]))
        start = ts(r.get("published_at")) or ts(r.get("first_seen_at"))
        end = ts(r.get("inactive_since")) if not active else datetime.now(timezone.utc)
        days = (end - start).total_seconds() / 86400 if start and end and end >= start else None
        date = r.get("inactive_since") if not active else (r.get("published_at") or r.get("first_seen_at"))
        return Comparable(source="willhaben", ref_id=str(r["id"]), title=r.get("title") or "",
                          price=float(r["price"]), url=r.get("url"), sold=not active, is_active=active,
                          date=str(ts(date).date()) if ts(date) else None, days_listed=days, query=query,
                          seen_at=str(r.get("last_seen_at")) if r.get("last_seen_at") else None,
                          marketplace_id=int(r["marketplace_id"]) if r.get("marketplace_id") is not None else None)

    def has_sold_history(self, marketplace_ids: set[int]) -> Optional[bool]:
        """Gibt es in diesen Marktplätzen überhaupt schon inaktiv gewordene Anzeigen? Wenn nicht, fehlen die
        Verkaufsdaten noch (Zwei-Läufe-Regel des Scrapers), statt dass nichts verkauft wurde. Ergebnis 1 h im Speicher.
        Nutzt den vorhandenen Index idx_ads_marketplace (marketplace_id, is_active)."""
        ids = sorted(i for i in marketplace_ids if i is not None)
        if not ids:
            return None
        cache = self.__dict__.setdefault("_history_cache", {})
        hit = cache.get(tuple(ids))
        if hit and hit[1] > datetime.now(timezone.utc):
            return hit[0]
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(self.cfg["wh_inactive_max_days"]))).isoformat()
        cond, params = self._in(ids)
        try:
            rows = self._rows(f"""SELECT 1 AS x FROM ads WHERE marketplace_id {cond} AND is_active = 0
                                  AND inactive_since >= :cutoff LIMIT 1""", {**params, "cutoff": cutoff})
        except Exception as e:
            log.warning("Verkaufsdaten-Prüfung fehlgeschlagen: %s", e)
            return None
        result = bool(rows)
        cache[tuple(ids)] = (result, datetime.now(timezone.utc) + timedelta(hours=1))
        return result

    def _ids(self, comps: list[Comparable]) -> list[int]:
        return [int(c.ref_id) for c in comps]

    def _in(self, ids: list[int]) -> tuple[str, dict]:
        if self.pg:
            return "= ANY(:ids)", {"ids": ids}
        marks = ",".join(f":i{n}" for n in range(len(ids)))
        return f"IN ({marks})", {f"i{n}": v for n, v in enumerate(ids)}

    def _add_price_drops(self, comps: list[Comparable]) -> None:
        if not comps:
            return
        cond, params = self._in(self._ids(comps))
        try:
            rows = self._rows(f"""SELECT ad_id, COUNT(*) AS n FROM price_history
                                  WHERE ad_id {cond} AND old_price IS NOT NULL AND new_price < old_price
                                  GROUP BY ad_id""", params)
        except Exception as e:
            log.warning("Preissenkungen nicht lesbar: %s", e)
            return
        drops = {str(r["ad_id"]): int(r["n"]) for r in rows}
        for c in comps:
            c.price_drops = drops.get(c.ref_id, 0)

    def _add_conditions(self, comps: list[Comparable]) -> None:
        fields = self.cfg.get("wh_condition_fields") or []
        if not comps or not fields:
            return
        cond, params = self._in(self._ids(comps))
        try:
            rows = self._rows(f"SELECT ad_id, data FROM ad_details WHERE ad_id {cond}", params)
        except Exception as e:
            log.warning("ad_details nicht lesbar: %s", e)
            return
        mapping = {str(k).lower(): v for k, v in (self.cfg.get("wh_condition_values") or {}).items()}
        by_id = {str(r["ad_id"]): jload(r["data"]) for r in rows}
        for c in comps:
            data = by_id.get(c.ref_id)
            if data is None:
                continue
            for fld in fields:
                raw = find_field(data, fld)
                if raw is None:
                    continue
                val = mapping.get(raw.lower(), raw.lower())
                if val in CONDITIONS:
                    c.condition = val
                break

    def enqueue_details(self, ad_ids: list[str], priority: int = 1) -> int:
        """Detail-Abrufe beim willhaben-head bestellen (nur für Anzeigen ohne ad_details)."""
        if not ad_ids or not self.cfg.get("wh_enqueue_details"):
            return 0
        n = 0
        try:
            ids = [int(i) for i in ad_ids]
            cond, params = self._in(ids)
            have = {str(r["ad_id"]) for r in self._rows(f"SELECT ad_id FROM ad_details WHERE ad_id {cond}", params)}
            for ad_id in ids:
                if str(ad_id) in have:
                    continue
                sql = """INSERT INTO enrichment_tasks (ad_id, kind, priority, status, created_at)
                         VALUES (:ad, 'detail', :prio, 'pending', :now) ON CONFLICT (ad_id, kind) DO NOTHING"""
                if self.pg:
                    sql = re.sub(r"(?<![:\w]):(\w+)", r"%(\1)s", sql)
                cur = self.conn.execute(sql, {"ad": ad_id, "prio": priority, "now": utcnow()})
                n += max(cur.rowcount, 0)
            if not self.pg:
                self.conn.commit()
        except Exception as e:
            log.warning("Detail-Aufträge nicht anlegbar: %s", str(e)[:200])
        return n

    # ---- Hilfe für den Zustands-Prüfbefehl ------------------------------------ #
    def sample_details(self, limit: int = 50) -> list[Any]:
        rows = self._rows("SELECT data FROM ad_details ORDER BY fetched_at DESC LIMIT :n", {"n": limit})
        return [jload(r["data"]) for r in rows]
