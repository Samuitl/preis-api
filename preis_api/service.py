"""Geschäftslogik der API (ohne Web-Framework, damit sie ohne FastAPI testbar ist)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .llm import make_steps
from .models import EvaluationOut, EvaluationRequest, Result
from .pipeline import Pipeline, run_and_store
from .sources.willhaben import WillhabenSource
from .store import Store, ts

log = logging.getLogger("preis.service")


def evaluation_out(ev: dict) -> dict:
    """Antwort von GET /v1/evaluations/{id} (= Callback-Body)."""
    result = Result.model_validate(ev["result"]) if ev.get("result") else None
    return EvaluationOut(id=ev["id"], external_id=ev["external_id"], status=ev["status"],
                         result=result, error=ev.get("error")).model_dump(mode="json")


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


class Services:
    """Thread-lokale Store-/Quellen-Instanzen (FastAPI bearbeitet synchrone Endpunkte in einem Threadpool)."""

    def __init__(self, cfg: dict, sources_factory=None, steps=None):
        self.cfg = cfg
        self._local = threading.local()
        self._sources_factory = sources_factory or (lambda: {"willhaben": WillhabenSource(cfg)})
        self._steps = steps

    @property
    def store(self) -> Store:
        s = getattr(self._local, "store", None)
        if s is None:
            s = self._local.store = Store(self.cfg)
        return s

    @property
    def sources(self) -> dict:
        s = getattr(self._local, "sources", None)
        if s is None:
            s = self._local.sources = self._sources_factory()
        return s

    def pipeline(self) -> Pipeline:
        steps = self._steps
        if steps is None:
            steps = self._local.__dict__.get("steps")
            if steps is None:
                steps = self._local.steps = make_steps(self.cfg, self.store.log_llm_call)
        return Pipeline(self.cfg, self.store, self.sources, steps)

    # ------------------------------------------------------------------ #
    def submit(self, payload: dict) -> tuple[int, dict]:
        req = EvaluationRequest.model_validate(payload)
        data = req.model_dump(mode="json")
        store = self.store
        existing = store.get_by_external(req.external_id)
        if existing:
            st = existing["status"]
            fresh = ts(existing.get("finished_at"))
            fresh_ok = fresh and datetime.now(timezone.utc) - fresh < timedelta(hours=float(self.cfg["fresh_result_hours"]))
            if st in ("done", "insufficient_data") and fresh_ok:
                return 200, evaluation_out(existing)
            if st in ("queued", "running"):
                return 202, {"id": existing["id"], "status": st, "external_id": req.external_id}
            store.requeue(existing["id"], data)
            ev = store.get(existing["id"])
        else:
            ev, _ = store.create(data)
        if req.mode == "quick" and self.cfg.get("quick_sync"):
            return self._run_quick_now(ev)
        return 202, {"id": ev["id"], "status": "queued", "external_id": req.external_id}

    def _run_quick_now(self, ev: dict) -> tuple[int, dict]:
        store = self.store
        store.mark_running(ev["id"])
        try:
            out = run_and_store(self.pipeline(), store, ev)
            store.finish(ev["id"], out.status, out.result.model_dump(mode="json"))
        except Exception as e:
            log.exception("quick-Bewertung %s fehlgeschlagen", ev["id"])
            store.finish(ev["id"], "failed", None, f"{e.__class__.__name__}: {e}"[:400])
        return 200, evaluation_out(store.get(ev["id"]))

    def get(self, eval_id: str) -> Optional[dict]:
        ev = self.store.get(eval_id)
        return evaluation_out(ev) if ev else None

    def get_by_external(self, external_id: str) -> Optional[dict]:
        ev = self.store.get_by_external(external_id)
        return evaluation_out(ev) if ev else None

    def health(self) -> dict:
        out: dict[str, Any] = {"db": "ok" if self.store.ping() else "down"}
        wh = self.sources.get("willhaben")
        out["willhaben"] = "ok" if wh is not None and wh.healthy() else "down"
        val, at = self.store.get_state("llm")
        stale = at is None or datetime.now(timezone.utc) - at > timedelta(
            seconds=3 * float(self.cfg["llm_health_interval_s"]) + 60)
        out["llm"] = "down" if stale or not (val or {}).get("ok") else "ok"
        out["ebay_api"] = "disabled"          # eBay ist noch nicht angebunden
        out["queue"] = {f"{r['mode']}:{r['status']}": r["n"] for r in self.store.queue_stats()
                        if r["status"] in ("queued", "running")}
        return out
