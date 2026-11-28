"""Worker: arbeitet die Warteschlange ab, prüft das LLM und versendet Callbacks.

* Reihenfolge: priority, dann frühestes Auktionsende (deadline), dann Eingang.
* LLM nicht erreichbar -> nur noch quick-Aufträge; ein full-Auftrag, der dabei abbricht, geht ohne Fehlversuch
  zurück in die Warteschlange (wachsende Pause llm_down_waits). /health zeigt dann llm: down.
* Andere Fehler -> bis worker_max_attempts Wiederholungen mit wachsender Pause, danach status failed.
* Callbacks: eigener Thread, bis callback_max_attempts Versuche (10, 20, 40, 80 s …), signiert mit X-Signature.
"""
from __future__ import annotations

import json
import logging
import signal
import threading
import time
from pathlib import Path
from typing import Optional

import requests

from .llm import LLMUnavailable, Steps, make_steps
from .pipeline import Pipeline, run_and_store
from .service import evaluation_out, sign
from .sources.willhaben import WillhabenSource
from .store import Store

log = logging.getLogger("preis.worker")
STOP = threading.Event()


class Worker:
    def __init__(self, cfg: dict, store: Optional[Store] = None, sources: Optional[dict] = None,
                 steps: Optional[Steps] = None, session: Optional[requests.Session] = None):
        self.cfg = cfg
        self.store = store or Store(cfg)
        self.sources = sources if sources is not None else {"willhaben": WillhabenSource(cfg)}
        self.steps = steps or make_steps(cfg, self.store.log_llm_call)
        self.pipeline = Pipeline(cfg, self.store, self.sources, self.steps)
        self.session = session or requests.Session()
        self.llm_ok = False
        self._llm_checked: Optional[float] = None    # None = noch nie geprüft
        self._llm_failures = 0

    # ---- LLM-Zustand ------------------------------------------------------- #
    def check_llm(self, force: bool = False) -> bool:
        if (not force and self._llm_checked is not None
                and time.monotonic() - self._llm_checked < float(self.cfg["llm_health_interval_s"])):
            return self.llm_ok
        self._llm_checked = time.monotonic()
        ok, info = self.steps.healthy()
        if ok != self.llm_ok:
            (log.info if ok else log.warning)("LLM %s (%s)", "erreichbar" if ok else "NICHT erreichbar", info)
        self.llm_ok = ok
        if ok:
            self._llm_failures = 0
        self.store.set_state("llm", {"ok": ok, "info": info, "model": self.steps.model_name})
        return ok

    # ---- ein Auftrag --------------------------------------------------------- #
    def process_one(self) -> bool:
        """Holt und bearbeitet einen Auftrag. Gibt False zurück, wenn nichts zu tun war."""
        modes = ["quick", "full"] if self.check_llm() else ["quick"]
        ev = self.store.claim(modes)
        if ev is None:
            return False
        label = f"{ev['id'][:8]} {ev['mode']} {ev['external_id']} (Versuch {ev['attempts']})"
        t0 = time.monotonic()
        try:
            out = run_and_store(self.pipeline, self.store, ev)
        except LLMUnavailable as e:
            waits = self.cfg["llm_down_waits"] or [60]
            wait = float(waits[min(self._llm_failures, len(waits) - 1)])
            self._llm_failures += 1
            self.llm_ok = False
            self.store.set_state("llm", {"ok": False, "info": str(e)[:200], "model": self.steps.model_name})
            self.store.release(ev["id"], wait, f"LLM nicht erreichbar: {e}"[:400])
            log.warning("%s: LLM nicht erreichbar – zurück in die Warteschlange (%.0f s): %s", label, wait, e)
            return True
        except Exception as e:
            note = f"{e.__class__.__name__}: {e}"[:400]
            if ev["attempts"] >= int(self.cfg["worker_max_attempts"]):
                self.store.finish(ev["id"], "failed", None, note)
                log.exception("%s: endgültig fehlgeschlagen", label)
            else:
                wait = 30 * 2 ** (ev["attempts"] - 1)
                self.store.release(ev["id"], wait, note, count_attempt=True)
                log.exception("%s: Fehler, neuer Versuch in %d s", label, wait)
            return True
        self.store.finish(ev["id"], out.status, out.result.model_dump(mode="json"), None, out.retry_used)
        p = out.result.price
        log.info("%s: %s in %.1f s – %s € (%s–%s), Sicherheit %.2f, Nachfrage %s", label, out.status,
                 time.monotonic() - t0, p.expected, p.p25, p.p75, out.result.confidence, out.result.demand.label)
        return True

    # ---- Callbacks ---------------------------------------------------------- #
    def send_callbacks(self) -> int:
        sent = 0
        secret = self.cfg.get("callback_secret") or ""
        for ev in self.store.due_callbacks():
            body = json.dumps(evaluation_out(ev), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers = {"Content-Type": "application/json", "X-Evaluation-Id": ev["id"]}
            if secret:
                headers["X-Signature"] = sign(secret, body)
            err: Optional[str] = None
            try:
                r = self.session.post(ev["callback_url"], data=body, headers=headers,
                                      timeout=float(self.cfg["callback_timeout_s"]))
                ok = 200 <= r.status_code < 300
                if not ok:
                    err = f"HTTP {r.status_code}: {r.text[:200]}"
            except requests.RequestException as e:
                ok, err = False, f"{e.__class__.__name__}: {str(e)[:200]}"
            attempts = int(ev["callback_attempts"]) + 1
            if ok:
                self.store.callback_done(ev["id"], True, None, None)
                sent += 1
            elif attempts >= int(self.cfg["callback_max_attempts"]):
                self.store.callback_done(ev["id"], False, err, None)
                log.error("Callback %s endgültig fehlgeschlagen: %s", ev["id"][:8], err)
            else:
                wait = float(self.cfg["callback_base_wait_s"]) * 2 ** (attempts - 1)
                self.store.callback_done(ev["id"], False, err, wait)
                log.warning("Callback %s fehlgeschlagen (%d/%d), neuer Versuch in %.0f s: %s", ev["id"][:8],
                            attempts, self.cfg["callback_max_attempts"], wait, err)
        return sent

    # ---- Schleifen ---------------------------------------------------------- #
    def run_forever(self) -> None:
        cfg = self.cfg
        n = self.store.requeue_stale(int(cfg["stale_minutes"]))
        if n:
            log.warning("%d abgestürzte Aufträge wieder eingereiht", n)
        self.check_llm(force=True)
        cb = threading.Thread(target=self._callback_loop, name="callbacks", daemon=True)
        cb.start()
        log.info("Worker läuft (LLM: %s, Modell %s)", "ok" if self.llm_ok else "down", self.steps.model_name)
        last_stale = time.monotonic()
        errors = 0
        while not STOP.is_set():
            self._heartbeat()
            try:
                if time.monotonic() - last_stale > 300:
                    last_stale = time.monotonic()
                    self.store.requeue_stale(int(cfg["stale_minutes"]))
                if not self.process_one():
                    STOP.wait(float(cfg["worker_poll_seconds"]))
                errors = 0
            except Exception:
                errors += 1
                log.exception("Fehler in der Hauptschleife (%d in Folge)", errors)
                if errors >= 5:
                    raise
                STOP.wait(10)
                self._reconnect()
        log.info("Worker beendet")

    def _callback_loop(self) -> None:
        store = Store(self.cfg)                      # eigene Verbindung für diesen Thread
        worker = Worker.__new__(Worker)
        worker.cfg, worker.store, worker.session = self.cfg, store, self.session
        while not STOP.is_set():
            try:
                if not worker.send_callbacks():
                    STOP.wait(2)
            except Exception:
                log.exception("Fehler beim Callback-Versand")
                STOP.wait(10)

    def _reconnect(self) -> None:
        try:
            self.store.close()
        except Exception:                            # pragma: no cover
            pass
        self.store = Store(self.cfg)
        self.pipeline = Pipeline(self.cfg, self.store, self.sources, self.steps)

    def _heartbeat(self) -> None:
        p = self.cfg.get("heartbeat_file")
        if p:
            try:
                Path(p).touch()
            except OSError:                          # pragma: no cover
                pass


def install_signal_handlers() -> None:
    def on_signal(signum, _frame):
        log.warning("Signal %s – Worker beendet sich nach dem aktuellen Auftrag", signum)
        STOP.set()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
