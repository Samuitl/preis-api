"""LLM-Anbindung: Client (Ollama / OpenAI-kompatibel), Antwort-Schemas, die vier Schritte A, A2, B, C
und ein Fake-LLM für Tests und Betrieb ohne LLM-Server.

Grundsatz: Das LLM erkennt, ordnet zu und begründet. Es bekommt keine Werkzeuge und keinen DB-Zugriff.
Jede Antwort wird gegen ein Pydantic-Schema geprüft; ungültig -> einmal neu anfragen, dann LLMInvalid.
Netzwerkfehler/Zeitüberschreitung -> LLMUnavailable (der Worker stellt den Auftrag zurück, kein Fehlversuch).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol, Type, TypeVar

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

from .config import llm_headers
from .models import CONDITIONS, Comparable, Condition
from .text import build_query, condition_from_text, content_tokens, is_model_token, query_variants, similarity, \
    unit_of, has_accessory_part, has_excluded, ACCESSORY_WORDS

log = logging.getLogger("preis.llm")
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_VERSION = "2026-11-27.1"
T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(Exception):
    """LLM-Server nicht erreichbar oder Zeitüberschreitung."""


class LLMInvalid(Exception):
    """Antwort auch nach Wiederholung nicht schemagültig."""


# --------------------------------------------------------------------------- #
# Antwort-Schemas
# --------------------------------------------------------------------------- #
def _cond(v: Any) -> str:
    v = (str(v or "unbekannt")).strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in CONDITIONS else "unbekannt"


class ComponentA(BaseModel):
    name: str = Field(max_length=200)
    brand: Optional[str] = Field(default=None, max_length=80)
    model: Optional[str] = Field(default=None, max_length=120)
    quantity: int = Field(default=1, ge=1, le=1000)
    search_queries: list[str] = Field(default_factory=list, max_length=3)


class StepA(BaseModel):
    brand: Optional[str] = Field(default=None, max_length=80)
    model: Optional[str] = Field(default=None, max_length=120)
    variant: Optional[str] = Field(default=None, max_length=200)
    ean: Optional[str] = Field(default=None, max_length=20)
    quantity: int = Field(default=1, ge=1, le=10000)
    is_bundle: bool = False
    components: list[ComponentA] = Field(default_factory=list, max_length=8)
    condition: Condition = "unbekannt"
    search_queries: list[str] = Field(min_length=1, max_length=4)
    exclude_words: list[str] = Field(default_factory=list)
    identification_confidence: float = Field(ge=0, le=1)

    @field_validator("condition", mode="before")
    @classmethod
    def norm_condition(cls, v: Any) -> str:
        return _cond(v)

    @field_validator("exclude_words", mode="before")
    @classmethod
    def norm_excludes(cls, v: Any) -> list[str]:
        return [str(x)[:40] for x in (v or []) if str(x).strip()][:25]       # zu lange Listen kürzen statt ablehnen

    @field_validator("search_queries")
    @classmethod
    def norm_queries(cls, v: list[str]) -> list[str]:
        out = list(dict.fromkeys(" ".join(q.split())[:100] for q in v if q and q.strip()))
        if not out:
            raise ValueError("mindestens ein Suchbegriff nötig")
        return out


class NewQuery(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    kind: Literal["broader", "spelling", "language", "family", "successor"] = "broader"


class StepA2(BaseModel):
    new_queries: list[NewQuery] = Field(min_length=1, max_length=4)


class Judgement(BaseModel):
    id: str
    relevance: float = Field(ge=0, le=1)
    condition: Condition = "unbekannt"
    exclude_reason: Optional[str] = Field(default=None, max_length=120)

    @field_validator("condition", mode="before")
    @classmethod
    def norm_condition(cls, v: Any) -> str:
        return _cond(v)

    @field_validator("id", mode="before")
    @classmethod
    def norm_id(cls, v: Any) -> str:
        return str(v)


class StepB(BaseModel):
    items: list[Judgement]


class StepC(BaseModel):
    reasoning: str = Field(min_length=10, max_length=800)
    warnings: list[str] = Field(default_factory=list, max_length=4)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
LogFn = Callable[..., None]


class LLMClient:
    """Spricht mit Ollama (native API) oder einem OpenAI-kompatiblen Server, direkt oder hinter einem
    Reverse-Proxy (z. B. Pangolin). Anmeldung am Proxy ist optional und erfolgt nur über Header:
      llm_extra_headers   feste Header aus der config.json; Werte "file:/pfad" werden aus einer Datei gelesen
      llm_headers_file    Secret-Datei mit Zeilen "Name: Wert" (leer oder fehlend = keine Header)
    Weiterleitungen werden nicht verfolgt: Ein Proxy, der auf seine Login-Seite umleitet, gilt als
    "Anmeldung abgelehnt" (LLMUnavailable), statt dass eine HTML-Seite als LLM-Antwort gelesen wird."""

    def __init__(self, cfg: dict, log_call: Optional[LogFn] = None):
        self.cfg = cfg
        self.api = cfg["llm_api"]
        self.base = str(cfg["llm_base_url"]).rstrip("/")
        self.model = cfg["llm_model"]
        self.session = requests.Session()
        self.session.trust_env = bool(cfg.get("llm_trust_env", False))   # keine Proxy-Variablen der Umgebung
        verify = cfg.get("llm_verify_tls", True)
        self.session.verify = verify if isinstance(verify, str) and verify else bool(verify)
        self.header_names = sorted(llm_headers(cfg))
        self.session.headers.update(llm_headers(cfg))
        self._sem = threading.BoundedSemaphore(max(1, int(cfg.get("llm_max_concurrency", 1))))
        self.log_call = log_call

    def ping(self) -> tuple[bool, str]:
        """Erreichbarkeit, Anmeldung am Proxy und Modell prüfen. Gibt (ok, Text) zurück."""
        url = f"{self.base}/api/tags" if self.api == "ollama" else f"{self.base}/models"
        try:
            r = self.session.get(url, timeout=15, allow_redirects=False)
            problem = self._proxy_problem(r)
            if problem:
                return False, problem
            if r.status_code != 200:
                return False, f"HTTP {r.status_code} von {url}"
            data = r.json()
        except requests.RequestException as e:
            return False, f"{e.__class__.__name__}: {str(e)[:150]}"
        except ValueError:
            return False, f"Antwort von {url} ist kein JSON (falsche Adresse oder Proxy-Seite?)"
        if self.api == "ollama":
            names = [m.get("name") for m in data.get("models", [])]
            ok = self.model in names or any(str(n).split(":")[0] == self.model for n in names)
            return ok, f"Modelle: {', '.join(map(str, names)) or '-'}" + ("" if ok else f" – '{self.model}' fehlt")
        names = [m.get("id") for m in data.get("data", [])] if isinstance(data, dict) else []
        if names and self.model not in names:
            return False, f"Modell '{self.model}' fehlt (vorhanden: {', '.join(map(str, names[:10]))})"
        return True, "erreichbar" + (f", Modelle: {', '.join(map(str, names[:10]))}" if names else "")

    @staticmethod
    def _proxy_problem(r: requests.Response) -> Optional[str]:
        """Erkennt abgelehnte Anmeldung am Reverse-Proxy (Umleitung zur Login-Seite, 401/403/407, HTML statt JSON)."""
        if 300 <= r.status_code < 400:
            return (f"HTTP {r.status_code} Umleitung nach {r.headers.get('Location', '?')[:120]} – "
                    "vermutlich Login-Seite des Reverse-Proxys: Header/Token prüfen")
        if r.status_code in (401, 403, 407):
            return f"HTTP {r.status_code} – Anmeldung am Reverse-Proxy/Server abgelehnt: Header/Token prüfen"
        ctype = (r.headers.get("Content-Type") or "").lower()
        if r.status_code == 200 and "text/html" in ctype:
            return "HTML-Seite statt JSON – vermutlich Login-Seite des Reverse-Proxys: Header/Token prüfen"
        return None

    def chat_json(self, step: str, system: str, user: str, schema: Type[T],
                  evaluation_id: Optional[str] = None) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err = ""
        for attempt in (1, 2):
            content, usage, ms = self._call(messages, schema)
            try:
                obj = schema.model_validate(extract_json(content))
                self._log(evaluation_id, step, user, usage, ms, True, None)
                return obj
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:400]
                self._log(evaluation_id, step, user, usage, ms, False, f"ungültig: {last_err}")
                messages += [{"role": "assistant", "content": content[:4000]},
                             {"role": "user", "content": "Die Antwort war ungültig (" + last_err[:300] +
                              "). Antworte nur mit einem JSON-Objekt nach dem Schema."}]
        raise LLMInvalid(f"Schritt {step}: {last_err}")

    def _call(self, messages: list[dict], schema: Type[BaseModel]) -> tuple[str, dict, int]:
        t0 = time.monotonic()
        timeout = float(self.cfg["llm_timeout_s"])
        json_schema = schema.model_json_schema()
        if self.api == "ollama":
            url = f"{self.base}/api/chat"
            body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                    "format": json_schema,
                                    "options": {"num_ctx": int(self.cfg["llm_num_ctx"]),
                                                "temperature": float(self.cfg["llm_temperature"])}}
        else:
            url = f"{self.base}/chat/completions"
            body = {"model": self.model, "messages": messages, "temperature": float(self.cfg["llm_temperature"])}
            fmt = self.cfg.get("llm_response_format")
            if fmt == "json_schema":
                body["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": schema.__name__, "schema": json_schema}}
            elif fmt == "json_object":
                body["response_format"] = {"type": "json_object"}
        try:
            with self._sem:
                r = self.session.post(url, json=body, timeout=(15, timeout), allow_redirects=False)
        except requests.RequestException as e:
            raise LLMUnavailable(f"{e.__class__.__name__}: {str(e)[:200]}") from e
        ms = int((time.monotonic() - t0) * 1000)
        problem = self._proxy_problem(r)
        if problem:
            raise LLMUnavailable(problem)
        if r.status_code >= 500 or r.status_code in (404, 408, 429):
            raise LLMUnavailable(f"HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code != 200:
            raise LLMInvalid(f"HTTP {r.status_code}: {r.text[:300]}")
        try:
            data = r.json()
        except ValueError as e:
            raise LLMUnavailable(f"Antwort ist kein JSON: {r.text[:150]}") from e
        if self.api == "ollama":
            return (data.get("message") or {}).get("content", ""), \
                {"in": data.get("prompt_eval_count"), "out": data.get("eval_count")}, ms
        usage = data.get("usage") or {}
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        return content, {"in": usage.get("prompt_tokens"), "out": usage.get("completion_tokens")}, ms

    def _log(self, evaluation_id, step, prompt, usage, ms, ok, err):
        if self.log_call:
            try:
                self.log_call(evaluation_id, step, self.model, hashlib.sha256(prompt.encode()).hexdigest()[:16],
                              usage.get("in"), usage.get("out"), ms, ok, err)
            except Exception as e:                       # pragma: no cover
                log.debug("LLM-Protokoll nicht speicherbar: %s", e)


def extract_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError("keine JSON-Antwort")


def estimate_tokens(text: str) -> int:
    return int(len(text) / 3.5) + 1


# --------------------------------------------------------------------------- #
# Schritte
# --------------------------------------------------------------------------- #
class ProductSpec(BaseModel):
    """Was in Schritt B/A2 als 'Los' beschrieben wird (ganzes Produkt oder ein Bündel-Bestandteil)."""
    brand: Optional[str] = None
    model: Optional[str] = None
    variant: Optional[str] = None
    name: Optional[str] = None
    condition: str = "unbekannt"
    quantity: int = 1

    def describe(self) -> str:
        parts = [p for p in (self.brand, self.model, self.variant) if p]
        if self.name and (not parts or self.name.lower() not in " ".join(parts).lower()):
            parts.insert(0, self.name)
        return " ".join(parts) + f" (Zustand: {self.condition}, Menge {self.quantity})"


class Steps(Protocol):
    model_name: str

    def healthy(self) -> tuple[bool, str]: ...
    def identify(self, item: dict, evaluation_id: Optional[str] = None) -> StepA: ...
    def new_queries(self, spec: ProductSpec, query_stats: dict[str, tuple[int, int]], reasons: list[str],
                    evaluation_id: Optional[str] = None) -> StepA2: ...
    def judge(self, spec: ProductSpec, candidates: list[Comparable], evaluation_id: Optional[str] = None) -> StepB: ...
    def explain(self, facts: str, evaluation_id: Optional[str] = None) -> StepC: ...


def _clean(s: Optional[str], n: int) -> str:
    s = " ".join((s or "").replace("|", "/").replace("<", "‹").replace(">", "›").split())
    return s[:n]


class LLMSteps:
    """Die vier Schritte mit einem echten LLM."""

    def __init__(self, cfg: dict, client: LLMClient):
        self.cfg, self.client = cfg, client
        self.model_name = client.model
        self.system = (PROMPT_DIR / "system.txt").read_text(encoding="utf-8")
        self.tpl = {k: (PROMPT_DIR / f"step_{k}.txt").read_text(encoding="utf-8") for k in ("a", "a2", "b", "c")}

    def healthy(self) -> tuple[bool, str]:
        return self.client.ping()

    def identify(self, item: dict, evaluation_id=None) -> StepA:
        user = self.tpl["a"].format(
            title=_clean(item.get("title"), 300),
            category=_clean(" > ".join(item.get("category_path") or []), 200) or "-",
            quantity=item.get("quantity") or "unbekannt",
            condition_text=_clean(item.get("condition_text"), 300) or "-",
            description=_clean(item.get("description"), int(self.cfg["max_chars_description"])) or "-",
            max_components=int(self.cfg["max_bundle_components"]))
        return self.client.chat_json("A", self.system, user, StepA, evaluation_id)

    def new_queries(self, spec, query_stats, reasons, evaluation_id=None) -> StepA2:
        qs = "\n".join(f"- {q}: {n} / {ok}" for q, (n, ok) in query_stats.items()) or "-"
        user = self.tpl["a2"].format(product=_clean(spec.describe(), 300), queries=qs,
                                     reasons=_clean(", ".join(reasons), 300) or "-")
        return self.client.chat_json("A2", self.system, user, StepA2, evaluation_id)

    def judge(self, spec, candidates, evaluation_id=None) -> StepB:
        lines = [f"{c.ref_id} | {_clean(c.title, 120)} | {c.price:.0f} | {c.condition} | "
                 f"{'verkauft' if c.sold else 'Angebot'}" for c in candidates]
        user = self.tpl["b"].format(product=_clean(spec.describe(), 300), candidates="\n".join(lines))
        if estimate_tokens(user) > int(self.cfg["llm_max_prompt_tokens"]):
            raise LLMInvalid("Prompt für Schritt B zu lang – llm_batch_size verkleinern")
        return self.client.chat_json("B", self.system, user, StepB, evaluation_id)

    def explain(self, facts, evaluation_id=None) -> StepC:
        return self.client.chat_json("C", self.system, self.tpl["c"].format(facts=facts), StepC, evaluation_id)


class FakeSteps:
    """Regelbasierter Ersatz ohne LLM-Server (llm_api = "fake"). Für Tests und den Parallelbetrieb mit dem Kopf.
    Liefert dieselben Schemas wie das echte LLM, die Qualität ist aber nur grob."""

    model_name = "fake-regeln"

    def __init__(self, cfg: dict, healthy: bool = True):
        self.cfg = cfg
        self._healthy = healthy
        self.calls: list[str] = []

    def healthy(self) -> tuple[bool, str]:
        return self._healthy, "Fake-LLM"

    def identify(self, item, evaluation_id=None) -> StepA:
        self.calls.append("A")
        self._check()
        title = item.get("title") or ""
        toks = content_tokens(title)
        models = [t for t in toks if is_model_token(t)]
        q = build_query(title)
        queries = [q]
        if models:
            queries.append(models[0] if len(toks) < 2 else f"{toks[0]} {models[0]}" if toks[0] != models[0] else models[0])
        queries = list(dict.fromkeys(x for x in queries if x))[:4] or [title[:60]]
        cond = condition_from_text(item.get("condition_text"), title)
        lot = (title + " " + (item.get("description") or "")).lower()
        excl = [w for w in ACCESSORY_WORDS if w not in lot]
        # einfache Bündel-Erkennung: "A + B" bzw. "A und B" mit Modellnummern auf beiden Seiten
        components = []
        parts = [p.strip() for p in re.split(r"\s\+\s|\s&\s", title) if p.strip()]
        def specific(p: str) -> bool:                    # Teil mit Modellnummer, Zahl oder Maßangabe
            return any(is_model_token(t) or unit_of(t) or t[:1].isdigit() for t in content_tokens(p))
        if len(parts) >= 2 and all(specific(p) for p in parts):
            components = [ComponentA(name=p, model=next((t.upper() for t in content_tokens(p) if is_model_token(t)), None),
                                     search_queries=[build_query(p)]) for p in parts[: int(self.cfg["max_bundle_components"])]]
        return StepA(brand=toks[0].capitalize() if toks and not is_model_token(toks[0]) else None,
                     model=models[0].upper() if models else None, variant=None,
                     quantity=int(item.get("quantity") or 1), is_bundle=bool(components), components=components,
                     condition=cond, search_queries=queries, exclude_words=excl,
                     identification_confidence=0.7 if models else 0.4)

    def new_queries(self, spec, query_stats, reasons, evaluation_id=None) -> StepA2:
        self.calls.append("A2")
        self._check()
        base = " ".join(x for x in (spec.brand, spec.model) if x) or spec.name or ""
        out = [NewQuery(query=v, kind="spelling") for v in query_variants(base)]
        if spec.model:
            out.insert(0, NewQuery(query=spec.model, kind="broader"))
        out = [q for q in out if q.query.lower() not in {k.lower() for k in query_stats}]
        return StepA2(new_queries=out[:4] or [NewQuery(query=(base or "artikel")[:100], kind="broader")])

    def judge(self, spec, candidates, evaluation_id=None) -> StepB:
        self.calls.append("B")
        self._check()
        ref = " ".join(x for x in (spec.brand, spec.model, spec.variant) if x) or spec.name or ""
        items = []
        for c in candidates:
            rel = round(similarity(ref, c.title), 2)
            reason = None if rel >= 0.6 else "anderes Produkt"
            acc = has_excluded(c.title, ACCESSORY_WORDS, ref) or has_accessory_part(c.title, ref)
            if acc:
                rel, reason = 0.0, f"nur Zubehör ('{acc}')"
            items.append(Judgement(id=c.ref_id, relevance=rel, condition=condition_from_text(c.title),
                                   exclude_reason=reason))
        return StepB(items=items)

    def explain(self, facts, evaluation_id=None) -> StepC:
        self.calls.append("C")
        self._check()
        return StepC(reasoning="Regelbasierte Bewertung ohne Sprachmodell aus den gefundenen Vergleichsangeboten. "
                               "Die Zahlen stammen aus der Statistik der Vergleiche.", warnings=[])

    def _check(self):
        if not self._healthy:
            raise LLMUnavailable("Fake-LLM ist auf 'down' gestellt")


def make_steps(cfg: dict, log_call: Optional[LogFn] = None) -> Steps:
    if cfg["llm_api"] == "fake":
        return FakeSteps(cfg)
    return LLMSteps(cfg, LLMClient(cfg, log_call))
