"""Ablauf einer Bewertung (Bauplan Abschnitt 4).

quick: Suchbegriff aus dem Titel -> willhaben-Suche -> Text-Ähnlichkeit -> Statistik. Ohne LLM, Ziel < 3 s.
full:  A Produkt bestimmen (Cache) -> Kandidaten sammeln -> B prüfen -> ggf. A2 Zusatzrunde -> Preis, Nachfrage,
       Sicherheit -> C Begründung. Bündel: Schritte je Bestandteil, Lospreis = Summe.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .confidence import compute_confidence
from .demand import compute_demand
from .llm import LLMInvalid, ProductSpec, StepA, Steps
from .models import (Comparable, Component, ComponentResult, Demand, EvaluationRequest, Price, Product, Result,
                     SearchFilters)
from .pricing import PriceOutcome, combine_components, compute_price, source_stats
from .sources import Source
from .store import Store, ts
from .text import ACCESSORY_WORDS, build_query, hard_exclusion, has_accessory_part, condition_from_text, content_tokens, has_excluded, identity_key, \
    is_model_token, similarity
from .llm import PROMPT_VERSION

log = logging.getLogger("preis.pipeline")


@dataclass
class ProductEval:
    spec: ProductSpec
    comps: list[Comparable]
    outcome: PriceOutcome
    retry_used: bool = False
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class EvalOutput:
    status: str                       # done | insufficient_data
    result: Result
    retry_used: bool = False


class Pipeline:
    def __init__(self, cfg: dict, store: Store, sources: dict[str, Source], steps: Optional[Steps] = None):
        self.cfg, self.store, self.sources, self.steps = cfg, store, sources, steps
        self.captured: list[list[Comparable]] = []

    # ------------------------------------------------------------------ #
    def run(self, req: EvaluationRequest, evaluation_id: Optional[str] = None) -> EvalOutput:
        t0 = time.monotonic()
        self.captured: list[list[Comparable]] = []      # geprüfte Vergleiche je Produkt/Bestandteil
        out = self.quick(req) if req.mode == "quick" else self.full(req, evaluation_id)
        out.result.duration_ms = int((time.monotonic() - t0) * 1000)
        return out

    # ------------------------------------------------------------------ #
    # quick
    # ------------------------------------------------------------------ #
    def quick(self, req: EvaluationRequest) -> EvalOutput:
        item = req.item
        cfg = self.cfg
        warnings = ["Schnellbewertung ohne LLM"]
        query = build_query(item.title)
        target = condition_from_text(item.condition_text, item.title)
        qty = int(item.quantity or 1)
        comps = self._collect([query], item.category_path, req.options.sources, req.options.max_data_age_hours)
        self.captured.append(comps)
        lot_text = f"{item.title} {item.description or ''}"
        for c in comps:
            c.relevance = round(similarity(query, c.title), 2)
            c.condition = c.condition if c.condition != "unbekannt" else condition_from_text(c.title)
            bad = has_excluded(c.title, ACCESSORY_WORDS, lot_text) or has_accessory_part(c.title, lot_text)
            if bad:
                c.exclude_reason = f"Ausschlusswort '{bad}'"
        min_rel = float(cfg["min_relevance_quick"])
        outcome = compute_price(comps, cfg, target, item.category_path, min_rel, qty)
        demand = compute_demand(comps, cfg, warnings, min_rel, self._sold_history(comps, min_rel))
        conf = compute_confidence(cfg, 0.6, outcome.n_relevant, outcome.sold_share, outcome.spread,
                                  self._age_hours(outcome.used), outcome.broader_share, quick=True)
        models = [t for t in content_tokens(item.title) if is_model_token(t)]
        product = Product(model=models[0].upper() if models else None, condition=target, quantity=qty,
                          identification_confidence=0.0)
        status = self._status(outcome.n_relevant, warnings)
        result = self._result(product, outcome.price, outcome.by_source, demand, conf, comps, [], warnings,
                              self._template_reasoning(outcome, demand, quick=True), "keins (quick)")
        return EvalOutput(status, result)

    # ------------------------------------------------------------------ #
    # full
    # ------------------------------------------------------------------ #
    def full(self, req: EvaluationRequest, evaluation_id: Optional[str]) -> EvalOutput:
        if self.steps is None:
            raise RuntimeError("Modus full ohne LLM-Schritte")
        item = req.item
        cfg = self.cfg
        warnings: list[str] = []
        ident = self._identify(req, evaluation_id, warnings)
        qty = int(item.quantity or ident.quantity or 1)
        target = ident.condition if ident.condition != "unbekannt" else condition_from_text(item.condition_text, item.title)
        lot_text = f"{item.title} {item.description or ''}"
        allow_retry = self._retry_allowed(req)

        bundle = ident.is_bundle and len(ident.components) >= 2
        if ident.is_bundle and len(ident.components) > int(cfg["max_bundle_components"]):
            warnings.append(f"Bündel mit {len(ident.components)} Bestandteilen – nur die ersten "
                            f"{cfg['max_bundle_components']} bewertet")
        evals: list[ProductEval] = []
        if bundle:
            for comp in ident.components[: int(cfg["max_bundle_components"])]:
                spec = ProductSpec(brand=comp.brand, model=comp.model, name=comp.name, condition=target,
                                   quantity=comp.quantity)
                queries = comp.search_queries or [build_query(comp.name)]
                evals.append(self._evaluate_product(spec, queries, ident.exclude_words, req, lot_text, 1,
                                                    allow_retry, evaluation_id))
        else:
            spec = ProductSpec(brand=ident.brand, model=ident.model, variant=ident.variant, condition=target,
                               quantity=qty, name=None if (ident.brand or ident.model) else item.title[:80])
            evals.append(self._evaluate_product(spec, ident.search_queries, ident.exclude_words, req, lot_text, qty,
                                                allow_retry, evaluation_id))
        for e in evals:
            for w in e.warnings:
                if w not in warnings:
                    warnings.append(w)

        all_comps = [c for e in evals for c in e.comps]
        demand = compute_demand(all_comps, cfg, warnings, None, self._sold_history(all_comps, cfg["min_relevance"]))
        age = self._age_hours([c for e in evals for c in e.outcome.used])
        for e in evals:
            o = e.outcome
            e.confidence = compute_confidence(cfg, ident.identification_confidence, o.n_relevant, o.sold_share,
                                              o.spread, age, o.broader_share)
        components: list[ComponentResult] = []
        if bundle:
            price = combine_components([(e.spec.quantity, e.outcome.price) for e in evals])
            conf = round(min(e.confidence for e in evals) * 0.9, 3)
            components = [ComponentResult(component=Component(name=e.spec.name or "", brand=e.spec.brand,
                                                              model=e.spec.model, quantity=e.spec.quantity),
                                          price=e.outcome.price, n_relevant=e.outcome.n_relevant,
                                          confidence=e.confidence) for e in evals]
            used = [c for e in evals for c in e.outcome.used]
            by_source = source_stats(used)
            n_rel = min(e.outcome.n_relevant for e in evals)
            missing = [e.spec.name for e in evals if e.outcome.price.expected is None]
            if missing:
                warnings.append("Bündel: kein Preis für " + ", ".join(m or "?" for m in missing))
            warnings.append("Bündel: Lospreis = Summe der Bestandteile")
        else:
            e = evals[0]
            price, by_source, conf, n_rel = e.outcome.price, e.outcome.by_source, e.confidence, e.outcome.n_relevant

        product = Product(brand=ident.brand, model=ident.model, variant=ident.variant, ean=ident.ean,
                          condition=target, quantity=qty, is_bundle=bundle,
                          identification_confidence=ident.identification_confidence,
                          components=[Component(name=c.name, brand=c.brand, model=c.model, quantity=c.quantity)
                                      for c in ident.components] if bundle else [])
        status = self._status(n_rel, warnings)
        retry_used = any(e.retry_used for e in evals)
        reasoning = self._reasoning(product, price, demand, conf, evals, warnings, evaluation_id)
        result = self._result(product, price, by_source, demand, conf, all_comps, components, warnings,
                              reasoning, self.steps.model_name)
        return EvalOutput(status, result, retry_used)

    # ---- Schritt A ------------------------------------------------------ #
    def _identify(self, req: EvaluationRequest, evaluation_id: Optional[str], warnings: list[str]) -> StepA:
        item = req.item
        # Schlüssel enthält Prompt-Version und Modell: nach einem Modellwechsel (z. B. fake -> echt) wird neu erkannt
        key = f"{identity_key(item.title, item.category_path, item.description)}:{PROMPT_VERSION}:{self.steps.model_name}"
        cached = self.store.get_identity(key)
        if cached:
            try:
                return StepA.model_validate(cached)
            except Exception:
                pass
        try:
            ident = self.steps.identify(item.model_dump(), evaluation_id)
        except LLMInvalid as e:
            log.warning("Schritt A ungültig (%s) – Erkennung per Regeln", e)
            warnings.append("Produkt-Erkennung fehlgeschlagen, Suchbegriff aus dem Titel")
            q = build_query(item.title)
            models = [t for t in content_tokens(item.title) if is_model_token(t)]
            return StepA(model=models[0].upper() if models else None, search_queries=[q or item.title[:80]],
                         exclude_words=[], identification_confidence=0.3,
                         condition=condition_from_text(item.condition_text, item.title))
        self.store.put_identity(key, ident.model_dump(), self.steps.model_name, PROMPT_VERSION)
        return ident

    # ---- Kandidaten, Schritt B, Zusatzrunde ------------------------------ #
    def _evaluate_product(self, spec: ProductSpec, queries: list[str], exclude_words: list[str],
                          req: EvaluationRequest, lot_text: str, qty: int, allow_retry: bool,
                          evaluation_id: Optional[str]) -> ProductEval:
        cfg = self.cfg
        warnings: list[str] = []
        comps = self._collect(queries, req.item.category_path, req.options.sources, req.options.max_data_age_hours)
        self._prefilter(comps, exclude_words, lot_text, spec)
        self._judge(spec, comps, evaluation_id, warnings)
        outcome = compute_price(comps, cfg, spec.condition, req.item.category_path, None, qty)
        retry_used = False

        if allow_retry and outcome.n_relevant < int(cfg["retry_min_relevant"]):
            retry_used = True
            stats = {q: (sum(1 for c in comps if c.query == q),
                         sum(1 for c in comps if c.query == q and c.relevance >= cfg["min_relevance"]))
                     for q in queries}
            reasons = [r for r, _ in Counter(c.exclude_reason for c in comps if c.exclude_reason).most_common(3)]
            try:
                a2 = self.steps.new_queries(spec, stats, reasons, evaluation_id)
                known = {q.lower().strip() for q in queries}
                new = [q for q in a2.new_queries if q.query.lower().strip() not in known]
            except LLMInvalid as e:
                log.warning("Schritt A2 ungültig: %s", e)
                new = []
            if new:
                have = {c.key for c in comps}
                added: list[Comparable] = []
                for nq in new:
                    for c in self._collect([nq.query], req.item.category_path, req.options.sources,
                                           req.options.max_data_age_hours):
                        if c.key in have:
                            continue
                        have.add(c.key)
                        c.round = 2
                        c.query = nq.query
                        c.broader_match = nq.kind in ("family", "successor")
                        added.append(c)
                self._prefilter(added, exclude_words, lot_text, spec)
                self._judge(spec, added, evaluation_id, warnings)
                comps += added
                outcome = compute_price(comps, cfg, spec.condition, req.item.category_path, None, qty)
                warnings.append("Zusatzrunde: breitere Suche")
        elif not allow_retry and outcome.n_relevant < int(cfg["retry_min_relevant"]) and cfg["retry_enabled"]:
            warnings.append("Zusatzrunde übersprungen (Auktionsende zu nah)")

        if self.cfg.get("wh_enqueue_details") and "willhaben" in self.sources:
            best = sorted((c for c in outcome.used if c.source == "willhaben"), key=lambda c: -c.relevance)
            enqueue = getattr(self.sources["willhaben"], "enqueue_details", None)
            if enqueue and best:
                enqueue([c.ref_id for c in best[: int(cfg["wh_enqueue_details_max"])]])
        self.captured.append(comps)
        return ProductEval(spec, comps, outcome, retry_used, warnings)

    def _prefilter(self, comps: list[Comparable], exclude_words: list[str], lot_text: str,
                   spec: Optional[ProductSpec] = None) -> None:
        """Vorfilter vor Schritt B.
        full_prefilter = "light" (Standard): nur Eindeutiges raus (Gesuche, Zubehör "für …", Treffer mit fast keiner
        Wortübereinstimmung). Varianten, Umfang und Zubehör-Wörter prüft das LLM – eine zu strenge Regel kann so
        keine echte Anzeige wegwerfen, bevor das LLM sie sieht. Die Kandidaten werden nach Ähnlichkeit sortiert.
        full_prefilter = "strict": zusätzlich die Ausschlusswörter aus Schritt A und die Zubehör-Wortteile."""
        ref = (" ".join(x for x in (spec.brand, spec.model, spec.variant) if x) or spec.name or "") if spec else ""
        strict = self.cfg.get("full_prefilter", "light") == "strict"
        floor = float(self.cfg.get("full_prefilter_min_similarity", 0.15))
        for c in comps:
            sim = similarity(ref, c.title) if ref else 1.0
            c.weight = sim                                     # nur zum Sortieren, wird in compute_price neu gesetzt
            bad = hard_exclusion(ref, c.title, lot_text) if ref else None
            if not bad and ref and sim < floor:
                bad = "kaum Übereinstimmung mit dem Produkt"
            if not bad and strict:
                w = has_excluded(c.title, exclude_words, lot_text) or has_accessory_part(c.title, lot_text)
                bad = f"Ausschlusswort '{w}'" if w else None
            if bad:
                c.exclude_reason = bad
                c.relevance = 0.0
        comps.sort(key=lambda c: (c.exclude_reason is not None, -c.weight))

    def _judge(self, spec: ProductSpec, comps: list[Comparable], evaluation_id: Optional[str],
               warnings: list[str]) -> None:
        """Schritt B in Stapeln. Quellen außerhalb llm_sources werden per Regeln geprüft."""
        llm_ok = set(self.cfg.get("llm_sources") or [])
        ref = " ".join(x for x in (spec.brand, spec.model, spec.variant) if x) or spec.name or ""
        todo = [c for c in comps if not c.exclude_reason and c.source in llm_ok]
        for c in comps:
            if not c.exclude_reason and c.source not in llm_ok:
                c.relevance = round(similarity(ref, c.title), 2)
                c.condition = c.condition if c.condition != "unbekannt" else condition_from_text(c.title)
        size = max(1, int(self.cfg["llm_batch_size"]))
        for i in range(0, len(todo), size):
            batch = todo[i:i + size]
            try:
                res = self.steps.judge(spec, batch, evaluation_id)
            except LLMInvalid as e:
                log.warning("Schritt B ungültig (%s) – Stapel per Regeln geprüft", e)
                if "Prüfung teilweise per Regeln (LLM-Antwort ungültig)" not in warnings:
                    warnings.append("Prüfung teilweise per Regeln (LLM-Antwort ungültig)")
                for c in batch:
                    c.relevance = round(similarity(ref, c.title), 2)
                continue
            by_id = {j.id: j for j in res.items}
            for c in batch:
                j = by_id.get(c.ref_id)
                if j is None:
                    c.relevance, c.exclude_reason = 0.0, "vom LLM nicht bewertet"
                    continue
                c.relevance = j.relevance
                if c.condition == "unbekannt":          # Zustand aus ad_details hat Vorrang
                    c.condition = j.condition
                if j.relevance < self.cfg["min_relevance"]:
                    c.exclude_reason = j.exclude_reason or "nicht passend"

    def _collect(self, queries: list[str], category_path: list[str], wanted: list[str],
                 max_age: Optional[float]) -> list[Comparable]:
        mps = self.store.category_marketplaces(category_path) if category_path else []
        out: dict[str, Comparable] = {}
        for name, src in self.sources.items():
            if name not in wanted:
                continue
            res = src.search(queries, SearchFilters(marketplace_ids=mps), max_age)
            if mps and len(res) < int(self.cfg["min_comparables"]):
                res += src.search(queries, SearchFilters(), max_age)       # Kategorie zu eng -> ohne Filter
            for c in res:
                out.setdefault(c.key, c)
        return list(out.values())

    # ---- Begründung ----------------------------------------------------- #
    def _reasoning(self, product: Product, price: Price, demand: Demand, conf: float, evals: list[ProductEval],
                   warnings: list[str], evaluation_id: Optional[str]) -> str:
        if price.expected is None:
            return "Zu wenige passende Vergleichsangebote für eine Preisschätzung."
        n = sum(e.outcome.n_relevant for e in evals)
        sold = sum(1 for e in evals for c in e.outcome.used if c.sold)
        facts = (f"Produkt: {' '.join(x for x in (product.brand, product.model, product.variant) if x) or '-'}"
                 f"{' (Bündel)' if product.is_bundle else ''}, Zustand {product.condition}, Menge {product.quantity}\n"
                 f"Wiederverkaufspreis je Stück: {price.expected:.0f} € (Spanne {price.p25:.0f}–{price.p75:.0f} €), "
                 f"Grundlage: {price.basis}\n"
                 f"Vergleiche genutzt: {n}, davon verkauft/wahrscheinlich verkauft: {sold}\n"
                 f"Nachfrage: {demand.label or 'unbekannt'} (Score {demand.score if demand.score is not None else '-'}), "
                 f"aktive Angebote {demand.active_listings}, verkauft in 90 Tagen {demand.sold_90d}\n"
                 f"Sicherheit: {conf:.2f}\nHinweise: {'; '.join(warnings) or '-'}")
        try:
            c = self.steps.explain(facts, evaluation_id)
        except LLMInvalid:
            return self._template_reasoning(evals[0].outcome, demand)
        for w in c.warnings:
            if w not in warnings:
                warnings.append(w)
        return c.reasoning

    @staticmethod
    def _template_reasoning(outcome: PriceOutcome, demand: Demand, quick: bool = False) -> str:
        p = outcome.price
        if p.expected is None:
            return "Zu wenige passende Vergleichsangebote für eine Preisschätzung."
        basis = {"sold": "Verkaufspreisen", "asking": "Angebotspreisen", "mixed": "Verkaufs- und Angebotspreisen"}
        return (f"{'Schnellschätzung' if quick else 'Schätzung'} aus {outcome.n_relevant} Vergleichen "
                f"({basis.get(p.basis, 'Vergleichen')}): etwa {p.expected:.0f} € (Spanne {p.p25:.0f}–{p.p75:.0f} €). "
                f"Nachfrage {demand.label or 'unbekannt'}.")

    # ---- Hilfen --------------------------------------------------------- #
    def _sold_history(self, comps: list[Comparable], min_rel: float) -> Optional[bool]:
        src = self.sources.get("willhaben")
        check = getattr(src, "has_sold_history", None)
        if not check:
            return None
        mps = {c.marketplace_id for c in comps if c.source == "willhaben" and c.relevance >= min_rel
               and c.marketplace_id is not None}
        return check(mps)

    def _retry_allowed(self, req: EvaluationRequest) -> bool:
        if not self.cfg["retry_enabled"]:
            return False
        dl = ts(req.deadline) if req.deadline else None
        if dl is None:
            return True
        minutes = (dl - datetime.now(timezone.utc)).total_seconds() / 60
        return minutes >= float(self.cfg["retry_min_minutes_to_deadline"])

    def _status(self, n_relevant: int, warnings: list[str]) -> str:
        if n_relevant < int(self.cfg["min_comparables"]):
            if "wenige Vergleichsdaten" not in warnings:
                warnings.append("wenige Vergleichsdaten")
            return "insufficient_data"
        return "done"

    @staticmethod
    def _age_hours(used: list[Comparable]) -> Optional[float]:
        seen = [ts(c.seen_at) for c in used if c.seen_at and not c.sold]
        if not seen:
            return None
        newest = max(seen)
        return max(0.0, (datetime.now(timezone.utc) - newest).total_seconds() / 3600)

    def _result(self, product, price, by_source, demand, conf, comps, components, warnings, reasoning,
                model) -> Result:
        ranked = sorted((c for c in comps if c.used), key=lambda c: (-c.relevance, -c.weight))
        seen = [ts(c.seen_at) for c in comps if c.seen_at]
        return Result(product=product, price=price, by_source=by_source, demand=demand, confidence=conf,
                      comparables=[c.out() for c in ranked[: int(self.cfg["comparables_in_result"])]],
                      components=components, reasoning=reasoning, warnings=warnings,
                      data_as_of=max(seen).isoformat(timespec="seconds") if seen else None, model=model)


def run_and_store(pipeline: Pipeline, store: Store, evaluation: dict) -> EvalOutput:
    """Bewertung ausführen und die geprüften Vergleiche für `explain` speichern."""
    req = EvaluationRequest.model_validate(evaluation["request"])
    out = pipeline.run(req, evaluation["id"])
    for i, comps in enumerate(pipeline.captured):
        store.save_comparables(evaluation["id"], comps, i)
    return out
