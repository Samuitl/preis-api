"""store, willhaben-Quelle, Pipeline, Service, Worker, Callbacks, LLM-Client."""
import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
import requests

from conftest import make_request
from preis_api.llm import FakeSteps, LLMClient, LLMInvalid, LLMUnavailable, NewQuery, StepA, StepA2, StepB
from preis_api.models import EvaluationRequest
from preis_api.pipeline import Pipeline, run_and_store
from preis_api.service import Services, sign
from preis_api.sources.willhaben import WillhabenSource, find_field, model_regex
from preis_api.store import Store
from preis_api.worker import Worker


def soon(minutes):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


# ---- Store ----------------------------------------------------------------- #
def test_store_idempotent_and_claim_order(cfg):
    st = Store(cfg)
    a, new_a = st.create({**make_request(ext="a"), "priority": 5, "deadline": soon(600)})
    _, again = st.create({**make_request(ext="a"), "priority": 5})
    assert new_a and not again
    st.create({**make_request(ext="b"), "priority": 5, "deadline": soon(60)})
    st.create({**make_request(ext="c"), "priority": 2})
    st.create({**make_request(ext="d", mode="quick"), "priority": 1})
    assert st.claim(["full"])["external_id"] == "c"          # Priorität zuerst
    assert st.claim(["full"])["external_id"] == "b"          # dann früheres Auktionsende
    assert st.claim(["full"])["external_id"] == "a"
    assert st.claim(["full"]) is None                        # quick nicht gewünscht
    ev = st.claim(["quick"])
    st.release(ev["id"], 0)
    assert st.get(ev["id"])["attempts"] == 0                 # kein Fehlversuch
    st.execute("UPDATE evaluations SET started_at = '2000-01-01T00:00:00+00:00' WHERE status = 'running'")
    assert st.requeue_stale(15) == 3


# ---- willhaben ------------------------------------------------------------- #
def test_model_regex_matches_spellings():
    import re
    rx = model_regex("dhr243")
    for t in ("makita dhr243", "dhr 243", "dhr-243", "dhr.243"):
        assert re.search(rx, t)


def test_willhaben_search(cfg):
    src = WillhabenSource(cfg)
    comps = src.search(["makita dhr243"])
    ids = {c.ref_id for c in comps}
    assert {"1", "2", "4", "5", "6"} <= ids
    assert "11" not in ids                                  # zu lange inaktiv
    assert "9" not in ids                                   # anderes Produkt
    by = {c.ref_id: c for c in comps}
    assert by["4"].sold and not by["1"].sold and by["4"].days_listed == pytest.approx(20, abs=0.1)
    assert by["1"].price_drops == 1
    assert by["2"].condition == "gebraucht"                  # aus ad_details
    assert src.search(["bohrhammer bosch"])[0].ref_id == "9"  # Wortsuche ohne Modellnummer


def test_enqueue_details(cfg):
    src = WillhabenSource(cfg)
    assert src.enqueue_details(["1", "2", "4"]) == 2         # 2 hat schon ad_details
    assert src.enqueue_details(["1"]) == 0                   # schon bestellt
    rows = sqlite3.connect(cfg["wh_db_path"]).execute("SELECT ad_id, priority FROM enrichment_tasks").fetchall()
    assert sorted(rows) == [(1, 1), (4, 1)]


def test_find_field():
    data = {"a": {"b": [{"name": "CONDITION", "values": ["Neu"]}]}, "x": {"y": "z"}}
    assert find_field(data, "CONDITION") == "Neu"
    assert find_field(data, "x.y") == "z"
    assert find_field(data, "nope") is None


# ---- Pipeline -------------------------------------------------------------- #
def pipe(cfg, steps=None):
    st = Store(cfg)
    return Pipeline(cfg, st, {"willhaben": WillhabenSource(cfg)}, steps or FakeSteps(cfg)), st


def test_quick(cfg):
    p, st = pipe(cfg)
    out = p.run(EvaluationRequest.model_validate(make_request(mode="quick")))
    r = out.result
    assert out.status == "done"
    assert 150 < r.price.expected < 300
    assert r.confidence <= cfg["quick_confidence_cap"]
    assert "Schnellbewertung ohne LLM" in r.warnings
    titles = [c.title for c in r.comparables]
    assert not any("Hülle" in t or "defekt" in t for t in titles)


def test_full_with_fake_llm(cfg):
    steps = FakeSteps(cfg)
    p, st = pipe(cfg, steps)
    ev, _ = st.create(make_request())
    out = run_and_store(p, st, ev)
    r = out.result
    assert out.status == "done"
    assert r.product.model == "DHR243" and r.product.condition == "gebraucht_gut"
    assert 150 < r.price.expected < 300 and r.price.basis == "mixed"
    assert r.demand.label is not None and r.demand.sold_90d >= 3
    assert steps.calls[0] == "A" and "B" in steps.calls and steps.calls[-1] == "C"
    saved = st.comparables_of(ev["id"])
    assert any(c["exclude_reason"] == "Ausreißer (IQR)" for c in saved)
    # Erkennung kommt beim zweiten Mal aus dem Cache
    steps.calls.clear()
    p.run(EvaluationRequest.model_validate(make_request()))
    assert "A" not in steps.calls
    # anderes Modell -> neue Erkennung, nicht der Cache des alten Modells
    other = FakeSteps(cfg)
    other.model_name = "echtes-modell"
    Pipeline(cfg, st, p.sources, other).run(EvaluationRequest.model_validate(make_request()))
    assert other.calls[0] == "A"


class NarrowSteps(FakeSteps):
    """Schritt A liefert absichtlich eine zu enge Suche; A2 muss in Runde 2 Treffer finden."""

    def identify(self, item, evaluation_id=None):
        self.calls.append("A")
        return StepA(brand="Makita", model="DHR243", variant="Set XL7", search_queries=["makita dhr243 xl7"],
                     condition="gebraucht", identification_confidence=0.8)

    def new_queries(self, spec, query_stats, reasons, evaluation_id=None):
        self.calls.append("A2")
        assert "makita dhr243 xl7" in query_stats
        return StepA2(new_queries=[NewQuery(query="makita dhr243 xl7", kind="broader"),   # schon gesucht -> raus
                                   NewQuery(query="dhr243", kind="broader")])

    def judge(self, spec, candidates, evaluation_id=None):
        self.calls.append("B")
        spec2 = spec.model_copy(update={"variant": None})
        return FakeSteps.judge(self, spec2, candidates)


def test_retry_round_finds_matches(cfg):
    p, st = pipe(cfg, NarrowSteps(cfg))
    out = p.run(EvaluationRequest.model_validate(make_request()))
    assert out.retry_used and "A2" in p.steps.calls
    assert "Zusatzrunde: breitere Suche" in out.result.warnings
    assert out.status == "done" and out.result.price.expected


def test_retry_skipped_near_deadline(cfg):
    p, st = pipe(cfg, NarrowSteps(cfg))
    out = p.run(EvaluationRequest.model_validate({**make_request(), "deadline": soon(5)}))
    assert not out.retry_used and out.status == "insufficient_data"
    assert any("übersprungen" in w for w in out.result.warnings)


def test_bundle(cfg):
    p, st = pipe(cfg)
    out = p.run(EvaluationRequest.model_validate(make_request(title="Canon EOS 80D + Canon EF 50mm 1.8 STM")))
    r = out.result
    assert r.product.is_bundle and len(r.components) == 2
    assert not r.price.per_unit
    parts = sum(c.price.expected for c in r.components)
    assert r.price.expected == pytest.approx(parts)
    assert 400 < r.price.expected < 650


def test_invalid_llm_answers_fall_back(cfg):
    class Broken(FakeSteps):
        def identify(self, item, evaluation_id=None):
            raise LLMInvalid("kaputt")

        def judge(self, spec, candidates, evaluation_id=None):
            raise LLMInvalid("kaputt")

        def explain(self, facts, evaluation_id=None):
            raise LLMInvalid("kaputt")

    p, _ = pipe(cfg, Broken(cfg))
    out = p.run(EvaluationRequest.model_validate(make_request()))
    assert out.result.price.expected and out.result.product.identification_confidence == 0.3
    assert any("Regeln" in w for w in out.result.warnings)


def test_insufficient_data(cfg):
    p, _ = pipe(cfg)
    out = p.run(EvaluationRequest.model_validate(make_request(title="Gibtsnicht XQ9999 Gerät")))
    assert out.status == "insufficient_data" and out.result.price.expected is None


# ---- Service --------------------------------------------------------------- #
def test_service_submit(cfg):
    svc = Services(cfg, steps=FakeSteps(cfg))
    code, body = svc.submit(make_request(mode="quick", ext="q1"))
    assert code == 200 and body["status"] == "done" and body["result"]["price"]["expected"]
    code2, body2 = svc.submit(make_request(mode="quick", ext="q1"))
    assert code2 == 200 and body2["id"] == body["id"]        # frisches Ergebnis
    code, body = svc.submit({**make_request(ext="f1"), "callback_url": "http://kopf:8080/cb"})
    assert code == 202 and body["status"] == "queued"
    code, again = svc.submit(make_request(ext="f1"))
    assert code == 202 and again["id"] == body["id"]
    h = svc.health()
    assert h["db"] == "ok" and h["willhaben"] == "ok" and h["llm"] == "down"   # Worker hat LLM noch nicht geprüft
    with pytest.raises(Exception):
        svc.submit({"external_id": "x", "item": {"source_id": "1"}})          # Titel fehlt


def test_service_requeues_failed(cfg):
    svc = Services(cfg, steps=FakeSteps(cfg))
    _, body = svc.submit(make_request(ext="f2"))
    svc.store.finish(body["id"], "failed", None, "Test")
    code, again = svc.submit(make_request(ext="f2"))
    assert code == 202 and again["id"] == body["id"] and svc.store.get(body["id"])["status"] == "queued"


# ---- Worker + Callback ------------------------------------------------------ #
class FakeSession:
    def __init__(self, status=200):
        self.status, self.posts = status, []

    def post(self, url, data=None, headers=None, timeout=None):
        self.posts.append((url, data, headers))
        r = requests.Response()
        r.status_code = self.status
        r._content = b"ok"
        return r


def test_worker_processes_and_calls_back(cfg):
    sess = FakeSession()
    w = Worker(cfg, steps=FakeSteps(cfg), session=sess)
    ev, _ = w.store.create({**make_request(ext="w1"), "callback_url": "http://kopf:8080/cb"})
    assert w.process_one()
    assert w.store.get(ev["id"])["status"] == "done"
    assert w.send_callbacks() == 1
    url, body, headers = sess.posts[0]
    expected = "sha256=" + hmac.new(b"geheim", body, hashlib.sha256).hexdigest()
    assert headers["X-Signature"] == expected == sign("geheim", body)
    assert json.loads(body)["result"]["price"]["expected"]
    assert w.store.get(ev["id"])["callback_status"] == "sent"


def test_callback_retries_then_fails(cfg):
    cfg["callback_max_attempts"] = 2
    cfg["callback_base_wait_s"] = 0
    sess = FakeSession(status=500)
    w = Worker(cfg, steps=FakeSteps(cfg), session=sess)
    ev, _ = w.store.create({**make_request(ext="w2", mode="quick"), "callback_url": "http://kopf/cb"})
    w.process_one()
    w.send_callbacks()
    assert w.store.get(ev["id"])["callback_status"] == "pending"
    w.send_callbacks()
    assert w.store.get(ev["id"])["callback_status"] == "failed"


def test_worker_llm_down(cfg):
    w = Worker(cfg, steps=FakeSteps(cfg, healthy=False), session=FakeSession())
    full, _ = w.store.create(make_request(ext="d1"))
    quick, _ = w.store.create(make_request(ext="d2", mode="quick"))
    assert w.process_one()                                   # nimmt nur quick
    assert w.store.get(quick["id"])["status"] == "done"
    assert not w.process_one()
    assert w.store.get(full["id"])["status"] == "queued"


def test_worker_llm_breaks_mid_run(cfg):
    class Flaky(FakeSteps):
        def judge(self, *a, **kw):
            raise LLMUnavailable("Timeout")

    w = Worker(cfg, steps=Flaky(cfg), session=FakeSession())
    ev, _ = w.store.create(make_request(ext="d3"))
    w.process_one()
    row = w.store.get(ev["id"])
    assert row["status"] == "queued" and row["attempts"] == 0 and row["next_try_at"]


# ---- LLM-Client ------------------------------------------------------------- #
class FakeHTTP:
    def __init__(self, answers):
        self.answers, self.bodies = list(answers), []
        self.headers = {}

    def post(self, url, json=None, timeout=None, allow_redirects=True):
        assert allow_redirects is False                       # Proxy-Login-Seiten nie folgen
        self.bodies.append(json)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        r = requests.Response()
        r.status_code = 200
        r._content = __import__("json").dumps({"message": {"content": a}, "prompt_eval_count": 10,
                                               "eval_count": 5}).encode()
        return r


def test_llm_client_retries_invalid_then_ok(cfg):
    cfg.update(llm_api="ollama", llm_model="m")
    logged = []
    c = LLMClient(cfg, lambda *a: logged.append(a))
    c.session = FakeHTTP(["kein json", '```json\n{"items": [{"id": 1, "relevance": 0.9}]}\n```'])
    res = c.chat_json("B", "sys", "user", StepB, "e1")
    assert res.items[0].id == "1"
    assert len(c.session.bodies) == 2 and c.session.bodies[0]["options"]["num_ctx"] == cfg["llm_num_ctx"]
    assert "format" in c.session.bodies[0]
    assert [x[-2] for x in logged] == [False, True]


def test_llm_client_gives_up_and_unavailable(cfg):
    cfg.update(llm_api="ollama")
    c = LLMClient(cfg)
    c.session = FakeHTTP(["{}", "{}"])
    with pytest.raises(LLMInvalid):
        c.chat_json("B", "s", "u", StepB)
    c.session = FakeHTTP([requests.ConnectionError("weg")])
    with pytest.raises(LLMUnavailable):
        c.chat_json("B", "s", "u", StepB)


# ---- Reverse-Proxy (Pangolin) ------------------------------------------------ #
def raw_response(status, body=b"", headers=None):
    r = requests.Response()
    r.status_code = status
    r._content = body
    r.headers.update(headers or {})
    return r


class ProxyHTTP:
    def __init__(self, response):
        self.response, self.headers, self.verify, self.trust_env = response, {}, True, False

    def post(self, url, json=None, timeout=None, allow_redirects=True):
        return self.response

    def get(self, url, timeout=None, allow_redirects=True):
        return self.response


def test_headers_optional_and_from_file(cfg, tmp_path):
    from preis_api.config import llm_headers
    cfg.update(llm_api="ollama")
    assert llm_headers(cfg) == {}                              # Standard: keine Header
    assert "Authorization" not in LLMClient(cfg).session.headers
    secret = tmp_path / "tok"
    secret.write_text("geheim-id\n")
    hfile = tmp_path / "llm_headers.txt"
    hfile.write_text("# Kommentar\nP-Access-Token: abc:def\n\nAuthorization: Basic dXNlcjpwdw==\n")
    cfg.update(llm_headers_file=str(hfile), llm_extra_headers={"P-Access-Token-Id": f"file:{secret}"})
    c = LLMClient(cfg)
    assert c.session.headers["P-Access-Token"] == "abc:def"     # ":" im Wert bleibt erhalten
    assert c.session.headers["P-Access-Token-Id"] == "geheim-id"
    assert c.session.headers["Authorization"].startswith("Basic ")
    assert c.header_names == ["Authorization", "P-Access-Token", "P-Access-Token-Id"]
    cfg["llm_headers_file"] = str(tmp_path / "gibtsnicht.txt")  # fehlende Datei = keine Header aus Datei
    assert "P-Access-Token" not in llm_headers(cfg)


def test_bad_header_file(cfg, tmp_path):
    from preis_api.config import llm_headers
    f = tmp_path / "h.txt"
    f.write_text("ohne doppelpunkt\n")
    cfg["llm_headers_file"] = str(f)
    with pytest.raises(SystemExit):
        llm_headers(cfg)


@pytest.mark.parametrize("resp", [
    raw_response(302, headers={"Location": "https://pangolin.example/auth/resource/1"}),
    raw_response(401, b"unauthorized"),
    raw_response(403, b"forbidden"),
    raw_response(200, b"<html>Login</html>", {"Content-Type": "text/html; charset=utf-8"}),
])
def test_proxy_rejection_is_unavailable_not_invalid(cfg, resp):
    cfg.update(llm_api="ollama", llm_model="m")
    c = LLMClient(cfg)
    c.session = ProxyHTTP(resp)
    with pytest.raises(LLMUnavailable) as e:                    # Auftrag wartet, statt fehlzuschlagen
        c.chat_json("B", "s", "u", StepB)
    assert "Header/Token" in str(e.value)
    ok, info = c.ping()
    assert not ok and "Header/Token" in info


def test_ping_openai_compatible(cfg):
    cfg.update(llm_api="openai", llm_model="qwen")
    c = LLMClient(cfg)
    c.session = ProxyHTTP(raw_response(200, b'{"data": [{"id": "qwen"}, {"id": "llama"}]}',
                                       {"Content-Type": "application/json"}))
    assert c.ping()[0]
    cfg["llm_model"] = "fehlt"
    c2 = LLMClient(cfg)
    c2.session = c.session
    assert not c2.ping()[0]


# ---- Vorfilter im Modus full: nur Eindeutiges vor dem LLM ---------------------- #
class RecordingSteps(FakeSteps):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.seen: list[str] = []

    def identify(self, item, evaluation_id=None):
        return StepA(brand="Apple", model="iPhone 13", variant="128GB", search_queries=["apple iphone 13"],
                     exclude_words=["tasche", "hülle"], condition="gebraucht", identification_confidence=0.9)

    def judge(self, spec, candidates, evaluation_id=None):
        self.seen += [c.title for c in candidates]
        return super().judge(spec, candidates, evaluation_id)


def _iphone_db(cfg):
    conn = sqlite3.connect(cfg["wh_db_path"])
    rows = [(101, "Apple iPhone 13 128GB Pink, Tasche dabei", 240), (102, "Apple iPhone 13 128GB blau", 250),
            (103, "Suche Apple iPhone 13", 200), (104, "Panzerglas für Apple iPhone 13", 8),
            (105, "Apple iPhone 13 128GB schwarz", 230), (106, "Apple iPhone 13 128 GB weiß", 245)]
    now = datetime.now(timezone.utc).isoformat()
    for ad_id, title, price in rows:
        conn.execute("INSERT INTO ads (id, marketplace_id, url, title, price, is_active, first_seen_at, last_seen_at) "
                     "VALUES (?, 300, 'u', ?, ?, 1, ?, ?)", (ad_id, title, price, now, now))
    conn.commit()


def test_full_light_prefilter_lets_llm_decide(cfg):
    _iphone_db(cfg)
    steps = RecordingSteps(cfg)
    p, _ = pipe(cfg, steps)
    p.run(EvaluationRequest.model_validate(make_request(title="Apple iPhone 13 128GB")))
    assert "Apple iPhone 13 128GB Pink, Tasche dabei" in steps.seen      # strenge Regel hätte es verworfen
    assert "Suche Apple iPhone 13" not in steps.seen                     # Gesuch: eindeutig
    assert "Panzerglas für Apple iPhone 13" not in steps.seen            # Zubehör "für …": eindeutig


def test_full_strict_prefilter(cfg):
    _iphone_db(cfg)
    cfg["full_prefilter"] = "strict"
    steps = RecordingSteps(cfg)
    p, _ = pipe(cfg, steps)
    p.run(EvaluationRequest.model_validate(make_request(title="Apple iPhone 13 128GB")))
    assert "Apple iPhone 13 128GB Pink, Tasche dabei" not in steps.seen
    assert "Apple iPhone 13 128GB blau" in steps.seen
