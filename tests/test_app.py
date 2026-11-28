"""HTTP-Schicht. Läuft nur, wenn FastAPI und httpx installiert sind (im Docker-Image der Fall)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import make_request  # noqa: E402
from preis_api.app import create_app  # noqa: E402
from preis_api.llm import FakeSteps  # noqa: E402
from preis_api.service import Services  # noqa: E402


@pytest.fixture
def client(cfg):
    return TestClient(create_app(cfg, Services(cfg, steps=FakeSteps(cfg))))


def test_auth_required(client):
    assert client.post("/v1/evaluations", json=make_request()).status_code == 401
    assert client.get("/health").status_code == 200


def test_post_and_get(client):
    h = {"Authorization": "Bearer testtoken"}
    r = client.post("/v1/evaluations", json=make_request(ext="x1"), headers=h)
    assert r.status_code == 202 and r.json()["status"] == "queued"
    eid = r.json()["id"]
    assert client.get(f"/v1/evaluations/{eid}", headers=h).json()["status"] == "queued"
    assert client.get("/v1/evaluations", params={"external_id": "x1"}, headers=h).json()["id"] == eid
    r = client.post("/v1/evaluations", json=make_request(ext="x2", mode="quick"), headers=h)
    assert r.status_code == 200 and r.json()["result"]["price"]["expected"]
    assert client.post("/v1/evaluations", json={"external_id": "bad"}, headers=h).status_code == 422
    assert client.get("/v1/evaluations/unbekannt", headers=h).status_code == 404
