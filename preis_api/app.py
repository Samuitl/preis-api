"""HTTP-Schnittstelle (FastAPI), Vertrag v1 – siehe PREIS-API-PLAN.md Abschnitt 7.

Endpunkte
  POST /v1/evaluations                         Auftrag anlegen (202) bzw. vorhandenes frisches Ergebnis (200);
                                               quick wird bei quick_sync sofort berechnet (200 mit Ergebnis)
  GET  /v1/evaluations/{id}                    Stand/Ergebnis (= Callback-Body)
  GET  /v1/evaluations?external_id=…           dasselbe über die external_id
  GET  /health                                 {"db", "willhaben", "llm", "ebay_api", "queue"} – ohne Token
Alle /v1-Endpunkte verlangen Authorization: Bearer <token>.
"""
from __future__ import annotations

import hmac
import logging
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__
from .config import load_config
from .service import Services

log = logging.getLogger("preis.api")


def create_app(cfg: Optional[dict] = None, services: Optional[Services] = None) -> FastAPI:
    cfg = cfg or load_config()
    svc = services or Services(cfg)
    token = cfg.get("api_token")
    if not token:
        log.warning("Kein api_token gesetzt – die API nimmt Anfragen OHNE Anmeldung an (nur für Tests!)")
    app = FastAPI(title="Aurena Preis-API", version=__version__)

    def auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not token:
            return
        given = (authorization or "").removeprefix("Bearer ").strip()
        if not given or not hmac.compare_digest(given, token):
            raise HTTPException(status_code=401, detail="ungültiges oder fehlendes Token")

    @app.post("/v1/evaluations", dependencies=[Depends(auth)])
    def post_evaluation(payload: dict):
        try:
            code, body = svc.submit(payload)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=e.errors(include_url=False, include_context=False))
        return JSONResponse(status_code=code, content=body)

    @app.get("/v1/evaluations/{eval_id}", dependencies=[Depends(auth)])
    def get_evaluation(eval_id: str):
        out = svc.get(eval_id)
        if out is None:
            raise HTTPException(status_code=404, detail="unbekannte id")
        return out

    @app.get("/v1/evaluations", dependencies=[Depends(auth)])
    def find_evaluation(external_id: str = Query(...)):
        out = svc.get_by_external(external_id)
        if out is None:
            raise HTTPException(status_code=404, detail="unbekannte external_id")
        return out

    @app.get("/health")
    def health():
        h = svc.health()
        return JSONResponse(status_code=200 if h["db"] == "ok" else 503, content=h)

    return app
