import json
import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from shopsense import ChatError, ask
from src.shopsense.safety import QuotaExceeded
from src.shopsense.service import (
    Compare,
    Query,
    Similar,
    Stats,
    Strict,
    citations,
    dispatch,
)

app = FastAPI(title="ShopSense AI")
logger = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(
        json.dumps(
            dict(
                route=request.scope.get("route").path
                if request.scope.get("route")
                else "unknown",
                status=response.status_code,
                ms=round(1000 * (time.perf_counter() - start), 2),
            )
        )
    )
    return response


@app.exception_handler(QuotaExceeded)
async def exhausted(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=429)


@app.exception_handler(RuntimeError)
async def unavailable(request, exc):
    return JSONResponse({"detail": "Retrieval resources unavailable"}, status_code=503)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(body: Query):
    return dispatch("search_products", body.model_dump())


@app.post("/compare")
def compare(body: Compare):
    if len(set(body.asins)) != len(body.asins):
        raise HTTPException(422, "Duplicate ASIN")
    return dispatch("compare_products", body.model_dump())


@app.post("/recommend")
def recommend(body: Similar):
    return dispatch("find_similar_products", body.model_dump())


@app.post("/statistics")
def statistics(body: Stats):
    return dispatch("get_category_statistics", body.model_dump())


class Question(Strict):
    language: Literal["en", "de"] = "en"
    explain: bool = False
    prompt: str = Field(min_length=1, max_length=800)


@app.post("/ask")
def assistant(body: Question):
    try:
        _, answer, items, trace = ask(
            body.prompt, [], None, None, language=body.language, explain=body.explain
        )
        return dict(answer=answer, items=items, citations=citations(items), trace=trace)
    except ChatError as exc:
        raise HTTPException(
            429 if "rate limit" in str(exc) else 503, str(exc)
        ) from None
