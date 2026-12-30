"""REST API with simple telemetry. Start with: uvicorn nerre.api:app --port 8000"""
import json
import logging
import time
import uuid
from functools import lru_cache

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("nerre")
stats = {"requests": 0, "errors": 0, "latency_ms_total": 0.0}

app = FastAPI(title="Clinical NER and Relation Extraction", version="1.0")


@lru_cache(maxsize=1)
def pipeline():
    return Pipeline()


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class ExplainIn(TextIn):
    chemical_id: str
    disease_id: str


@app.middleware("http")
async def telemetry(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        ms = (time.perf_counter() - start) * 1000
        stats["requests"] += 1
        stats["errors"] += status >= 400
        stats["latency_ms_total"] += ms
        # the document text is never logged, since it may contain patient details
        log.info(json.dumps({"id": uuid.uuid4().hex[:8], "path": request.url.path,
                             "status": status, "latency_ms": round(ms, 1)}))


@app.get("/health")
def health():
    return {"status": "ok", "backend": pipeline().backend}


@app.post("/predict")
def predict(body: TextIn):
    return pipeline().run(body.text)


@app.post("/explain")
def explain(body: ExplainIn):
    result = pipeline().explain_relation(body.text, body.chemical_id, body.disease_id)
    return result or {"detail": "that pair was not found in the text"}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return "".join(f"nerre_{k} {v}\n" for k, v in stats.items())
