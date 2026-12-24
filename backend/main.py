"""PIXEL AUTOPSY API.

Run:  uvicorn backend.main:app --host 127.0.0.1 --port 8000
There is no user authentication: keep it bound to localhost, or put it behind an
authenticating reverse proxy.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import config
from .forensics import evidence, pipeline, probe, reference, report_pdf

app = FastAPI(title="PIXEL AUTOPSY", version=config.ENGINE_VERSION)
# rejects DNS-rebinding requests to a localhost instance
app.add_middleware(TrustedHostMiddleware,
                   allowed_hosts=os.getenv("PA_ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(","))
_slots = asyncio.Semaphore(2)  # analyses are memory hungry


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(evidence.EvidenceError)
async def evidence_error(_: Request, exc: evidence.EvidenceError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.post("/api/evidence")
async def upload(file: UploadFile = File(...), investigator: str = Form(...)):
    """Hash, isolate and lock. Analysis is a separate call so hashes show at once."""
    return await run_in_threadpool(evidence.ingest, file.file, file.filename or "unnamed", investigator)


@app.post("/api/evidence/{evidence_id}/analyze")
async def analyze(evidence_id: str):
    async with _slots:
        return await run_in_threadpool(pipeline.analyze_case, evidence_id)


_stream_slots = threading.Semaphore(2)


@app.post("/api/evidence/{evidence_id}/analyze-stream")
def analyze_stream(evidence_id: str):
    """Newline-delimited JSON: one event per finished layer, then the full result."""
    evidence.load_record(evidence_id)
    events: queue.Queue = queue.Queue()

    def work():
        try:
            with _stream_slots:
                result = pipeline.analyze_case(evidence_id, lambda l: events.put(
                    {"layer": l.id, "status": l.status, "level": l.level, "score": l.score, "ms": l.metrics.get("elapsed_ms")}))
            events.put({"result": result})
        except evidence.EvidenceError as exc:
            events.put({"error": str(exc)})
        except Exception as exc:
            events.put({"error": f"Analysis failed: {type(exc).__name__}"})
        events.put(None)

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


class Region(BaseModel):
    x: int
    y: int
    w: int
    h: int
    note: str = ""


@app.post("/api/evidence/{evidence_id}/probe")
def probe_region(evidence_id: str, region: Region):
    return probe.probe(evidence_id, region.x, region.y, region.w, region.h, region.note)


@app.post("/api/evidence/{evidence_id}/reference")
def compare_reference(evidence_id: str, files: list[UploadFile] = File(...)):
    refs, total = [], 0
    for f in files[:61]:
        data = f.file.read(config.MAX_UPLOAD_BYTES + 1)
        total += len(data)
        if total > config.MAX_UPLOAD_BYTES:
            raise evidence.EvidenceError("References exceed the upload limit.")
        refs.append((f.filename or "reference", data))
    return reference.compare(evidence_id, refs)


@app.get("/api/benchmark")
def benchmark():
    if not config.BENCHMARK_PATH.is_file():
        return {"layers": []}
    return json.loads(config.BENCHMARK_PATH.read_text("utf-8"))


@app.get("/api/cases")
def cases():
    """Most recent evidence first."""
    out = []
    if config.DATA_DIR.is_dir():
        for d in config.DATA_DIR.iterdir():
            if not evidence.ID_RE.match(d.name) or not (d / "result.json").is_file():
                continue
            res = json.loads((d / "result.json").read_text("utf-8"))
            rec = res["evidence"]
            out.append({"evidence_id": d.name, "file_name": rec["file_name"], "received_utc": rec["received_utc"],
                        "verdict": res["verdict"]["key"], "score": res["verdict"]["indicator_score"]})
    return sorted(out, key=lambda c: c["received_utc"], reverse=True)[:30]


@app.get("/api/evidence/{evidence_id}/result")
def stored_result(evidence_id: str):
    path = evidence.case_dir(evidence_id) / "result.json"
    if not path.is_file():
        raise evidence.EvidenceError("No analysis stored for this evidence.")
    logged = [e["details"]["result_sha256"] for e in evidence.read_log(evidence_id)
              if e["action"] == "ANALYSIS_COMPLETED"]
    if not logged or logged[-1] != evidence.hash_file(path)[0]:
        raise evidence.EvidenceError("INTEGRITY FAILURE: stored results do not match the custody log.")
    result = json.loads(path.read_text("utf-8"))
    result["integrity"] = evidence.verify(evidence_id, "case reopened")
    return result


@app.get("/api/evidence/{evidence_id}/verify")
async def verify(evidence_id: str):
    return await run_in_threadpool(evidence.verify, evidence_id, "manual check")


@app.get("/api/evidence/{evidence_id}/custody")
async def custody(evidence_id: str):
    return {"record": evidence.load_record(evidence_id), "log": evidence.read_log(evidence_id)}


@app.get("/api/evidence/{evidence_id}/report.pdf")
async def report(evidence_id: str):
    try:
        pdf = await run_in_threadpool(report_pdf.build, evidence_id)
    except evidence.EvidenceError:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Report generation failed: {type(exc).__name__}") from exc
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{evidence_id}.pdf"'})


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
