"""FastAPI service for the embedding-based address corrector.

Run from the project root:
    uvicorn app.main:app --port 8001
"""

import json
import logging
import queue
import threading
from contextlib import asynccontextmanager
from datetime import datetime

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from src import AddressCorrector, Trace, get_settings
from src.batch import decode, parse_csv
from src.log_buffer import memory_handler, setup_logging
from src.rerank import shutdown_pool

from .jobs import JobManager
from .schemas import BatchRequest, CorrectRequest, IngestRequest

logger = logging.getLogger("api")
settings = get_settings()


class Engine:
    """Holds the corrector, which loads in a background thread so the API (and its logs) is up immediately."""

    def __init__(self):
        self.status = "loading"
        self.error: str | None = None
        self.corrector: AddressCorrector | None = None
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.ready_at: str | None = None
        self.startup_trace = Trace()

    def load(self) -> None:
        try:
            self.corrector = AddressCorrector.from_settings(settings, self.startup_trace)
            self.status = "ready"
            self.ready_at = datetime.now().isoformat(timespec="seconds")
            self.startup_trace.log("startup", "Address corrector is ready", level="success")
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to initialise the address corrector")
            self.startup_trace.log("startup", f"Startup failed: {self.error}", level="error")

    def require(self) -> AddressCorrector:
        if self.status == "error":
            raise HTTPException(503, f"Address corrector failed to start: {self.error}")
        if self.corrector is None:
            raise HTTPException(503, "Address corrector is still loading the embedding model, try again shortly")
        return self.corrector


engine = Engine()
jobs = JobManager(settings.output_dir, settings.max_concurrent_jobs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting address corrector API (model=%s, chroma=%s)", settings.model_name, settings.chroma_path)
    threading.Thread(target=engine.load, name="engine-loader", daemon=True).start()
    yield
    jobs.shutdown()
    shutdown_pool()


app = FastAPI(
    title="Embedding-based Address Corrector",
    description="Corrects district, thana and post office names of Bangla addresses and extracts their post code "
                "(4 Bangla digits taken from the address text) "
                "using BGE-M3 embeddings, ChromaDB vector search (thana and post office search filtered by the "
                "corrected district) and character n-gram sliding re-ranking. Single addresses, JSON batches and "
                "CSV jobs (asynchronous, several at once).",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    corrector = engine.corrector
    return {
        "status": engine.status,
        "error": engine.error,
        "model": settings.model_name,
        "device": corrector.embedder.device if corrector else None,
        "dimension": corrector.embedder.dimension if corrector else None,
        "chroma_path": str(settings.chroma_path),
        "defaults": {"n_results": settings.n_results, "padding": settings.padding,
                     "sliding_weight": settings.sliding_weight, "similarity_weight": settings.similarity_weight,
                     "fallback_min_coverage": settings.fallback_min_coverage},
        "performance": {"threads": corrector.embedder.threads if corrector else settings.threads,
                        "rerank_workers": settings.rerank_workers, "embed_batch_size": settings.embed_batch_size,
                        "chunk_size": settings.chunk_size, "max_concurrent_jobs": settings.max_concurrent_jobs,
                        "max_upload_mb": settings.max_upload_mb,
                        "cache": corrector.embedder.cache_info() if corrector else None},
        "started_at": engine.started_at,
        "ready_at": engine.ready_at,
        "collections": corrector.store.stats() if corrector else [],
    }


@app.get("/api/startup-logs")
def startup_logs():
    return {"status": engine.status, "logs": engine.startup_trace.events}


@app.get("/api/locations")
def locations():
    # `records` carries per-record metadata, e.g. each thana's / post office's district (used to filter their search)
    return [
        {
            "collection": spec.collection,
            "label": spec.label,
            "title": spec.title,
            "filter_by": spec.filter_by,
            "values": spec.unique_values,
            "records": [{"name": r.name, **dict(r.metadata)} for r in spec.unique_records],
        }
        for spec in engine.require().fields
    ]


@app.post("/api/correct")
def correct(request: CorrectRequest):
    corrector = engine.require()
    return corrector.correct(request.address, n_results=request.n_results, padding=request.padding)


@app.post("/api/correct/stream")
def correct_stream(request: CorrectRequest):
    """Same as /api/correct, but streams every log event as NDJSON while the pipeline runs.

    Lines are {"type": "log", "event": {...}}, then one {"type": "result", "result": {...}}
    or {"type": "error", "detail": "..."}.
    """
    corrector = engine.require()
    events: queue.Queue = queue.Queue()

    def run():
        try:
            trace = Trace(sink=lambda event: events.put({"type": "log", "event": event}))
            result = corrector.correct(request.address, n_results=request.n_results,
                                       padding=request.padding, trace=trace)
            events.put({"type": "result", "result": result})
        except Exception as exc:
            logger.exception("Correction failed")
            events.put({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})
        finally:
            events.put(None)

    threading.Thread(target=run, daemon=True).start()

    def stream():
        while (item := events.get()) is not None:
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/correct/batch")
def correct_batch(request: BatchRequest):
    """Corrects a list of addresses in one pipelined batch; returns one compact row per address, in order."""
    corrector = engine.require()
    rows = corrector.correct_many(request.addresses, n_results=request.n_results, padding=request.padding,
                                  details=False)
    counts = {status: sum(row["status"] == status for row in rows) for status in ("success", "partial", "failed")}
    return {"count": len(rows), **counts, "rows": rows}


# ---------- CSV jobs ----------

@app.post("/api/jobs", status_code=201)
async def create_job(
    request: Request,
    filename: str = Query("addresses.csv", max_length=255),
    details: bool = Query(False, description="also write corrected_address, missing, scores, ... columns"),
    id_column: str | None = Query(None),
    address_column: str | None = Query(None),
    n_results: int | None = Query(None, ge=1, le=100),
    padding: int | None = Query(None, ge=0, le=20),
):
    """Starts an asynchronous CSV job. The request body is the CSV file itself (id and address columns).
    Several jobs can run at once; poll GET /api/jobs/{id}, then download GET /api/jobs/{id}/download."""
    corrector = engine.require()
    body = await request.body()
    if len(body) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"The CSV is larger than {settings.max_upload_mb} MB")
    try:
        source = await run_in_threadpool(lambda: parse_csv(decode(body), id_column, address_column))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if not source.rows:
        raise HTTPException(400, "The CSV has no data rows")
    job = jobs.submit(corrector, Path(filename).name, source, details, n_results, padding, None)
    return job.info()


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": jobs.list()}


def _job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"No job {job_id}")
    return job


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return _job(job_id).info()


@app.get("/api/jobs/{job_id}/rows")
def job_rows(job_id: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
             status: str | None = Query(None, pattern="^(success|partial|failed)$")):
    return _job(job_id).page(offset, limit, status)


@app.get("/api/jobs/{job_id}/download")
def job_download(job_id: str):
    job = _job(job_id)
    if job.status != "done" or not job.output_path.exists():
        raise HTTPException(409, f"Job {job_id} is {job.status}; the CSV is ready when it is done")
    return FileResponse(job.output_path, media_type="text/csv; charset=utf-8",
                        filename=f"{Path(job.filename).stem}_corrected.csv")


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    _job(job_id)
    return jobs.cancel(job_id).info()


@app.delete("/api/jobs/{job_id}")
def job_delete(job_id: str):
    if not jobs.delete(job_id):
        raise HTTPException(404, f"No job {job_id}")
    return {"deleted": job_id}


@app.post("/api/ingest")
def ingest(request: IngestRequest):
    corrector = engine.require()
    result = corrector.reingest(Trace(), force=request.force)
    result["collections_status"] = corrector.store.stats()
    return result


@app.get("/api/logs")
def server_logs(after_id: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=2000)):
    return {"last_id": memory_handler.last_id, "logs": memory_handler.since(after_id, limit)}
