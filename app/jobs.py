"""Background CSV correction jobs for the API.

A job is created from an uploaded CSV, runs in its own thread through `BatchRunner` (pipelined,
all CPU cores), writes its output CSV to `<output_dir>/<job id>.csv` as chunks finish and keeps the
compact rows in memory for the UI preview. Up to `max_concurrent_jobs` jobs run at the same time;
more wait in the queue. They share the model, so concurrent jobs take turns per model call.
"""

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from src.batch import BatchRunner, Cancelled, CsvInput, CsvWriter, Progress
from src.pipeline import AddressCorrector

logger = logging.getLogger("api.jobs")
MAX_KEPT_JOBS = 50


class Job:
    def __init__(self, filename: str, source: CsvInput, output_dir: Path, details: bool,
                 n_results: int | None, padding: int | None):
        self.id = uuid.uuid4().hex[:12]
        self.filename = filename
        self.source = source
        self.output_path = output_dir / f"{self.id}.csv"
        self.details = details
        self.n_results = n_results
        self.padding = padding
        self.status = "queued"  # queued | running | done | failed | cancelled
        self.error: str | None = None
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: str | None = None
        self.progress = Progress(total=len(source.rows))
        self.rows: list[dict] = []
        self.cancel = threading.Event()
        self.lock = threading.Lock()

    def info(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "filename": self.filename,
                "status": self.status,
                "error": self.error,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "id_column": self.source.id_column,
                "address_column": self.source.address_column,
                "details": self.details,
                "progress": self.progress.as_dict(),
                "download_ready": self.status == "done",
            }

    def page(self, offset: int, limit: int, status: str | None = None) -> dict:
        with self.lock:
            rows = self.rows if not status else [row for row in self.rows if row["status"] == status]
            return {"total": len(rows), "offset": offset, "rows": rows[offset:offset + limit]}


class JobManager:
    def __init__(self, output_dir: Path, max_concurrent: int):
        self.output_dir = output_dir
        self.jobs: dict[str, Job] = {}
        self.executor = ThreadPoolExecutor(max_workers=max(1, max_concurrent), thread_name_prefix="csv-job")
        self.lock = threading.Lock()

    def submit(self, corrector: AddressCorrector, filename: str, source: CsvInput, details: bool,
               n_results: int | None, padding: int | None, chunk_size: int | None) -> Job:
        job = Job(filename, source, self.output_dir, details, n_results, padding)
        with self.lock:
            self.jobs[job.id] = job
            self._trim()
        self.executor.submit(self._run, corrector, job, chunk_size)
        logger.info("Queued CSV job %s (%s, %d rows)", job.id, filename, len(source.rows))
        return job

    def _run(self, corrector: AddressCorrector, job: Job, chunk_size: int | None) -> None:
        if job.cancel.is_set():
            return
        with job.lock:
            job.status = "running"
            job.progress = Progress(total=len(job.source.rows))
        logger.info("CSV job %s started (%d rows)", job.id, len(job.source.rows))
        runner = BatchRunner(corrector, chunk_size, job.n_results, job.padding)
        try:
            with CsvWriter(job.output_path, job.source, job.details) as writer:
                def on_rows(rows: list[dict], progress: Progress) -> None:
                    writer.write(rows)
                    with job.lock:
                        job.rows.extend(rows)
                        job.progress = progress
                    logger.info("CSV job %s: %d/%d rows (%.1f rows/s, %d failed)", job.id, progress.done,
                                progress.total, progress.rate, progress.failed)

                progress = runner.run(job.source.rows, on_rows, job.cancel)
            with job.lock:
                job.progress, job.status = progress, "done"
            logger.info("CSV job %s finished: %d rows in %.1f s (%d success, %d partial, %d failed)", job.id,
                        progress.done, progress.elapsed, progress.success, progress.partial, progress.failed)
        except Cancelled:
            with job.lock:
                job.status = "cancelled"
            logger.info("CSV job %s cancelled", job.id)
        except Exception as exc:
            logger.exception("CSV job %s failed", job.id)
            with job.lock:
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            with job.lock:
                job.progress.finished = job.progress.finished or time.perf_counter()
                job.finished_at = datetime.now().isoformat(timespec="seconds")

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        return [job.info() for job in reversed(list(self.jobs.values()))]

    def cancel(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        if job:
            job.cancel.set()
            with job.lock:
                if job.status == "queued":
                    job.status = "cancelled"
        return job

    def delete(self, job_id: str) -> bool:
        job = self.cancel(job_id)
        if not job:
            return False
        with self.lock:
            self.jobs.pop(job_id, None)
        if job.status not in ("queued", "running"):
            job.output_path.unlink(missing_ok=True)
        return True

    def _trim(self) -> None:
        # Forget the oldest finished jobs (and their files) beyond MAX_KEPT_JOBS
        finished = [job for job in self.jobs.values() if job.status in ("done", "failed", "cancelled")]
        for job in finished[:max(0, len(self.jobs) - MAX_KEPT_JOBS)]:
            self.jobs.pop(job.id, None)
            job.output_path.unlink(missing_ok=True)

    def shutdown(self) -> None:
        for job in self.jobs.values():
            job.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
