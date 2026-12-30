"""Batch / CSV correction.

Input: a CSV with an id column and an address column, e.g.

    id,address
    1,"ঠিকানা: গ্রাম/রাস্তা: ..., ডাকঘর: ধুমঘাট - ৯৪৫০, শ্যামগর, সাতক্ষরা"

Columns are found by name (id / add_id / ... and address / addresses / ঠিকানা / ...); without a match the
first column is the id and the second the address. Output: the input id and address columns plus
district, thana, post_office, post_code and status. status is "success" when all four values came
from the address, "partial" when all four are filled but the post office is the thana's name or the post
code comes from the reference data, else "failed" (empty cells are the values that were not found).
`details=True` adds the corrected address, the missing fields, the fallbacks used, best guesses and scores.

Speed: rows are processed in chunks through a two-stage pipeline. One thread extracts and embeds
chunk k+1 (the model already uses every CPU core) while chunk k is searched, re-ranked (spread over
processes) and written out. See AddressCorrector.prepare / resolve.
"""

import codecs
import csv
import io
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import OUTPUT_FIELDS, AddressCorrector

logger = logging.getLogger("address_corrector.batch")

ID_NAMES = ("id", "add_id", "address_id", "addr_id", "sl", "serial", "no", "row_id", "আইডি")
ADDRESS_NAMES = ("address", "addresses", "full_address", "raw_address", "input_address", "ঠিকানা")
DETAIL_COLUMNS = ("corrected_address", "missing", "fallbacks", "best_guess", "district_score",
                  "thana_score", "post_office_score", "error")


@dataclass
class CsvInput:
    id_column: str
    address_column: str
    rows: list[tuple[str, str]]  # (id, address)
    skipped: int = 0  # blank lines


def _norm(name: str) -> str:
    return name.strip().lstrip("﻿").lower().replace(" ", "_")


def decode(data: bytes) -> str:
    # UTF-8 (with or without BOM, as Excel's "CSV UTF-8" writes it) or UTF-16 with a BOM
    if data[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("The CSV is not UTF-8 encoded; save it as 'CSV UTF-8' and try again") from None


def parse_csv(text: str, id_column: str | None = None, address_column: str | None = None) -> CsvInput:
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    records = [row for row in reader]
    blank = sum(1 for row in records if not any(cell.strip() for cell in row))
    records = [row for row in records if any(cell.strip() for cell in row)]
    if not records:
        raise ValueError("The CSV is empty")

    header = [_norm(cell) for cell in records[0]]
    wanted = {_norm(name) for name in (id_column, address_column) if name}
    has_header = bool(wanted & set(header)) or any(name in header for name in ID_NAMES + ADDRESS_NAMES)
    if (id_column or address_column) and not has_header:
        raise ValueError(f"Column(s) {', '.join(sorted(wanted))} not found in the header {records[0]}")

    if has_header:
        names, body = records[0], records[1:]
        lowered = header
    else:
        width = max(len(row) for row in records)
        names = ["id", "address"] + [f"column_{i}" for i in range(3, width + 1)] if width > 1 else ["address"]
        lowered, body = [_norm(name) for name in names], records

    def find(explicit: str | None, candidates: tuple[str, ...]) -> int | None:
        if explicit:
            key = _norm(explicit)
            if key not in lowered:
                raise ValueError(f"Column '{explicit}' not found; columns are: {', '.join(names)}")
            return lowered.index(key)
        return next((lowered.index(name) for name in candidates if name in lowered), None)

    address_index = find(address_column, ADDRESS_NAMES)
    id_index = find(id_column, ID_NAMES)
    if address_index is None:
        others = [i for i in range(len(names)) if i != id_index]
        if not others:
            raise ValueError("No address column found")
        address_index = others[1] if id_index is None and len(others) > 1 else others[0]
    if id_index is None:
        id_index = next((i for i in range(len(names)) if i != address_index), None)

    rows = []
    for number, row in enumerate(body, start=1):
        address = row[address_index] if address_index < len(row) else ""
        row_id = row[id_index] if id_index is not None and id_index < len(row) else str(number)
        rows.append((row_id.strip(), address))
    return CsvInput(names[id_index].lstrip("﻿") if id_index is not None else "id",
                    names[address_index].lstrip("﻿"), rows, blank)


def read_csv(path: Path, id_column: str | None = None, address_column: str | None = None) -> CsvInput:
    return parse_csv(decode(Path(path).read_bytes()), id_column, address_column)


def output_columns(source: CsvInput, details: bool = False) -> list[str]:
    return [source.id_column, source.address_column, *OUTPUT_FIELDS, "status", *(DETAIL_COLUMNS if details else ())]


def to_csv_row(row: dict, source: CsvInput, details: bool = False) -> dict:
    out = {source.id_column: row["id"], source.address_column: row["address"],
           **{name: row.get(name) or "" for name in OUTPUT_FIELDS}, "status": row["status"]}
    if details:
        scores = row.get("scores") or {}
        out.update({
            "corrected_address": row.get("corrected_address") or "",
            "missing": " ".join(row.get("missing") or []),
            "fallbacks": "; ".join(f"{key}={value}" for key, value in (row.get("fallbacks") or {}).items()),
            "best_guess": "; ".join(f"{key}={value}" for key, value in (row.get("best_guess") or {}).items()),
            **{f"{name}_score": scores.get(name, "") for name in ("district", "thana", "post_office")},
            "error": row.get("error") or "",
        })
    return out


@dataclass
class Progress:
    total: int
    done: int = 0
    success: int = 0
    partial: int = 0
    failed: int = 0
    started: float = field(default_factory=time.perf_counter)
    finished: float | None = None

    @property
    def elapsed(self) -> float:
        return (self.finished or time.perf_counter()) - self.started

    @property
    def rate(self) -> float:
        return self.done / self.elapsed if self.elapsed > 0 and self.done else 0.0

    @property
    def eta(self) -> float | None:
        return (self.total - self.done) / self.rate if self.rate else None

    def as_dict(self) -> dict:
        return {"total": self.total, "done": self.done, "success": self.success,
                "partial": self.partial, "failed": self.failed,
                "elapsed_s": round(self.elapsed, 2), "rows_per_s": round(self.rate, 2),
                "eta_s": round(self.eta, 1) if self.eta is not None else None}


class Cancelled(Exception):
    pass


class BatchRunner:
    """Runs a list of (id, address) rows through the corrector chunk by chunk (pipelined)."""

    def __init__(self, corrector: AddressCorrector, chunk_size: int | None = None,
                 n_results: int | None = None, padding: int | None = None):
        self.corrector = corrector
        self.chunk_size = max(1, chunk_size or corrector.settings.chunk_size)
        self.n_results = n_results
        self.padding = padding

    def _failed_row(self, row_id: str, address: str, error: str) -> dict:
        return {"id": row_id, "address": address, "input_address": address, **{name: None for name in OUTPUT_FIELDS},
                "status": "failed", "missing": list(OUTPUT_FIELDS), "error": error}

    def _prepare(self, chunk: list[tuple[str, str]]):
        # Stage 1: extract + embed. Empty addresses never reach the pipeline.
        live = [(i, row) for i, row in enumerate(chunk) if row[1] and row[1].strip()]
        try:
            jobs = self.corrector.prepare([address for _, (_, address) in live], self.n_results, self.padding)
            return chunk, live, jobs, None
        except Exception as exc:  # resolved row by row in stage 2
            logger.exception("Preparing a chunk of %d rows failed; retrying row by row", len(chunk))
            return chunk, live, None, exc

    def _resolve(self, prepared) -> list[dict]:
        # Stage 2: search + re-rank + post code + compose
        chunk, live, jobs, error = prepared
        out: list[dict | None] = [None] * len(chunk)
        for i, (row_id, address) in enumerate(chunk):
            if not (address and address.strip()):
                out[i] = self._failed_row(row_id, address, "empty address")
        try:
            if jobs is None:
                raise error
            self.corrector.resolve(jobs)
            for (i, (row_id, address)), job in zip(live, jobs):
                out[i] = {"id": row_id, "address": address, **self.corrector.finish(job, details=False)}
        except Exception:
            # Isolate the bad row(s): one failing address must not fail the whole chunk
            for i, (row_id, address) in live:
                try:
                    result = self.corrector.correct_many([address], self.n_results, self.padding, details=False)[0]
                    out[i] = {"id": row_id, "address": address, **result}
                except Exception as exc:
                    logger.exception("Row %s failed", row_id)
                    out[i] = self._failed_row(row_id, address, f"{type(exc).__name__}: {exc}")
        return out  # type: ignore[return-value]

    def run(self, rows: list[tuple[str, str]], on_rows: Callable[[list[dict], Progress], None] | None = None,
            cancel: threading.Event | None = None) -> Progress:
        progress = Progress(total=len(rows))
        chunks = [rows[i:i + self.chunk_size] for i in range(0, len(rows), self.chunk_size)]
        prepared: queue.Queue = queue.Queue(maxsize=2)  # stage 1 runs at most two chunks ahead
        stop = threading.Event()

        def producer():
            try:
                for chunk in chunks:
                    if stop.is_set() or (cancel and cancel.is_set()):
                        break
                    item = self._prepare(chunk)
                    while not stop.is_set():
                        try:
                            prepared.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            finally:
                prepared.put(None)

        thread = threading.Thread(target=producer, name="batch-embed", daemon=True)
        thread.start()
        try:
            while (item := prepared.get()) is not None:
                if cancel and cancel.is_set():
                    raise Cancelled()
                results = self._resolve(item)
                progress.done += len(results)
                progress.success += sum(row["status"] == "success" for row in results)
                progress.partial += sum(row["status"] == "partial" for row in results)
                progress.failed += sum(row["status"] == "failed" for row in results)
                if on_rows:
                    on_rows(results, progress)
            if cancel and cancel.is_set():
                raise Cancelled()
        finally:
            stop.set()
            while thread.is_alive():  # unblock the producer if it waits on a full queue
                try:
                    prepared.get(timeout=0.1)
                except queue.Empty:
                    pass
            progress.finished = time.perf_counter()
        return progress


class CsvWriter:
    """Appends result rows to a CSV as chunks finish (UTF-8 with BOM, so Excel shows Bangla correctly)."""

    def __init__(self, path: Path, source: CsvInput, details: bool = False):
        self.path, self.source, self.details = Path(path), source, details
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", encoding="utf-8-sig", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=output_columns(source, details))
        self._writer.writeheader()

    def write(self, rows: Iterable[dict]) -> None:
        self._writer.writerows(to_csv_row(row, self.source, self.details) for row in rows)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def correct_csv(corrector: AddressCorrector, input_path: Path, output_path: Path, *,
                id_column: str | None = None, address_column: str | None = None, details: bool = False,
                chunk_size: int | None = None, n_results: int | None = None, padding: int | None = None,
                on_progress: Callable[[Progress], None] | None = None) -> Progress:
    source = read_csv(input_path, id_column, address_column)
    runner = BatchRunner(corrector, chunk_size, n_results, padding)
    with CsvWriter(output_path, source, details) as writer:
        def on_rows(rows: list[dict], progress: Progress) -> None:
            writer.write(rows)
            if on_progress:
                on_progress(progress)
        return runner.run(source.rows, on_rows)

