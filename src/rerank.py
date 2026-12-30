"""Character-level n-gram sliding re-ranking (Bangla only), blended with the vector similarity.

The vector search returns candidates per collection. Each candidate name (without its label, e.g.
"উত্তরা") and the target text are split into single Bangla characters: punctuation, spaces, English
letters and digits are dropped. The target is the field's extracted value ("উতর" from
"ডাকঘর: উতর"), or the remaining address when the field is not found, so a candidate can't collect
matches from other fields. A window of len(candidate) + padding slides over the target. The best
unigram and bigram overlap across all windows is counted, and matches = unigrams + bigrams.
The length of the candidate is not considered: the candidate with the most matches gets sliding
score 1.0 and the others matches / max matches, which keeps the scale comparable to similarity.

The final score is sliding_weight * sliding score + similarity_weight * cosine similarity
(30% / 70% by default), the same rule for every field. `coverage` = matches / (2 * len - 1) is how much of the candidate's
own name was found (1.0 = all its unigrams and bigrams); it decides whether a field found only in
the remaining address counts as extracted.
"""

import threading
from concurrent.futures import ProcessPoolExecutor

from .text_units import cached_units, window_score

# Below this many candidate lists, a process round trip costs more than it saves
MIN_PARALLEL = 48
_pool: ProcessPoolExecutor | None = None
_pool_workers = 0
_pool_lock = threading.Lock()


def rerank_candidates(target_units: list[str], candidates: list[dict], padding: int,
                      sliding_weight: float = 0.6, similarity_weight: float = 0.4) -> list[dict]:
    rows = []
    for candidate in candidates:
        text_units = cached_units(candidate["name"])
        if not text_units:
            continue
        unigram = window_score(text_units, target_units, n=1, padding=padding)
        bigram = window_score(text_units, target_units, n=2, padding=padding)
        matches = unigram + bigram

        rows.append({
            "name": candidate["name"],
            "text": candidate["text"],
            "units": list(text_units),
            "length": len(text_units),
            "unigram": unigram,
            "bigram": bigram,
            "matches": matches,
            "coverage": matches / (2 * len(text_units) - 1),
            "similarity": candidate["similarity"],
            "distance": candidate["distance"],
            "vector_rank": candidate["rank"],
            "metadata": candidate.get("metadata") or {},
        })

    max_matches = max((row["matches"] for row in rows), default=0)
    for row in rows:
        row["sliding_score"] = row["matches"] / max_matches if max_matches else 0.0
        row["score"] = sliding_weight * row["sliding_score"] + similarity_weight * row["similarity"]

    rows.sort(key=lambda row: (row["score"], row["matches"], -row["distance"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _rerank_task(args: tuple) -> list[dict]:
    return rerank_candidates(*args)


def _get_pool(workers: int) -> ProcessPoolExecutor:
    # One persistent pool per process; worker processes only import this module and text_units
    global _pool, _pool_workers
    with _pool_lock:
        if _pool is None or _pool_workers != workers:
            if _pool is not None:
                _pool.shutdown(wait=False, cancel_futures=True)
            _pool, _pool_workers = ProcessPoolExecutor(max_workers=workers), workers
        return _pool


def rerank_many(tasks: list[tuple], workers: int = 1) -> list[list[dict]]:
    """`rerank_candidates(*task)` for every task, spread over `workers` processes for large batches.

    Re-ranking is pure Python, so threads would share one core (GIL); processes use all of them.
    Results are identical to the sequential loop and come back in task order.
    """
    global _pool
    if workers <= 1 or len(tasks) < MIN_PARALLEL:
        return [rerank_candidates(*task) for task in tasks]
    try:
        pool = _get_pool(workers)
        return list(pool.map(_rerank_task, tasks, chunksize=max(1, len(tasks) // (workers * 4))))
    except Exception:  # broken pool (e.g. a killed worker): fall back to this process
        with _pool_lock:
            _pool = None
        return [rerank_candidates(*task) for task in tasks]


def shutdown_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
