"""CLI for the address corrector.

    python -m src ingest [--force]
    python -m src correct "<address>" [--n-results 30] [--padding 0] [--json]
    python -m src csv input.csv [-o output.csv] [--details] [--chunk-size 256] [--threads N] [--workers N]

csv reads (id, address) rows and writes id, address, district, thana, post_office, post_code, status.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .config import get_settings
from .log_buffer import setup_logging
from .trace import Trace


def print_result(result: dict) -> None:
    print(f"\nCandidates scored: {sum(len(f['reranked']) for f in result['fields'])}")
    for field in result["fields"]:
        scope = f"filter {field['filter']}" if field["filter"] else "no filter"
        if field["filter_fallback"]:
            scope += f", wanted filter skipped: {field['filter_fallback']}"
        print(f"\n{field['collection']}  (query: {field['query_text']}; searched {field['searched']} of {field['total']} records, {scope})")
        print(f"{'score':>6} {'slide':>6} {'sim':>6} {'uni':>4} {'bi':>4} {'len':>4} {'vec#':>4}  text")
        for row in field["reranked"]:
            print(
                f"{row['score']:>6.3f} {row['sliding_score']:>6.3f} {row['similarity']:>6.3f} "
                f"{row['unigram']:>4} {row['bigram']:>4} {row['length']:>4} {row['vector_rank']:>4}  {row['text']}"
            )
    post_code = result["post_code"]
    print("\nCorrected fields: ", result["corrections"])
    print(f"Post code:         {post_code['value'] or '-'}" + (f" (found {post_code['how']})" if post_code["value"] else " (not in the address)"))
    print("Status:           ", result["status"] + (f" (missing {', '.join(result['missing'])})" if result["missing"] else ""))
    print("Input address:    ", result["input_address"])
    print("Corrected address:", result["corrected_address"])
    print("Timings (ms):     ", result["timings_ms"])


def _duration(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.1f} s"


def run_csv(args, corrector) -> int:
    from tqdm import tqdm

    from .batch import correct_csv, read_csv

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_corrected.csv")
    if output_path.resolve() == input_path.resolve():
        print("The output file must differ from the input file", file=sys.stderr)
        return 2
    source = read_csv(input_path, args.id_column, args.address_column)
    print(f"Reading {input_path}: {len(source.rows)} rows (id column '{source.id_column}', address column "
          f"'{source.address_column}')", file=sys.stderr)

    bar = tqdm(total=len(source.rows), unit="row", file=sys.stderr, dynamic_ncols=True)

    def on_progress(progress):
        bar.update(progress.done - bar.n)
        bar.set_postfix(success=progress.success, partial=progress.partial, failed=progress.failed)

    started = time.perf_counter()
    progress = correct_csv(corrector, input_path, output_path, id_column=args.id_column,
                           address_column=args.address_column, details=args.details, chunk_size=args.chunk_size,
                           n_results=args.n_results, padding=args.padding, on_progress=on_progress)
    bar.close()
    elapsed = time.perf_counter() - started
    cache = corrector.embedder.cache_info()
    print(f"\nWrote {output_path}", file=sys.stderr)
    print(f"{progress.done} rows in {_duration(elapsed)} ({progress.done / elapsed if elapsed else 0:.1f} rows/s): "
          f"{progress.success} success, {progress.partial} partial, {progress.failed} failed", file=sys.stderr)
    print(f"Embedding cache: {cache['hits']} hits, {cache['misses']} model calls", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for the model (default: all logical cores)")
    parser.add_argument("--workers", type=int, default=None, help="processes for batch re-ranking (default: all logical cores, 1 = off)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="embed the reference locations into ChromaDB")
    ingest.add_argument("--force", action="store_true", help="re-ingest even if collections are up to date")

    correct = sub.add_parser("correct", help="correct one address")
    correct.add_argument("address")
    correct.add_argument("--n-results", type=int, default=None)
    correct.add_argument("--padding", type=int, default=None)
    correct.add_argument("--json", action="store_true", help="print the full result as JSON")

    batch = sub.add_parser("csv", help="correct every address of a CSV file (id, address)")
    batch.add_argument("input", help="input CSV with an id and an address column")
    batch.add_argument("-o", "--output", help="output CSV (default: <input>_corrected.csv)")
    batch.add_argument("--id-column", help="name of the id column (default: auto-detect)")
    batch.add_argument("--address-column", help="name of the address column (default: auto-detect)")
    batch.add_argument("--details", action="store_true",
                       help="also write corrected_address, missing, best_guess and scores")
    batch.add_argument("--chunk-size", type=int, default=None, help="addresses per pipeline chunk (default from config.yaml)")
    batch.add_argument("--n-results", type=int, default=None)
    batch.add_argument("--padding", type=int, default=None)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Bangla output on Windows consoles
    # Per-step logs of every batch row would flood the console; keep warnings only for csv
    setup_logging(logging.WARNING if args.command == "csv" else logging.INFO)

    from .pipeline import AddressCorrector

    settings = get_settings(threads=args.threads, rerank_workers=args.workers)
    corrector = AddressCorrector.from_settings(settings, Trace())
    if args.command == "ingest":
        if args.force:
            corrector.reingest(Trace(), force=True)
        return 0
    if args.command == "csv":
        return run_csv(args, corrector)

    result = corrector.correct(args.address, n_results=args.n_results, padding=args.padding)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
