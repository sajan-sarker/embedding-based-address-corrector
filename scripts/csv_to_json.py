#!/usr/bin/env python
"""Rebuild data/bangladesh_addresses_data.json from data/bangladesh_addresses_data.csv, then re-ingest ChromaDB.

The CSV (add_id, district, thana, post office, post_code, ...) becomes the JSON the app reads:
    {"add00001": {"add_id": "add00001", "data": {"district": "...", "thana": "...", "post office": "...",
                                                 "post_code": "..."}}, ...}
Every column except add_id goes under "data". The old JSON is copied to
data/backups/bangladesh_addresses_data.<timestamp>.json before it is replaced.

Then `python -m src ingest` runs. The reference names changed, so every collection's fingerprint no
longer matches: each one (district, thana, post office) is emptied and filled with the new records only,
nothing of the old data is kept. Takes ~15 minutes on CPU (most of it embedding the post offices).

Usage (from embedding-based-address-corrector/):
    python scripts/csv_to_json.py               # rewrite the JSON and re-ingest
    python scripts/csv_to_json.py --no-ingest   # only rewrite the JSON
    python scripts/csv_to_json.py --dry-run     # validate the CSV and print counts, change nothing

Stop the API server first: it keeps its own copy of the collections and must be restarted to see the new data.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "bangladesh_addresses_data.csv"
DEFAULT_OUTPUT = ROOT / "data" / "bangladesh_addresses_data.json"
REQUIRED = ("add_id", "district", "thana", "post office")


def clean(value: str | None) -> str:
    return unicodedata.normalize("NFC", value or "").strip()


def load_records(path: Path) -> tuple[dict, dict]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in columns]
        if missing:
            raise SystemExit(f"{path} is missing column(s): {', '.join(missing)} (has: {', '.join(columns)})")
        rows = list(reader)

    records, skipped = {}, {"no district": 0, "duplicate add_id": 0, "duplicate row": 0}
    seen = set()
    for number, row in enumerate(rows, start=1):
        values = {column: clean(row.get(column)) for column in columns}
        add_id = values.pop("add_id") or f"add{number:05d}"
        if not values["district"]:
            skipped["no district"] += 1
            continue
        if add_id in records:
            skipped["duplicate add_id"] += 1
            continue
        key = tuple(values.values())
        if key in seen:
            skipped["duplicate row"] += 1
            continue
        seen.add(key)
        records[add_id] = {"add_id": add_id, "data": values}
    return records, skipped


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Rebuild the address JSON from the CSV and re-ingest ChromaDB.")
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="input CSV (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="output JSON (default: %(default)s)")
    parser.add_argument("--no-ingest", action="store_true", help="only rewrite the JSON, don't re-ingest")
    parser.add_argument("--dry-run", action="store_true", help="validate and print counts without writing anything")
    args = parser.parse_args()

    records, skipped = load_records(args.input)
    data = [r["data"] for r in records.values()]
    print(f"Read {args.input}")
    print(f"  records:      {len(records)}")
    for reason, count in skipped.items():
        if count:
            print(f"  skipped ({reason}): {count}")
    print(f"  districts:    {len({d['district'] for d in data})}")
    print(f"  thanas:       {len({(d['district'], d['thana']) for d in data if d['thana']})} (per district)")
    print(f"  post offices: {len({(d['district'], d['post office']) for d in data if d['post office']})} (per district)")
    if not records:
        raise SystemExit("No records to write")
    if args.dry_run:
        return 0

    if args.output.exists():
        backup_dir = args.output.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        backup = backup_dir / f"{args.output.stem}.{datetime.now():%Y%m%d-%H%M%S}{args.output.suffix}"
        shutil.copy2(args.output, backup)
        print(f"Backed up the old JSON to {backup}")

    temp = args.output.with_suffix(".json.tmp")  # write fully, then swap, so a crash never leaves half a file
    with open(temp, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
    temp.replace(args.output)
    print(f"Wrote {len(records)} records to {args.output}")

    if args.no_ingest:
        print("Skipped ingestion; run `python -m src ingest` to update ChromaDB")
        return 0
    if args.output.resolve() != DEFAULT_OUTPUT.resolve():
        print(f"Note: the app reads data_path from config.yaml (or DATA_PATH), not necessarily {args.output}")

    # No --force: the data changed, so every collection is out of date and gets rebuilt exactly once
    # (with --force, startup would ingest and then the forced re-ingest would embed everything again)
    print("Re-ingesting ChromaDB (old records are removed, ~15 minutes on CPU)...", flush=True)
    return subprocess.call([sys.executable, "-m", "src", "ingest"], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
