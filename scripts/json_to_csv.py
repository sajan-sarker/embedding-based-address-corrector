#!/usr/bin/env python
"""Convert data/bangladesh_addresses_data.json into a CSV file.

The JSON is an object of address records keyed by id:
    {"add00001": {"add_id": "add00001", "data": {"district": "...", "thana": "...", "post office": "..."}}, ...}
Each record becomes one row: add_id, then every key found under "data" (district, thana, post office, ...).

Usage (from embedding-based-address-corrector/):
    python scripts/json_to_csv.py
    python scripts/json_to_csv.py -i data/bangladesh_addresses_data.json -o data/bangladesh_addresses_data.csv
    python scripts/json_to_csv.py --raw   # keep the JSON's 68 district spellings (default merges them to 64)

By default the 4 alternate district spellings are merged into the ones the app uses (64 districts),
the same mapping src/locations.py applies when it loads the JSON.

The CSV is UTF-8 with a BOM so Excel shows Bangla text correctly.
"""

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "bangladesh_addresses_data.json"


def load_rows(path: Path, merge_districts: bool) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    aliases = {}
    if merge_districts:
        sys.path.insert(0, str(ROOT))
        from src.locations import DISTRICT_ALIASES  # same mapping the app applies on load

        aliases = DISTRICT_ALIASES

    columns = ["add_id"]
    rows = []
    for key, entry in data.items():
        values = entry.get("data") or {}
        row = {"add_id": entry.get("add_id") or key}
        for name, value in values.items():
            if name not in columns:
                columns.append(name)
            text = unicodedata.normalize("NFC", value).strip() if isinstance(value, str) else ("" if value is None else str(value))
            if name == "district" and aliases:
                text = aliases.get(text, text)
            row[name] = text
        rows.append(row)
    return columns, rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Convert the address reference JSON into a CSV file.")
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="input JSON (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, help="output CSV (default: input path with .csv)")
    parser.add_argument("--raw", action="store_true",
                        help="keep the district spellings exactly as in the JSON (68 names) instead of merging "
                             "the 4 alternate spellings into the ones the app uses (64 districts)")
    args = parser.parse_args()

    output = args.output or args.input.with_suffix(".csv")
    columns, rows = load_rows(args.input, merge_districts=not args.raw)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)

    districts = len({row.get("district", "") for row in rows} - {""})
    print(f"Wrote {len(rows)} rows ({', '.join(columns)}) to {output}  [{districts} districts]")


if __name__ == "__main__":
    main()
