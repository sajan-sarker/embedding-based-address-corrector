#!/usr/bin/env python
"""Remove rows whose post office contains an excluded word, then count rows with and without a post code.

Matching is by whole word: the post office is split on spaces and punctuation, and a row is removed when
one of its words is exactly an excluded token. So "মো" removes "মো. আলী বাজার" but not "মোহনপুর".

Usage (from embedding-based-address-corrector/):
    python scripts/filter_post_offices.py                       # filters data/bangladesh_addresses_data.csv in place
    python scripts/filter_post_offices.py -o data/filtered.csv  # write somewhere else
    python scripts/filter_post_offices.py --dry-run             # only print the counts
"""

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "bangladesh_addresses_data.csv"

EXCLUDE = ["আদালতের", "মাদ্রাসা", "কলেজের", "কলেজ", "মো", "বিশ্ববিদ্যালয়ের", "ফ্যাক্টরি"]
EXCLUDE = {unicodedata.normalize("NFC", token) for token in EXCLUDE}

POST_OFFICE = "post office"
POST_CODE = "post_code"
WORD_SPLIT = re.compile(r"[\s,।.;:()\-–/]+")


def excluded_tokens(post_office: str) -> set[str]:
    words = WORD_SPLIT.split(unicodedata.normalize("NFC", post_office))
    return EXCLUDE.intersection(words)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Bangla tokens; Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Drop rows whose post office contains an excluded word.")
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="input CSV (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, help="output CSV (default: overwrite the input)")
    parser.add_argument("--dry-run", action="store_true", help="print the counts without writing a file")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)
    for column in (POST_OFFICE, POST_CODE):
        if column not in columns:
            raise SystemExit(f"{args.input} has no '{column}' column (columns: {', '.join(columns)})")

    kept, removed_by = [], Counter()
    for row in rows:
        hits = excluded_tokens(row[POST_OFFICE] or "")
        if hits:
            removed_by.update(hits)
        else:
            kept.append(row)

    with_code = sum(1 for row in kept if (row[POST_CODE] or "").strip())
    removed = len(rows) - len(kept)

    print(f"Rows read:    {len(rows)}")
    print(f"Rows removed: {removed}")
    for token in sorted(EXCLUDE, key=lambda t: -removed_by[t]):
        print(f"    {token}: {removed_by[token]}")
    print(f"Rows kept:    {len(kept)}")
    print(f"    with a post code:    {with_code}")
    print(f"    without a post code: {len(kept) - with_code}")

    if args.dry_run:
        return
    output = args.output or args.input
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
