#!/usr/bin/env python
"""Print the value distribution of every column in a CSV (default: data/bangladesh_addresses_data.csv).

For each column: filled / empty rows, number of distinct values, and the most common values with counts.

Usage (from embedding-based-address-corrector/):
    python scripts/column_distribution.py
    python scripts/column_distribution.py --top 20
    python scripts/column_distribution.py --columns district post_code
    python scripts/column_distribution.py -i some/other.csv
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "bangladesh_addresses_data.csv"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Bangla values; Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Print the value distribution of each CSV column.")
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="input CSV (default: %(default)s)")
    parser.add_argument("--top", type=int, default=10, help="most common values to show per column (default: 10)")
    parser.add_argument("--columns", nargs="+", help="only these columns (default: all)")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)

    selected = args.columns or columns
    unknown = [c for c in selected if c not in columns]
    if unknown:
        raise SystemExit(f"Unknown column(s): {', '.join(unknown)} (columns: {', '.join(columns)})")

    total = len(rows)
    print(f"{args.input}: {total} rows, {len(columns)} columns\n")
    for column in selected:
        values = [(row.get(column) or "").strip() for row in rows]
        counts = Counter(v for v in values if v)
        filled = sum(counts.values())
        print(f"=== {column} ===")
        print(f"  filled: {filled} ({filled / total:.1%})   empty: {total - filled} ({(total - filled) / total:.1%})"
              f"   distinct: {len(counts)}")
        if counts:
            singles = sum(1 for n in counts.values() if n == 1)
            print(f"  values seen once: {singles}   max repeats: {max(counts.values())}")
            width = max(len(v) for v, _ in counts.most_common(args.top))
            for value, n in counts.most_common(args.top):
                print(f"    {value:<{width}}  {n:>6}  {n / filled:6.2%}")
        print()


if __name__ == "__main__":
    main()
