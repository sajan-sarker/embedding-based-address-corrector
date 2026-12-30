"""Bangla character splitting and sliding-window n-gram overlap."""

import unicodedata
from collections import Counter
from functools import lru_cache


def is_bangla(ch: str) -> bool:
    # Bangla letters and signs; Bangla digits (০-৯, e.g. post codes) are not part of any name
    return "ঀ" <= ch <= "৿" and not "০" <= ch <= "৯"


def char_units(text: str) -> list[str]:
    # Split into single Bangla characters, so conjuncts are broken up too (ত্ত -> ত, ্, ত); everything
    # else (digits, spaces, punctuation, dashes, joiners, English) is dropped:
    # "ডাকঘর: উত্তরা" -> ['ড', 'া', 'ক', 'ঘ', 'র', 'উ', 'ত', '্', 'ত', 'র', 'া']
    return list(cached_units(text))


@lru_cache(maxsize=200_000)
def cached_units(text: str) -> tuple[str, ...]:
    # Candidate names repeat across every address of a batch, so their units are computed once
    return tuple(ch for ch in unicodedata.normalize("NFC", text) if is_bangla(ch))


def ngrams(units, n: int) -> list[tuple[str, ...]]:
    return [tuple(units[i:i + n]) for i in range(len(units) - n + 1)]


@lru_cache(maxsize=50_000)
def _gram_counts(units: tuple[str, ...], n: int) -> Counter:
    return Counter(ngrams(units, n))


def window_score(text_units, address_units, n: int = 1, padding: int = 3) -> int:
    # Slide a window of len(text) + padding over the address ([0:w], [1:w+1], ...) and return the
    # highest n-gram overlap between the candidate text and any window.
    # The overlap is updated incrementally as the window moves by one unit (one n-gram leaves, one
    # enters), so the cost is O(len(address)) instead of rebuilding a Counter per window.
    text_grams = _gram_counts(tuple(text_units), n)
    if not text_grams:
        return 0

    grams = ngrams(address_units, n)
    if not grams:
        return 0
    window = len(text_units) + padding
    per_window = window - n + 1  # n-grams inside one full window
    if per_window >= len(grams):
        # The whole address fits in one window
        return sum((text_grams & Counter(grams)).values())

    counts: dict = {}
    overlap = 0
    for gram in grams[:per_window]:
        have = counts.get(gram, 0)
        if have < text_grams.get(gram, 0):
            overlap += 1
        counts[gram] = have + 1
    best = overlap
    for start in range(1, len(grams) - per_window + 1):
        leaving = grams[start - 1]
        have = counts[leaving] - 1
        counts[leaving] = have
        if have < text_grams.get(leaving, 0):
            overlap -= 1
        entering = grams[start + per_window - 1]
        have = counts.get(entering, 0)
        if have < text_grams.get(entering, 0):
            overlap += 1
        counts[entering] = have + 1
        if overlap > best:
            best = overlap
    return best
