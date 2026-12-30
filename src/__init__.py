"""Embedding-based Bangla address corrector (BGE-M3 + ChromaDB + character n-gram re-ranking).

Exports are loaded lazily, so lightweight modules (e.g. `src.rerank`, imported by the re-ranking
worker processes) don't pull in torch, sentence-transformers and ChromaDB.
"""

import importlib

_EXPORTS = {
    "AddressCorrector": ".pipeline",
    "FieldSpec": ".locations",
    "Record": ".locations",
    "load_fields": ".locations",
    "Settings": ".config",
    "get_settings": ".config",
    "Trace": ".trace",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
