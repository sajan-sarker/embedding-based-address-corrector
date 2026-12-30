"""SentenceTransformer wrapper with an embedding cache.

Speed without changing any result:
- the model runs on every logical CPU core (`threads`);
- repeated texts are embedded once: each call de-duplicates its texts and looks them up in an LRU
  cache first. The cache is pre-seeded with the stored reference documents ("জেলা: ঢাকা", ...), so a
  correctly spelled field needs no model call at all;
- the cache misses of a whole batch go through the model together, `batch_size` texts per forward
  pass, which is several times faster per text than one call per address;
- one lock serializes forward passes: concurrent requests / CSV jobs take turns instead of
  oversubscribing the cores.
"""

import threading
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str, device: str | None = None, model_path: Path | None = None,
                 threads: int | None = None, batch_size: int = 32, cache_size: int = 50000):
        if threads:
            torch.set_num_threads(threads)
        self.threads = torch.get_num_threads()
        self.model_name = model_name
        self.source = str(model_path) if model_path and model_path.is_dir() else model_name
        self.model = SentenceTransformer(self.source, device=device)
        self.model.eval()
        self.device = str(self.model.device)
        self.dimension = self.model.get_embedding_dimension()
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._pinned: dict[str, np.ndarray] = {}  # reference documents, never evicted
        self._cache_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self.stats = {"hits": 0, "misses": 0}

    def encode(self, texts: list[str]) -> np.ndarray:
        # Plain uncached encoding (used for ingestion)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._model_lock, torch.inference_mode():
            return self.model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32, copy=False)

    def pin(self, texts: Iterable[str], embeddings: Iterable) -> int:
        # Seed the cache with known embeddings (the stored documents), so identical queries skip the model
        with self._cache_lock:
            for text, embedding in zip(texts, embeddings):
                self._pinned[text] = np.asarray(embedding, dtype=np.float32)
            return len(self._pinned)

    def _lookup(self, text: str) -> np.ndarray | None:
        vector = self._pinned.get(text)
        if vector is None:
            vector = self._cache.get(text)
            if vector is not None:
                self._cache.move_to_end(text)
        return vector

    def encode_cached(self, texts: list[str]) -> tuple[np.ndarray, dict]:
        """Embeddings for `texts` (in order) plus {"unique", "cached", "encoded"} counts."""
        unique = list(dict.fromkeys(texts))
        found: dict[str, np.ndarray] = {}
        with self._cache_lock:
            for text in unique:
                vector = self._lookup(text)
                if vector is not None:
                    found[text] = vector
        missing = [text for text in unique if text not in found]
        if missing:
            vectors = self.encode(missing)
            with self._cache_lock:
                for text, vector in zip(missing, vectors):
                    found[text] = vector
                    if self.cache_size > 0:
                        self._cache[text] = vector
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        with self._cache_lock:
            self.stats["hits"] += len(unique) - len(missing)
            self.stats["misses"] += len(missing)
        matrix = np.stack([found[text] for text in texts]) if texts else np.zeros((0, self.dimension), np.float32)
        return matrix, {"texts": len(texts), "unique": len(unique), "cached": len(unique) - len(missing),
                        "encoded": len(missing)}

    def cache_info(self) -> dict:
        with self._cache_lock:
            return {"pinned": len(self._pinned), "cached": len(self._cache), "capacity": self.cache_size, **self.stats}
