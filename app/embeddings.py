"""Local text embeddings (fastembed / ONNX, runs on CPU, no API key needed).

Vectors are L2-normalised, so a dot product is the cosine similarity.
If the model can't be loaded, retrieval falls back to keyword search only.
"""
import logging
import os
import threading

import numpy as np

from .config import EMBEDDING_MODEL, EMBEDDINGS_ENABLED, MODEL_CACHE_DIR

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows without symlinks
log = logging.getLogger(__name__)
_lock = threading.Lock()
_model = None
_failed = False
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", "32"))  # smaller = less peak memory


def _get_model():
    global _model, _failed
    if not EMBEDDINGS_ENABLED or _failed:
        return None
    with _lock:
        if _model is None and not _failed:
            try:
                from fastembed import TextEmbedding
                threads = int(os.environ["EMBED_THREADS"]) if os.environ.get("EMBED_THREADS") else None
                _model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(MODEL_CACHE_DIR), threads=threads)
                log.info("Loaded embedding model %s", EMBEDDING_MODEL)
            except Exception:
                _failed = True
                log.exception("Embedding model unavailable; using keyword retrieval only")
        return _model


def available() -> bool:
    return _get_model() is not None


def embed_passages(texts: list[str]) -> np.ndarray | None:
    model = _get_model()
    if model is None or not texts:
        return None
    with _lock:  # the ONNX session is shared; keep calls serial
        vecs = list(model.passage_embed(texts, batch_size=EMBED_BATCH))
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray | None:
    model = _get_model()
    if model is None:
        return None
    with _lock:
        return np.asarray(next(iter(model.query_embed([text]))), dtype=np.float32)


def to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)
