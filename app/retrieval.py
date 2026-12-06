"""Hybrid retrieval over brochure chunks: BM25 keyword search + semantic vector search.

The two rankings are merged with Reciprocal Rank Fusion (RRF), which rewards passages that rank
well in either list. Keyword search is strong for exact terms (variant names, "253 Nm", "ADAS");
semantic search catches paraphrases ("how safe is it" -> airbags, ESC, ADAS passages).
Results can be restricted to one vehicle model. The index is rebuilt lazily from SQLite whenever
documents change.
"""
import re
import threading

import numpy as np
from rank_bm25 import BM25Okapi

from . import embeddings
from .db import connect

_STOP = set("""a an the and or of to in on for with by at from is are was be this that these those it its as
into than then also your you our we can will all any each per vs versus""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
RRF_K = 60          # standard RRF damping constant
CANDIDATES = 30     # how deep each ranking contributes to the fusion

_lock = threading.Lock()
_index: dict | None = None


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def invalidate() -> None:
    global _index
    with _lock:
        _index = None


def _build() -> dict:
    with connect() as conn:
        rows = conn.execute(
            """SELECT c.id, c.page, c.text, c.embedding, d.id AS doc_id, d.filename, d.vehicle_model
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.status = 'ready' ORDER BY c.id"""
        ).fetchall()
    chunks, vectors, has_vec = [], [], []
    for r in rows:
        c = dict(r)
        blob = c.pop("embedding")
        chunks.append(c)
        if blob:
            vectors.append(embeddings.from_blob(blob))
            has_vec.append(True)
        else:
            has_vec.append(False)
    by_model: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_model.setdefault(c["vehicle_model"].lower(), []).append(i)
    bm25 = BM25Okapi([tokenize(c["vehicle_model"] + " " + c["text"]) for c in chunks]) if chunks else None

    matrix, row_of = None, {}
    if vectors and len({v.shape for v in vectors}) == 1:
        matrix = np.vstack(vectors)
        vec_idx = [i for i, ok in enumerate(has_vec) if ok]
        row_of = {chunk_i: row for row, chunk_i in enumerate(vec_idx)}
    return {"chunks": chunks, "bm25": bm25, "by_model": by_model, "matrix": matrix, "row_of": row_of}


def _get() -> dict:
    global _index
    with _lock:
        if _index is None:
            _index = _build()
        return _index


def mode() -> str:
    """'hybrid' when semantic vectors are available for the library, else 'keyword'."""
    return "hybrid" if embeddings.available() else "keyword"


def all_chunks() -> list[dict]:
    return _get()["chunks"]


def chunks_for_model(vehicle_model: str) -> list[dict]:
    idx = _get()
    return [idx["chunks"][i] for i in idx["by_model"].get(vehicle_model.strip().lower(), [])]


def available_models() -> dict[str, list[str]]:
    """Vehicle model -> brochure filenames that are indexed and searchable."""
    out: dict[str, list[str]] = {}
    with connect() as conn:
        for r in conn.execute("SELECT vehicle_model, filename FROM documents WHERE status='ready' ORDER BY vehicle_model"):
            out.setdefault(r["vehicle_model"], []).append(r["filename"])
    return out


def search(query: str, vehicle_model: str | None = None, top_k: int = 6) -> list[dict]:
    idx = _get()
    if not idx["chunks"]:
        return []
    if vehicle_model:
        candidates = idx["by_model"].get(vehicle_model.strip().lower(), [])
    else:
        candidates = list(range(len(idx["chunks"])))
    if not candidates:
        return []

    fused: dict[int, float] = {}
    how: dict[int, set] = {}

    # 1) keyword ranking
    q_tokens = tokenize(query)
    if q_tokens and idx["bm25"] is not None:
        scores = idx["bm25"].get_scores(q_tokens)
        ranked = [i for i in sorted(candidates, key=lambda i: scores[i], reverse=True) if scores[i] > 0]
        for rank, i in enumerate(ranked[:CANDIDATES]):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
            how.setdefault(i, set()).add("keyword")

    # 2) semantic ranking
    if idx["matrix"] is not None:
        qv = embeddings.embed_query(query)
        rows = [(i, idx["row_of"][i]) for i in candidates if i in idx["row_of"]]
        if qv is not None and rows and qv.shape[0] == idx["matrix"].shape[1]:
            sims = idx["matrix"][[r for _, r in rows]] @ qv
            order = np.argsort(-sims)[:CANDIDATES]
            for rank, j in enumerate(order):
                i = rows[j][0]
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
                how.setdefault(i, set()).add("semantic")

    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [{**idx["chunks"][i], "score": round(fused[i], 5), "matched_by": sorted(how[i])} for i in best]
