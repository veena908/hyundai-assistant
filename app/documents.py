"""Brochure ingestion: PDF text + table extraction, chunking, and indexing."""
import logging
import re
import uuid
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf

from . import embeddings, retrieval
from .config import KNOWN_MODELS, UPLOAD_DIR
from .db import connect, now_iso

log = logging.getLogger(__name__)
# one brochure at a time by default: keeps peak memory low on small hosts (e.g. 512 MB)
_executor = ThreadPoolExecutor(max_workers=int(os.environ.get("INGEST_WORKERS", "1")), thread_name_prefix="ingest")

CHUNK_CHARS = 1400
CHUNK_OVERLAP = 200
MIN_DOC_CHARS = 200  # below this the PDF is probably scanned images only


def detect_model(*texts: str) -> str | None:
    """Return the canonical Hyundai model most often mentioned in the given texts."""
    best, best_hits = None, 0
    for text in texts:
        low = (text or "").lower()
        for name, aliases in KNOWN_MODELS.items():
            hits = sum(len(re.findall(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low)) for a in aliases)
            if hits > best_hits:
                best, best_hits = name, hits
        if best:  # earlier texts (e.g. the filename) take priority
            return best
    return best


def canonical_model(name: str) -> str:
    """Map user input like 'alcazar' or 'Hyundai i-20' onto the canonical name if known."""
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    cleaned = re.sub(r"(?i)^hyundai\s+", "", cleaned)
    for canon, aliases in KNOWN_MODELS.items():
        if cleaned.lower() == canon.lower() or cleaned.lower() in aliases:
            return canon
    return cleaned[:60]


def _page_text(page) -> str:
    """Page text plus any detected tables rendered as Markdown (keeps spec tables aligned)."""
    text = page.get_text("text", sort=True)
    tables_md = []
    try:
        for tab in page.find_tables().tables:
            md = tab.to_markdown(clean=True).strip()
            if md and md.count("|") > 6:
                tables_md.append(md)
    except Exception:  # table detection is best effort
        pass
    if tables_md:
        text += "\n\n[Tables on this page]\n" + "\n\n".join(tables_md)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def _split(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):  # prefer to break on a line boundary
            nl = text.rfind("\n", start + CHUNK_CHARS // 2, end)
            if nl != -1:
                end = nl
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return [p for p in pieces if p]


def extract_chunks(path: Path) -> tuple[int, list[tuple[int, str]]]:
    chunks: list[tuple[int, str]] = []
    with pymupdf.open(path) as pdf:
        page_count = pdf.page_count
        for i, page in enumerate(pdf, start=1):
            text = _page_text(page)
            if len(text) < 20:
                continue
            chunks.extend((i, piece) for piece in _split(text))
    return page_count, chunks


def first_pages_text(path: Path, pages: int = 3) -> str:
    try:
        with pymupdf.open(path) as pdf:
            return "\n".join(pdf[i].get_text() for i in range(min(pages, pdf.page_count)))
    except Exception:
        return ""


def save_upload(filename: str, data: bytes, vehicle_model: str, user_id: int | None) -> int:
    stored = f"{uuid.uuid4().hex}.pdf"
    (UPLOAD_DIR / stored).write_bytes(data)
    model = canonical_model(vehicle_model) if vehicle_model.strip() else (
        detect_model(filename, first_pages_text(UPLOAD_DIR / stored)) or "Unknown"
    )
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO documents (filename, stored_name, vehicle_model, uploaded_by, uploaded_at,
                                      size_bytes, status) VALUES (?, ?, ?, ?, ?, ?, 'queued')""",
            (filename, stored, model, user_id, now_iso(), len(data)),
        )
        doc_id = cur.lastrowid
    enqueue(doc_id)
    return doc_id


SEED_INDEX = "library.db"   # pre-built index written by scripts/build_seed.py


def seed_library(folder) -> int:
    """Fill an empty library from `folder` (for hosts whose disk resets on restart).

    If folder/library.db exists (built on a bigger machine by scripts/build_seed.py), its passages and
    vectors are loaded directly: no PDF processing on the server, so startup stays fast and small.
    Otherwise the PDFs in the folder are queued for normal processing.
    """
    import shutil
    import sqlite3
    if not folder:
        return 0
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    with connect() as conn:
        if conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]:
            return 0
    index = folder / SEED_INDEX
    if index.exists():
        src = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
        src.row_factory = sqlite3.Row
        docs = src.execute("SELECT * FROM documents ORDER BY id").fetchall()
        with connect() as conn:
            for d in docs:
                pdf = folder / d["filename"]
                if not pdf.exists():
                    continue
                stored = f"{uuid.uuid4().hex}.pdf"
                shutil.copyfile(pdf, UPLOAD_DIR / stored)
                new_id = conn.execute(
                    """INSERT INTO documents (filename, stored_name, vehicle_model, uploaded_by, uploaded_at,
                       size_bytes, status, page_count, chunk_count) VALUES (?, ?, ?, NULL, ?, ?, 'ready', ?, ?)""",
                    (d["filename"], stored, d["vehicle_model"], now_iso(), pdf.stat().st_size,
                     d["page_count"], d["chunk_count"])).lastrowid
                conn.executemany("INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
                                 [(new_id, c["page"], c["text"], c["embedding"]) for c in
                                  src.execute("SELECT page, text, embedding FROM chunks WHERE doc_id = ? ORDER BY id",
                                              (d["id"],))])
        src.close()
        retrieval.invalidate()
        log.info("Loaded %d pre-indexed brochures from %s", len(docs), index)
        return len(docs)
    pdfs = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf")
    for pdf in pdfs:
        save_upload(pdf.name, pdf.read_bytes(), "", None)
    return len(pdfs)


def enqueue(doc_id: int) -> None:
    _executor.submit(process_document, doc_id)


def process_document(doc_id: int) -> None:
    with connect() as conn:
        row = conn.execute("SELECT stored_name FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            return
        conn.execute("UPDATE documents SET status='processing', error=NULL WHERE id=?", (doc_id,))
    try:
        page_count, chunks = extract_chunks(UPLOAD_DIR / row["stored_name"])
        if sum(len(t) for _, t in chunks) < MIN_DOC_CHARS:
            raise ValueError("No extractable text found. The PDF may be scanned images; "
                             "upload a text-based brochure.")
        with connect() as conn:
            model = conn.execute("SELECT vehicle_model FROM documents WHERE id = ?", (doc_id,)).fetchone()[0]
        vectors = embeddings.embed_passages([f"Hyundai {model}. {t}" for _, t in chunks])
        blobs = [embeddings.to_blob(v) for v in vectors] if vectors is not None else [None] * len(chunks)
        with connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.executemany("INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
                             [(doc_id, p, t, b) for (p, t), b in zip(chunks, blobs)])
            conn.execute("UPDATE documents SET status='ready', page_count=?, chunk_count=? WHERE id=?",
                         (page_count, len(chunks), doc_id))
        log.info("Indexed document %s: %s pages, %s chunks", doc_id, page_count, len(chunks))
    except Exception as exc:
        log.exception("Processing failed for document %s", doc_id)
        with connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(exc)[:500], doc_id))
    finally:
        retrieval.invalidate()


def delete_document(doc_id: int) -> bool:
    with connect() as conn:
        row = conn.execute("SELECT stored_name FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    (UPLOAD_DIR / row["stored_name"]).unlink(missing_ok=True)
    retrieval.invalidate()
    return True


def resume_pending() -> None:
    """Re-queue documents left unfinished by a restart, and embed chunks that lack vectors."""
    with connect() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM documents WHERE status IN ('queued','processing')")]
    for doc_id in ids:
        enqueue(doc_id)
    _executor.submit(backfill_embeddings)


def backfill_embeddings() -> None:
    embeddings.available()  # load (and on first run download) the model in the background
    with connect() as conn:
        rows = conn.execute(
            """SELECT c.id, c.text, d.vehicle_model FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.embedding IS NULL AND d.status = 'ready'""").fetchall()
    if not rows:
        return
    vectors = embeddings.embed_passages([f"Hyundai {r['vehicle_model']}. {r['text']}" for r in rows])
    if vectors is None:
        return
    with connect() as conn:
        conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?",
                         [(embeddings.to_blob(v), r["id"]) for r, v in zip(rows, vectors)])
    log.info("Backfilled embeddings for %s chunks", len(rows))
    retrieval.invalidate()
