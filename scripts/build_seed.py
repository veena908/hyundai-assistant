"""Export the indexed brochure library to seed/ so a deployment starts with it ready.

Writes seed/<brochure>.pdf and seed/library.db (documents + passages + vectors only; no users,
sessions or conversations). Run after uploading and indexing brochures locally:

    python scripts/build_seed.py
"""
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import UPLOAD_DIR  # noqa: E402
from app.db import connect  # noqa: E402

SEED = ROOT / "seed"


def main() -> None:
    SEED.mkdir(exist_ok=True)
    out = SEED / "library.db"
    out.unlink(missing_ok=True)
    dst = sqlite3.connect(out)
    dst.executescript("""
        CREATE TABLE documents (id INTEGER PRIMARY KEY, filename TEXT, vehicle_model TEXT,
                                page_count INTEGER, chunk_count INTEGER);
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, doc_id INTEGER, page INTEGER, text TEXT, embedding BLOB);
    """)
    with connect() as conn:
        docs = conn.execute("SELECT id, filename, stored_name, vehicle_model, page_count, chunk_count "
                            "FROM documents WHERE status = 'ready' ORDER BY id").fetchall()
        for d in docs:
            shutil.copyfile(UPLOAD_DIR / d["stored_name"], SEED / d["filename"])
            dst.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                        (d["id"], d["filename"], d["vehicle_model"], d["page_count"], d["chunk_count"]))
            rows = conn.execute("SELECT id, page, text, embedding FROM chunks WHERE document_id = ? ORDER BY id",
                                (d["id"],)).fetchall()
            dst.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                            [(r["id"], d["id"], r["page"], r["text"], r["embedding"]) for r in rows])
            print(f"{d['vehicle_model']:>10}  {d['filename']}  ({len(rows)} passages)")
    dst.commit()
    dst.execute("VACUUM")
    dst.close()
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
