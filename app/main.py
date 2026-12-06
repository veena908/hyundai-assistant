"""HTTP API and page routes."""
import json
import os
import logging
from contextlib import asynccontextmanager
from pathlib import PurePath

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agent, auth, documents
from .config import (ALLOW_SIGNUP, BASE_DIR, CLAUDE_MODEL, COOKIE_SECURE, EMBEDDING_MODEL, KNOWN_MODELS,
                     MAX_UPLOAD_MB, SESSION_TTL_HOURS, UPLOAD_DIR)
from .db import connect, init_db, now_iso

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = BASE_DIR / "static"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    documents.resume_pending()
    documents.seed_library(os.environ.get("SEED_DIR", BASE_DIR / "seed"))  # preload brochures on a fresh deployment
    agent.start_claude_check(force=True)  # in the background: chat answers offline until Claude is confirmed
    yield


app = FastAPI(title="Hyundai Automotive Assistant", docs_url=None, redoc_url=None, openapi_url=None,
              lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def security(request: Request, call_next):
    # Reject cross-site state-changing requests (defence in depth on top of SameSite=Strict).
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request blocked."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    if not request.url.path.endswith("/file"):
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
    return response


# ------------------------------------------------------------------ pages
@app.get("/", include_in_schema=False)
def index(request: Request):
    if auth.user_from_request(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(STATIC / "app.html")


@app.get("/login", include_in_schema=False)
def login_page(request: Request):
    if auth.user_from_request(request) is not None:
        return RedirectResponse("/", status_code=303)
    return FileResponse(STATIC / "login.html")


# ------------------------------------------------------------------ auth
class Credentials(BaseModel):
    email: str
    password: str


class Registration(Credentials):
    full_name: str


def _signup_open() -> bool:
    return ALLOW_SIGNUP or auth.user_count() == 0


def _start_session(user_id: int) -> JSONResponse:
    resp = JSONResponse({"ok": True})
    resp.set_cookie(auth.SESSION_COOKIE, auth.create_session(user_id), max_age=SESSION_TTL_HOURS * 3600,
                    httponly=True, secure=COOKIE_SECURE, samesite="strict", path="/")
    return resp


@app.get("/api/auth/config")
def auth_config():
    return {"signup_open": _signup_open()}


@app.post("/api/auth/login")
def login(body: Credentials, request: Request):
    email = auth.normalize_email(body.email)
    ip = request.client.host if request.client else "?"
    auth.check_throttle(email, ip)
    user_id = auth.authenticate(email, body.password)
    if user_id is None:
        auth.record_failure(email, ip)
        raise HTTPException(401, "Incorrect email or password.")
    auth.clear_failures(email)
    return _start_session(user_id)


@app.post("/api/auth/register")
def register(body: Registration):
    if not _signup_open():
        raise HTTPException(403, "Self sign-up is disabled. Ask an administrator for an account.")
    return _start_session(auth.create_user(body.email, body.password, body.full_name))


@app.post("/api/auth/logout")
def logout(request: Request):
    token = request.cookies.get(auth.SESSION_COOKIE)
    if token:
        auth.delete_session(token)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.SESSION_COOKIE, path="/")
    return resp


@app.get("/api/auth/me")
def me(user: dict = Depends(auth.require_user)):
    return {"email": user["email"], "full_name": user["full_name"]}


# ------------------------------------------------------------------ documents
DOC_COLUMNS = """d.id, d.filename, d.vehicle_model, d.uploaded_at, d.size_bytes, d.status, d.error,
                 d.page_count, d.chunk_count, u.email AS uploaded_by"""


@app.get("/api/models")
def models(user: dict = Depends(auth.require_user)):
    return {"models": list(KNOWN_MODELS)}


@app.get("/api/system")
def system_status(user: dict = Depends(auth.require_user)):
    return {
        "retrieval": documents.retrieval.mode(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": CLAUDE_MODEL,
        "llm_configured": agent.credentials_configured(),
        "llm_provider": agent.provider(),
        **agent.engine_status(),
    }


@app.get("/api/documents")
def list_documents(user: dict = Depends(auth.require_user)):
    with connect() as conn:
        rows = conn.execute(f"SELECT {DOC_COLUMNS} FROM documents d LEFT JOIN users u ON u.id = d.uploaded_by "
                            "ORDER BY d.uploaded_at DESC, d.id DESC").fetchall()
    return {"documents": [dict(r) for r in rows]}


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), vehicle_model: str = Form(""),
                          user: dict = Depends(auth.require_user)):
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Only PDF files can be uploaded.")
    name = PurePath((file.filename or "brochure.pdf").replace("\\", "/")).name[:150] or "brochure.pdf"
    doc_id = documents.save_upload(name, data, vehicle_model[:60], user["id"])
    return {"id": doc_id}


def _doc_or_404(doc_id: int) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Document not found.")
    return dict(row)


@app.get("/api/documents/{doc_id}/file")
def document_file(doc_id: int, user: dict = Depends(auth.require_user)):
    doc = _doc_or_404(doc_id)
    return FileResponse(UPLOAD_DIR / doc["stored_name"], media_type="application/pdf",
                        filename=doc["filename"], content_disposition_type="inline")


class DocUpdate(BaseModel):
    vehicle_model: str


@app.patch("/api/documents/{doc_id}")
def update_document(doc_id: int, body: DocUpdate, user: dict = Depends(auth.require_user)):
    _doc_or_404(doc_id)
    model = documents.canonical_model(body.vehicle_model)
    if not model:
        raise HTTPException(400, "Vehicle model is required.")
    with connect() as conn:
        conn.execute("UPDATE documents SET vehicle_model = ? WHERE id = ?", (model, doc_id))
    documents.retrieval.invalidate()
    return {"ok": True}


@app.post("/api/documents/{doc_id}/reprocess")
def reprocess_document(doc_id: int, user: dict = Depends(auth.require_user)):
    _doc_or_404(doc_id)
    with connect() as conn:
        conn.execute("UPDATE documents SET status='queued', error=NULL WHERE id=?", (doc_id,))
    documents.enqueue(doc_id)
    return {"ok": True}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, user: dict = Depends(auth.require_user)):
    if not documents.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"ok": True}


# ------------------------------------------------------------------ conversations
def _own_conversation(conv_id: int, user_id: int) -> dict:
    with connect() as conn:
        row = conn.execute("SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                           (conv_id, user_id)).fetchone()
    if row is None:
        raise HTTPException(404, "Conversation not found.")
    return dict(row)


@app.get("/api/conversations")
def list_conversations(user: dict = Depends(auth.require_user)):
    with connect() as conn:
        rows = conn.execute("SELECT id, title, updated_at FROM conversations WHERE user_id = ? "
                            "ORDER BY updated_at DESC, id DESC", (user["id"],)).fetchall()
    return {"conversations": [dict(r) for r in rows]}


@app.post("/api/conversations", status_code=201)
def create_conversation(user: dict = Depends(auth.require_user)):
    with connect() as conn:
        cur = conn.execute("INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                           (user["id"], "New conversation", now_iso(), now_iso()))
    return {"id": cur.lastrowid, "title": "New conversation"}


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: int, user: dict = Depends(auth.require_user)):
    conv = _own_conversation(conv_id, user["id"])
    with connect() as conn:
        rows = conn.execute("SELECT role, content, sources, created_at FROM messages WHERE conversation_id = ? "
                            "ORDER BY id", (conv_id,)).fetchall()
    msgs = [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]
    return {**conv, "messages": msgs}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int, user: dict = Depends(auth.require_user)):
    _own_conversation(conv_id, user["id"])
    with connect() as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return {"ok": True}


class ChatIn(BaseModel):
    message: str


@app.post("/api/conversations/{conv_id}/messages")
def send_message(conv_id: int, body: ChatIn, user: dict = Depends(auth.require_user)):
    conv = _own_conversation(conv_id, user["id"])
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Message is empty.")
    if len(text) > 4000:
        raise HTTPException(400, "Message is too long (4000 characters max).")
    if conv["title"] == "New conversation":
        with connect() as conn:
            conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (text[:70], conv_id))

    def events():
        for event in agent.run_turn(conv_id, text):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
