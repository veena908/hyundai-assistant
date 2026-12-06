"""Offline chat: answers from the brochure text without any API key.

The deterministic engine (local_engine) extracts facts, builds comparison tables and
recommendations, and cites every value. If an Ollama server with OLLAMA_MODEL is running locally,
a short consultant-style summary is added, written only from those extracted facts.
"""
import json
import logging
import re
import time
from typing import Iterator

import httpx

from . import local_engine, retrieval
from .config import OLLAMA_ENABLED, OLLAMA_MODEL, OLLAMA_URL
from .db import connect

log = logging.getLogger(__name__)
_ollama_cache: tuple[float, bool] = (0.0, False)

SUMMARY_PROMPT = """You are a Hyundai dealership consultant. Below are notes extracted from official Hyundai brochures, followed by a customer's question.
Write a short, friendly summary (2-4 sentences) that answers the question using ONLY the facts in the notes.
Rules: do not add any number, feature, price or claim that is not written in the notes; if the notes say something is not stated, say the brochure doesn't state it; no headings, no tables, no citations."""


def ollama_ready() -> bool:
    """True when a local Ollama server has OLLAMA_MODEL pulled (checked at most once a minute)."""
    global _ollama_cache
    if not OLLAMA_ENABLED:
        return False
    checked, ok = _ollama_cache
    if time.time() - checked < 60:
        return ok
    ok = False
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=0.6)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        want = OLLAMA_MODEL if ":" in OLLAMA_MODEL else OLLAMA_MODEL + ":latest"
        ok = r.status_code == 200 and any(n == want or n == OLLAMA_MODEL for n in names)
    except Exception:
        ok = False
    _ollama_cache = (time.time(), ok)
    return ok


def _summary(question: str, notes: str) -> Iterator[str]:
    notes = re.sub(r"\s*\[S\d+\]", "", notes)[:6000]
    body = {"model": OLLAMA_MODEL, "stream": True, "options": {"temperature": 0.2, "num_predict": 220},
            "messages": [{"role": "system", "content": SUMMARY_PROMPT},
                         {"role": "user", "content": f"BROCHURE NOTES:\n{notes}\n\nCUSTOMER QUESTION: {question}"}]}
    try:
        with httpx.stream("POST", f"{OLLAMA_URL}/api/chat", json=body,
                          timeout=httpx.Timeout(90.0, connect=1.0)) as r:
            if r.status_code != 200:
                return
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                piece = data.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    return
    except Exception:
        log.warning("Ollama summary failed", exc_info=True)


def previous_vehicles(conversation_id: int) -> list[str]:
    """Vehicles named in the most recent earlier user message that named any (for follow-ups)."""
    library = list(retrieval.available_models())
    with connect() as conn:
        rows = conn.execute("SELECT content FROM messages WHERE conversation_id = ? AND role = 'user' "
                            "ORDER BY id DESC LIMIT 10", (conversation_id,)).fetchall()
    for r in rows:
        found, _ = local_engine._mentioned_models(r["content"], library)
        if found:
            return found
    return []


def run(question: str, prev: list[str], sources: dict, reason: str = "") -> Iterator[dict]:
    """Yield UI events for an offline answer; the last event is {"type": "final", "text": ...}."""
    yield {"type": "status", "text": "Reading the brochures (offline engine)..."}
    markdown, _q = local_engine.answer(question, prev, sources)
    parts = [markdown]
    yield {"type": "text", "text": markdown}
    yield {"type": "sources", "sources": sources}

    if sources and ollama_ready():
        yield {"type": "status", "text": "Writing a summary with the local model..."}
        head = "\n\n### Consultant summary\n"
        started = False
        for piece in _summary(question, markdown):
            if not started:
                parts.append(head)
                yield {"type": "text", "text": head}
                started = True
            parts.append(piece)
            yield {"type": "text", "text": piece}
        if started:
            note = f"\n\n_Summary written by the local model {OLLAMA_MODEL} from the facts above._"
            parts.append(note)
            yield {"type": "text", "text": note}

    footer = "\n\n---\n_" + (reason or "Answered offline from the brochure text.") + "_"
    parts.append(footer)
    yield {"type": "text", "text": footer}
    yield {"type": "final", "text": "".join(parts)}
