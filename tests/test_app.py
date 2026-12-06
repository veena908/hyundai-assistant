"""End-to-end tests: auth, document pipeline, hybrid retrieval, and the agent loop.

Claude is replaced by a scripted fake, so the suite runs without API credentials.
Run with:  python -m pytest -q
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="hy-test-")
os.environ["CHAT_ENGINE"] = "local"  # no real Claude calls at app startup; tests switch modes themselves
os.environ["SEED_DIR"] = ""  # tests upload their own brochures
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf  # noqa: E402
import pytest  # noqa: E402
from anthropic.types.beta import BetaMessage  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import agent, retrieval  # noqa: E402
from app.main import app  # noqa: E402

PASSWORD = "Correct-horse-42"


@pytest.fixture(autouse=True)
def engine_state(monkeypatch):
    """Each test starts with Claude 'configured', no cooldown, and no local Ollama summary."""
    from app import offline
    monkeypatch.setattr(agent, "_claude_ok", True)
    monkeypatch.setattr(agent, "start_claude_check", lambda force=False: None)
    monkeypatch.setattr(agent, "CHAT_ENGINE", "auto")
    monkeypatch.setattr(agent, "credentials_configured", lambda: True)
    monkeypatch.setattr(offline, "ollama_ready", lambda: False)


def make_pdf(path: Path, title: str, pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for body in pages:
        page = doc.new_page()
        page.insert_text((50, 60), title, fontsize=16)
        page.insert_text((50, 100), body, fontsize=10)
    doc.save(path)
    return path.read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def signed_in(client):
    r = client.post("/api/auth/register", json={"email": "Tester@Example.com", "password": PASSWORD, "full_name": "Test User"})
    assert r.status_code == 200, r.text
    return client


@pytest.fixture(scope="module")
def library(signed_in, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pdfs")
    alcazar = make_pdf(tmp / "Hyundai_Alcazar_Brochure.pdf", "Hyundai Alcazar", [
        "The Alcazar offers 6 and 7 seater layouts with captain seats in the second row.\n"
        "Engine: 1.5 l Turbo GDi petrol, 160 PS power, 253 Nm torque, 7-speed DCT.\n"
        "Diesel: 1.5 l U2 CRDi, 116 PS, 250 Nm, 6-speed automatic.",
        "Safety: 6 airbags standard across all variants, electronic stability control, hill start assist.\n"
        "Hyundai SmartSense Level 2 ADAS on the Signature variant.\n"
        "Variants: Executive, Prestige, Platinum, Signature.",
    ])
    creta = make_pdf(tmp / "creta-2024.pdf", "Hyundai Creta", [
        "Creta engine options: 1.5 l MPi petrol 115 PS 143.8 Nm; 1.5 l Turbo GDi 160 PS 253 Nm.\n"
        "Safety: 6 airbags standard. Level 2 ADAS with 19 features.\n"
        "Comfort: ventilated front seats, panoramic sunroof, dual-zone climate control.",
    ])
    for name, data, model in (("Hyundai_Alcazar_Brochure.pdf", alcazar, ""), ("creta-2024.pdf", creta, "creta")):
        r = signed_in.post("/api/documents", files={"file": (name, data, "application/pdf")},
                           data={"vehicle_model": model})
        assert r.status_code == 201, r.text
    for _ in range(300):
        docs = signed_in.get("/api/documents").json()["documents"]
        if all(d["status"] in ("ready", "failed") for d in docs):
            break
        time.sleep(0.2)
    return docs


# ------------------------------------------------------------------ auth
def test_requires_auth(client):
    assert client.get("/", follow_redirects=False).status_code == 303
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/conversations").status_code == 401


def test_register_login_logout(signed_in):
    c = signed_in
    me = c.get("/api/auth/me").json()
    assert me["email"] == "tester@example.com" and me["full_name"] == "Test User"
    assert c.get("/api/auth/config").json()["signup_open"] is True
    c.post("/api/auth/logout")
    # a second person can create an account; duplicates and weak passwords are rejected
    assert c.post("/api/auth/register", json={"email": "second@x.io", "password": "Second-pass-1", "full_name": "Second Person"}).status_code == 200
    assert c.get("/api/auth/me").json()["email"] == "second@x.io"
    c.post("/api/auth/logout")
    assert c.post("/api/auth/register", json={"email": "second@x.io", "password": "Second-pass-1", "full_name": "Dup"}).status_code == 409
    assert c.post("/api/auth/register", json={"email": "third@x.io", "password": "short", "full_name": "Third"}).status_code == 400
    # letters-only password, missing name
    assert c.post("/api/auth/register", json={"email": "third@x.io", "password": "onlyletters", "full_name": "Third"}).status_code == 400
    assert c.post("/api/auth/register", json={"email": "third@x.io", "password": "Valid-pass-1", "full_name": " "}).status_code == 400
    assert c.get("/api/auth/me").status_code == 401
    assert c.post("/api/auth/login", json={"email": "tester@example.com", "password": "wrong password"}).status_code == 401
    r = c.post("/api/auth/login", json={"email": "TESTER@example.com", "password": PASSWORD})
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie


def test_cross_site_post_blocked(signed_in):
    assert signed_in.post("/api/conversations", headers={"Origin": "http://evil.example"}).status_code == 403


# ------------------------------------------------------------------ documents
def test_rejects_non_pdf(signed_in):
    assert signed_in.post("/api/documents", files={"file": ("x.pdf", b"hello")}).status_code == 400


def test_documents_processed(library, signed_in):
    assert {d["vehicle_model"] for d in library} == {"Alcazar", "Creta"}  # auto-detected + normalised
    assert all(d["status"] == "ready" and d["chunk_count"] > 0 for d in library)
    doc = library[0]
    assert {"filename", "vehicle_model", "uploaded_at", "status"} <= doc.keys()
    r = signed_in.get(f"/api/documents/{doc['id']}/file")
    assert r.headers["content-type"] == "application/pdf"


def test_system_reports_hybrid(library, signed_in):
    assert signed_in.get("/api/system").json()["retrieval"] == "hybrid"


# ------------------------------------------------------------------ retrieval
def test_keyword_retrieval_with_model_filter(library):
    hits = retrieval.search("253 Nm torque turbo", "Creta", 3)
    assert hits and all(h["vehicle_model"] == "Creta" for h in hits)
    assert "keyword" in hits[0]["matched_by"]


def test_semantic_retrieval_paraphrase(library):
    # No keyword overlap with the brochure text: only the embedding search can find this.
    hits = retrieval.search("how well protected are occupants in a crash", "Alcazar", 1)
    assert hits and "airbags" in hits[0]["text"] and hits[0]["matched_by"] == ["semantic"]


def test_search_tool_unknown_vehicle(library):
    out, is_error = agent._run_search({"query": "engine", "vehicle_model": "Tucson"}, {})
    assert "No indexed brochure" in out and not is_error


def test_search_tool_validates_input(library):
    out, is_error = agent._run_search({"query": ""}, {})
    assert is_error


# ------------------------------------------------------------------ agent loop
class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for block in self.msg.content:
            if block.type == "text":
                yield type("Event", (), {"type": "text", "text": block.text})()

    def get_final_message(self):
        return self.msg


def _message(mid, stop_reason, content):
    return {"id": mid, "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}, "content": content}


def test_agent_tool_loop_and_citations(library, signed_in, monkeypatch):
    sid = str(retrieval.search("airbags", "Alcazar", 1)[0]["id"])
    script = [
        _message("m1", "tool_use", [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "search_brochures",
             "input": {"query": "airbags safety", "vehicle_model": "Alcazar"}}]),
        _message("m2", "end_turn", [
            {"type": "text", "text": f"| Feature | Alcazar |\n|---|---|\n| Airbags | 6 [S{sid}] |"}]),
    ]
    sent = []

    class FakeMessages:
        def stream(self, **kwargs):
            sent.append(json.loads(json.dumps(kwargs["messages"])))
            return _FakeStream(BetaMessage.model_validate(script[len(sent) - 1]))

    fake = type("Client", (), {"beta": type("Beta", (), {"messages": FakeMessages()})()})()
    monkeypatch.setattr(agent, "_client", fake)

    conv = signed_in.post("/api/conversations").json()["id"]
    with signed_in.stream("POST", f"/api/conversations/{conv}/messages", json={"message": "Alcazar safety?"}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    done = events[-1]
    assert done["type"] == "done" and done["error"] is None
    assert sid in done["sources"] and done["sources"][sid]["model"] == "Alcazar"
    # 2nd request replays the thinking block unchanged and carries the tool result
    assert sent[1][1]["content"][0]["type"] == "thinking"
    assert sent[1][2]["content"][0]["type"] == "tool_result"
    assert "Library note" in sent[0][0]["content"][0]["text"]

    saved = signed_in.get(f"/api/conversations/{conv}").json()
    assert saved["title"] == "Alcazar safety?" and [m["role"] for m in saved["messages"]] == ["user", "assistant"]


def test_conversations_are_private(signed_in):
    conv = signed_in.post("/api/conversations").json()["id"]
    from app.db import connect, now_iso
    with connect() as conn:
        other = conn.execute("INSERT INTO users (email, password_hash, created_at) VALUES ('o@x.io', 'x', ?)",
                             (now_iso(),)).lastrowid
        conn.execute("UPDATE conversations SET user_id = ? WHERE id = ?", (other, conv))
    assert signed_in.get(f"/api/conversations/{conv}").status_code == 404


def _chat(client, conv, text):
    with client.stream("POST", f"/api/conversations/{conv}/messages", json={"message": text}) as r:
        return [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]


def test_chat_without_credentials_answers_offline(library, signed_in, monkeypatch):
    monkeypatch.setattr(agent, "_client", None)
    monkeypatch.setattr(agent, "credentials_configured", lambda: False)
    conv = signed_in.post("/api/conversations").json()["id"]
    done = _chat(signed_in, conv, "Compare the Alcazar and the Creta engines")[-1]
    assert done["type"] == "done" and done["error"] is None and done["engine"] == "local"
    assert "| Alcazar | Creta |" in done["content"]
    assert "160 PS" in done["content"] and done["sources"]  # cited values, resolved to brochure pages
    s = signed_in.get("/api/system").json()
    assert s["llm_configured"] is False and s["claude_active"] is False
    # follow-up question without a vehicle name reuses the vehicles from the previous turn
    follow = _chat(signed_in, conv, "Which one has more airbags?")[-1]
    assert follow["engine"] == "local" and "Alcazar" in follow["content"] and "Creta" in follow["content"]


def test_claude_only_mode_reports_missing_credentials(signed_in, monkeypatch):
    monkeypatch.setattr(agent, "CHAT_ENGINE", "claude")
    monkeypatch.setattr(agent, "_client", None)
    monkeypatch.setattr(agent, "credentials_configured", lambda: False)
    conv = signed_in.post("/api/conversations").json()["id"]
    done = _chat(signed_in, conv, "Hi")[-1]
    assert done["error"] == agent.NO_CREDENTIALS


def test_claude_failure_falls_back_offline_and_cools_down(library, signed_in, monkeypatch):
    import anthropic
    import httpx
    calls = []

    class FailingMessages:
        def stream(self, **kwargs):
            calls.append(1)
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(agent, "_client", type("C", (), {"beta": type("B", (), {"messages": FailingMessages()})()})())
    conv = signed_in.post("/api/conversations").json()["id"]
    done = _chat(signed_in, conv, "How many airbags does the Alcazar have?")[-1]
    assert done["error"] is None and done["engine"] == "local" and "6" in done["content"]
    assert agent._claude_ok is False
    _chat(signed_in, conv, "And the Creta?")  # during the cooldown Claude isn't called again
    assert len(calls) == 1
    from app.db import connect
    with connect() as conn:
        history = json.loads(conn.execute("SELECT api_messages FROM conversations WHERE id = ?", (conv,)).fetchone()[0])
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_unchecked_claude_does_not_delay_chat(library, signed_in, monkeypatch):
    started = []
    monkeypatch.setattr(agent, "_claude_ok", None)
    monkeypatch.setattr(agent, "start_claude_check", lambda force=False: started.append(1))
    monkeypatch.setattr(agent, "_client", None)  # a real request would fail: it must not be made
    conv = signed_in.post("/api/conversations").json()["id"]
    done = _chat(signed_in, conv, "How many airbags does the Creta have?")[-1]
    assert done["engine"] == "local" and done["error"] is None and started


def test_local_engine_compare_and_missing_brochure(library):
    from app import local_engine
    sources = {}
    md, q = local_engine.answer("Compare Alcazar vs Creta on safety and engine", [], sources)
    assert q.intent == "compare" and q.vehicles == ["Alcazar", "Creta"]
    assert "253 Nm" in md and "[S" in md and sources
    assert set(agent.CITE_RE.findall(md)) <= set(sources)  # every citation resolves to a brochure page
    md2, q2 = local_engine.answer("Should I choose the i20 or the Aura?", [], {})
    assert "i20" in q2.missing and "not" in md2.lower()  # says the brochures aren't in the library


def test_azure_foundry_client_and_params(signed_in, monkeypatch):
    import anthropic
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "my-claude")
    monkeypatch.setattr(agent, "_client", None)
    c = agent.client()
    assert isinstance(c, anthropic.AnthropicFoundry)
    assert str(c.base_url).startswith("https://my-claude.services.ai.azure.com/anthropic")
    assert agent.credentials_configured() and agent.provider().startswith("Microsoft Foundry")

    seen = {}

    class FakeMessages:
        def stream(self, **kwargs):
            seen.update(kwargs)
            return _FakeStream(BetaMessage.model_validate(
                _message("m", "end_turn", [{"type": "text", "text": "ok"}])))

    monkeypatch.setattr(agent, "_client", type("C", (), {"beta": type("B", (), {"messages": FakeMessages()})()})())
    conv = signed_in.post("/api/conversations").json()["id"]
    with signed_in.stream("POST", f"/api/conversations/{conv}/messages", json={"message": "hi"}) as r:
        list(r.iter_lines())
    assert "fallbacks" not in seen and "betas" not in seen  # Claude-API-only features are left out on Azure


def test_question_routing():
    from app import local_engine
    lib = ["Alcazar", "Creta", "i20", "Aura"]
    cases = {
        "City driver, wants an automatic and good safety: i20 or Aura?": "recommend",
        "I drive in the city and want an automatic. i20 or Aura?": "recommend",
        "Should I choose the i20 or the Aura?": "recommend",
        "Alcazar or Creta: which has more power?": "compare",
        "Compare the Alcazar and the Creta on engine and safety": "compare",
        "List all the features of the Hyundai Alcazar": "features",
        "How do the Alcazar variants differ?": "variants",
    }
    for question, intent in cases.items():
        assert local_engine.understand(question, lib, []).intent == intent, question
