# Hyundai Automotive Assistant

A responsive web app that answers questions about Hyundai vehicles using retrieval-augmented
generation (RAG) over uploaded PDF brochures. It explains specifications, tells variants apart,
compares vehicles in tables, and recommends a model for a customer's needs. Every fact in an answer
links to the brochure page it came from. When the brochures don't cover something, the assistant
says so instead of guessing.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Optional: Claude credentials in .env (see .env.example). Without them, chat runs offline.
uvicorn app.main:app --port 8000
```

Open http://localhost:8000 and choose **Create one** on the sign-in page to register with an email and
password. To restrict access to existing accounts, set `ALLOW_SIGNUP=false`; new accounts can then be
added with `python scripts/create_user.py someone@example.com`.

Go to **Brochures**, drag in PDF brochures (for example Alcazar, Creta, i20, Aura), wait for
**Indexed**, then ask questions in **Chat**.

On first start the app downloads the embedding model (about 70 MB) into `.models/`. After that it
runs offline on the CPU.

## Chat without an API key (offline mode)

Chat works with no API key at all. The offline engine ([app/local_engine.py](app/local_engine.py),
[app/offline.py](app/offline.py)) answers straight from the indexed brochure text:

- **Understands the question**: which vehicles are named (follow-ups reuse the previous ones), and
  whether it asks for features, a comparison, variants, a recommendation, or one specification.
- **Extracts facts** with precise patterns (engine, power, torque, transmission, fuel, airbags, ADAS,
  seating, dimensions, boot, tank, and safety, comfort and technology features). It skips footnotes,
  disclaimers and Hyundai brand pages that describe other models.
- **Composes the answer**: comparison tables with a citation in every cell, direct verdicts ("the
  Alcazar has more power: 160 PS vs 115 PS"), variant-wise availability tables rebuilt from the
  brochure's spec pages, and recommendations scored against the customer's stated needs, with
  trade-offs. Anything not found is written as "Not stated".

`CHAT_ENGINE=auto` (the default) uses Claude when it is configured and reachable. Reachability is
checked in the background at startup (and every 10 minutes while Claude is down), so a chat never
waits for it: until Claude is confirmed working, and whenever a Claude call fails, answers come from
the offline engine in well under a second. `CHAT_ENGINE=local` never calls Claude;
`CHAT_ENGINE=claude` never falls back.

**Optional local model.** If [Ollama](https://ollama.com) is running with `OLLAMA_MODEL`
(`qwen2.5:3b` by default) pulled, each offline answer also gets a short consultant-style summary,
written only from the extracted facts and clearly labelled:

```bash
winget install Ollama.Ollama      # or download from https://ollama.com
ollama pull qwen2.5:3b
```

The app picks it up automatically within a minute; no restart is needed.

## Deploying (Render, any Docker host)

The [Dockerfile](Dockerfile) runs the app on the port the host provides. Free hosts usually wipe the
disk on restart and have little memory, so the brochures in `seed/` ship **already indexed**
(`seed/library.db`: passages and vectors only, no accounts). An empty library loads them at startup
in under a second, with no PDF processing on the server. After changing the local library, rebuild
it with `python scripts/build_seed.py` and commit `seed/`.

## Tests

```bash
python -m pytest -q
```

The 17 end-to-end tests cover authentication, the upload and indexing pipeline, keyword and
semantic retrieval, the agent's tool loop with citations, the offline engine (comparisons,
follow-ups, missing brochures), falling back from Claude to offline, and conversation privacy.
Claude is replaced by a scripted fake, so the tests need no API key.

## Deliverables and where they live

| Requirement | Implementation |
|---|---|
| **Authentication** | Email + password ([app/auth.py](app/auth.py)). bcrypt password hashes; random session tokens stored only as SHA-256; HttpOnly, SameSite=Strict cookie; throttling after repeated failed logins; cross-origin POSTs rejected; strict Content-Security-Policy. Every page and API route except sign-in requires a session. |
| **Document management** | Upload one or many PDFs by drag-and-drop or file picker. The library table shows document name, vehicle model, upload date, processing status (Queued, Processing, Indexed, Failed, with the reason), and page and passage counts. Brochures can be viewed, re-tagged, re-indexed, or deleted. The vehicle model is auto-detected from the file name or first pages if left blank. |
| **Processing & indexing** | A background worker ([app/documents.py](app/documents.py)) extracts text page by page with PyMuPDF, converts detected spec tables to Markdown so variant columns stay aligned, splits pages into overlapping passages, embeds each passage, and stores everything in SQLite. |
| **RAG retrieval** | Hybrid search ([app/retrieval.py](app/retrieval.py)). **Semantic**: `BAAI/bge-small-en-v1.5` embeddings (384-dim, local ONNX via fastembed) with cosine similarity. **Keyword**: BM25. The two rankings are merged with Reciprocal Rank Fusion, and results can be filtered by vehicle model. Semantic search catches paraphrases ("how protected are occupants" finds the airbag passage). Keyword search catches exact terms (variant names, "253 Nm"). |
| **AI agent** | Claude (`claude-opus-5-5`, adaptive thinking) in a tool loop ([app/agent.py](app/agent.py)) with `search_brochures` and `list_brochures`. It searches each vehicle and each area (engine, safety, comfort, technology, performance) separately, then answers with structured sections and comparison tables. It cites sources as `[S<id>]`, writes "Not stated" for gaps, and states when the brochures don't support an answer. Recommendations restate the customer's requirements, compare against them, and give trade-offs. |
| **Chat UI** | Answers stream in with live search status. Comparison tables are styled, and citation chips open the PDF at the cited page. Conversation history is saved per user. |
| **Database** | SQLite ([app/db.py](app/db.py)) with tables for users, sessions, documents, chunks (text + embedding vector), conversations (the model's full message history), and messages (what the UI shows, plus cited sources). |
| **Responsive UI** | Desktop: navigation rail, conversation sidebar, and chat. Tablet: the conversation list becomes a slide-out drawer. Phone: the rail becomes a bottom tab bar, and layouts collapse to one column. |

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Claude API key (or use `ant auth login`) |
| `CHAT_ENGINE` | `auto` | `auto`: Claude when available, otherwise offline; `local`: offline only; `claude`: Claude only |
| `OLLAMA_MODEL` / `OLLAMA_URL` / `OLLAMA_ENABLED` | `qwen2.5:3b` / `http://127.0.0.1:11434` / `true` | Optional local model for summaries of offline answers |
| `ANTHROPIC_FOUNDRY_RESOURCE` / `ANTHROPIC_FOUNDRY_API_KEY` | – | Claude on Microsoft Foundry (Azure) instead of the Anthropic API |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `medium` | Answering model and reasoning effort |
| `EMBEDDINGS_ENABLED` / `EMBEDDING_MODEL` | `true` / `BAAI/bge-small-en-v1.5` | Semantic search; if disabled or unavailable, search falls back to keyword-only |
| `ALLOW_SIGNUP` | `true` | Allow account creation from the sign-in page (`false`: only the first account) |
| `COOKIE_SECURE` | `false` | Set `true` when served over HTTPS |
| `MAX_UPLOAD_MB` | `60` | Upload size limit |

Requests use Anthropic's server-side refusal fallback (`fallbacks: "default"`). If the safety
classifier declines a request, it is retried on the recommended fallback model.

## Limitations

- Offline answers are only as good as the PDF's text layout. Variant tables are rebuilt from the
  page layout, and rows the engine can't align reliably are left out rather than guessed.
- Scanned (image-only) brochures are rejected with a clear message, not OCR'd.
- The brochure library is shared by all signed-in users; conversations are private to each user.
  There are no admin roles.

## Layout

```
app/
  main.py         routes, security middleware, system status
  auth.py         passwords, sessions, throttling
  documents.py    upload, PDF + table extraction, chunking, embedding, background worker
  embeddings.py   local embedding model (fastembed)
  retrieval.py    hybrid BM25 + vector search with rank fusion
  agent.py        system prompt, tools, Claude tool loop, streaming, citations
  local_engine.py offline answer engine: fact extraction, tables, verdicts, recommendations
  offline.py      offline chat turn, follow-up vehicles, optional Ollama summary
  db.py           SQLite schema and migrations
static/           sign-in page, app UI, safe Markdown renderer
scripts/          create_user.py
tests/            end-to-end test suite
```
