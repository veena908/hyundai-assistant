"""The automotive-consultant agent: Claude + brochure-retrieval tools, streamed to the browser.

Claude decides what to look up. For a comparison it searches each vehicle (and each aspect)
separately, then answers using only the retrieved passages. Every passage carries a source ID
([S<chunk id>]) that the answer cites and the UI resolves to a brochure page.
"""
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Iterator

import anthropic

from . import offline, retrieval
from .config import CHAT_ENGINE, CLAUDE_EFFORT, CLAUDE_MODEL, MAX_TOOL_ROUNDS
from .db import connect, now_iso
from .documents import canonical_model

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_client: anthropic.Anthropic | None = None


NO_CREDENTIALS = ("Claude isn't configured on the server, so I can't answer yet. In the project's .env file, set "
                  "either ANTHROPIC_API_KEY (Anthropic) or ANTHROPIC_FOUNDRY_API_KEY + ANTHROPIC_FOUNDRY_RESOURCE "
                  "(Azure), then restart the server.")


class MissingCredentials(Exception):
    pass


def using_foundry() -> bool:
    """Claude on Microsoft Foundry (Azure) when its key and resource/endpoint are set."""
    return bool(os.environ.get("ANTHROPIC_FOUNDRY_API_KEY") and
                (os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE") or os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")))


def provider() -> str:
    return "Microsoft Foundry (Azure)" if using_foundry() else "Anthropic API"


def credentials_configured() -> bool:
    """True if the SDK can find credentials: Foundry, an API key / auth token, or an `ant auth login` profile."""
    if using_foundry():
        return True
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if os.environ.get("ANTHROPIC_PROFILE") or os.environ.get("ANTHROPIC_FEDERATION_RULE_ID"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


CLAUDE_RECHECK_S = 600    # while Claude is down, re-check it in the background this often
_claude_ok: bool | None = None   # None: not checked yet; chats never wait for a check
_last_check = 0.0
_check_lock = threading.Lock()


def _check_claude() -> None:
    """Background health check: one tiny request. Chat uses Claude only after it succeeds."""
    global _claude_ok
    try:
        client().with_options(max_retries=0, timeout=30).messages.create(
            model=CLAUDE_MODEL, max_tokens=1, messages=[{"role": "user", "content": "ping"}])
        _claude_ok = True
        log.info("Claude is reachable; chat will use it")
    except Exception as exc:
        _claude_ok = False
        log.warning("Claude not reachable (%s); chat answers offline, re-checking in %d min",
                    type(exc).__name__, CLAUDE_RECHECK_S // 60)


def start_claude_check(force: bool = False) -> None:
    """Start a background check if Claude might be usable and none ran recently."""
    global _last_check
    if CHAT_ENGINE != "auto" or not credentials_configured():
        return
    with _check_lock:
        if not force and (_claude_ok is True or time.time() - _last_check < CLAUDE_RECHECK_S):
            return
        _last_check = time.time()
    threading.Thread(target=_check_claude, daemon=True, name="claude-check").start()


def claude_enabled() -> bool:
    """Whether this turn should try Claude (otherwise the offline engine answers instantly)."""
    if CHAT_ENGINE == "local":
        return False
    if CHAT_ENGINE == "claude":
        return True
    if not credentials_configured():
        return False
    if _claude_ok is not True:
        start_claude_check()
    return _claude_ok is True


def engine_status() -> dict:
    return {"chat_engine": CHAT_ENGINE, "claude_active": claude_enabled(),
            "claude_checked": _claude_ok is not None,
            "local_summary_model": offline.OLLAMA_MODEL if offline.ollama_ready() else None}


class _UseOffline(Exception):
    pass


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        # In auto mode the offline engine is the fallback, so fail over quickly instead of retrying at length.
        opts = {"max_retries": 0} if CHAT_ENGINE == "auto" else {}
        if using_foundry():
            # Reads ANTHROPIC_FOUNDRY_API_KEY and ANTHROPIC_FOUNDRY_RESOURCE (or ANTHROPIC_FOUNDRY_BASE_URL).
            _client = anthropic.AnthropicFoundry(**opts)
        else:
            _client = anthropic.Anthropic(**opts)  # ANTHROPIC_API_KEY, or an `ant auth login` profile
    return _client


SYSTEM_PROMPT = """You are a Hyundai automotive consultant working at a dealership. Customers and sales staff ask you about Hyundai vehicles, and you answer from the official Hyundai brochures in the document library. You explain specifications, tell variants apart, compare vehicles, and recommend the model and variant that fits a customer's needs.

## Where your facts come from
The brochures are your only source of vehicle facts. Use the search_brochures tool to find them; you have no other knowledge you may rely on for specifications, features, prices, or variant contents. If a brochure for a vehicle is not in the library, or the passages you find do not state a fact, say so plainly ("The Creta brochure doesn't state the boot capacity") rather than filling the gap from general knowledge. Never estimate, round, or infer a number that is not written in a passage. When two passages disagree, show both and cite each.

The user's turn starts with a note listing which vehicles currently have indexed brochures. Treat it as the library's contents.

## How to research
- Search before answering any question about a vehicle. Prefer several narrow searches over one broad one: search each vehicle separately (set vehicle_model) and each aspect separately (e.g. "engine displacement power torque", "airbags ADAS safety", "infotainment screen connected car", "seats ventilated sunroof comfort", "dimensions boot space", "variant feature list").
- Variant questions need the variant-wise feature tables or spec sheets; search for the variant names and "variant" or "trim" wording.
- Brochure tables are extracted from PDFs and can be misaligned. Read column headers carefully, and if you cannot tell which variant or engine a value belongs to, say that it is ambiguous instead of guessing.
- Stop searching once you have what you need, or once a couple of targeted searches show the brochure does not cover the point.

## How to answer
- Lead with the direct answer, then the detail.
- Use Markdown. Use headings for multi-part answers and bullet lists for feature lists.
- For any comparison (vehicles, variants, engines), include a Markdown table with one column per item compared and one row per attribute, grouped by area: Engine & Performance, Safety, Comfort & Convenience, Technology, and Dimensions/Practicality where relevant. Write "Not stated" in a cell the brochures don't cover.
- For a recommendation, first restate the customer's requirements as you understood them (budget, seating, city/highway use, fuel type, transmission, priorities). Then compare the candidates against those requirements, recommend one (and a variant, if the brochures support it), and state the trade-offs. If a deciding requirement is missing, give a provisional recommendation and ask the one or two questions that would settle it. Pricing is only discussed if a brochure states it.
- Cite every factual claim with the source ID of the passage it came from, in square brackets right after the claim, e.g. "6 airbags are standard [S412]". In tables, put the citation in the cell. Only cite IDs that appeared in your search results.
- Don't add a Sources section at the end; the interface lists the cited brochure pages automatically.
- Keep the tone of a knowledgeable, honest consultant: helpful, specific, never pushy, and clear about what the brochures do not say."""

TOOLS = [
    {
        "name": "search_brochures",
        "description": (
            "Search the indexed Hyundai brochures and return the most relevant passages, each with a "
            "source ID, brochure name, vehicle model, and page number. Use focused keyword-style queries "
            "(e.g. 'Alcazar diesel engine power torque', 'Creta airbags ADAS'). Set vehicle_model to "
            "restrict results to one vehicle; call the tool once per vehicle when comparing."
        ),
        "eager_input_streaming": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords describing the information needed."},
                "vehicle_model": {
                    "type": "string",
                    "description": "Optional. Restrict to one vehicle, e.g. 'Alcazar', 'Creta', 'i20', 'Aura'.",
                },
                "top_k": {"type": "integer", "description": "Passages to return, 1-12. Default 6."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_brochures",
        "description": "List the vehicle models and brochure files that are currently indexed and searchable.",
        "eager_input_streaming": True,
        "input_schema": {"type": "object", "properties": {}},
    },
]

CITE_RE = re.compile(r"\[S(\d+)\]")


# ---------------------------------------------------------------- tools
def _library_note() -> str:
    models = retrieval.available_models()
    if not models:
        return "[Library note: no brochures are indexed yet. Tell the user to upload brochures on the Documents page.]"
    lines = [f"- {m}: {', '.join(files)}" for m, files in models.items()]
    return "[Library note: brochures currently indexed]\n" + "\n".join(lines)


def _run_search(args: dict, sources: dict) -> tuple[str, bool]:
    query = args.get("query")
    model = args.get("vehicle_model")
    top_k = args.get("top_k", 6)
    if not isinstance(query, str) or not query.strip():
        return "Invalid input: 'query' must be a non-empty string.", True
    if model is not None and not isinstance(model, str):
        return "Invalid input: 'vehicle_model' must be a string.", True
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        top_k = 6
    top_k = max(1, min(12, top_k))

    available = retrieval.available_models()
    if model and model.strip():
        canon = canonical_model(model)
        match = next((m for m in available if m.lower() == canon.lower()), None)
        if match is None:
            return (f"No indexed brochure for '{model}'. Indexed vehicles: "
                    f"{', '.join(available) or 'none'}. Tell the user this vehicle's brochure is not available."), False
        model = match
    else:
        model = None

    hits = retrieval.search(query, model, top_k)
    if not hits:
        scope = f" in the {model} brochure" if model else ""
        return f"No passages matched '{query}'{scope}. Try different keywords, or conclude the brochure does not cover it.", False

    parts = []
    for h in hits:
        sid = str(h["id"])
        sources[sid] = {"doc_id": h["doc_id"], "filename": h["filename"],
                        "model": h["vehicle_model"], "page": h["page"]}
        parts.append(f"[S{sid}] {h['vehicle_model']} | {h['filename']} | page {h['page']}\n{h['text']}")
    return "\n\n---\n\n".join(parts), False


def _run_tool(name: str, args, sources: dict) -> tuple[str, bool]:
    if not isinstance(args, dict):
        return json.dumps({"INVALID_JSON": json.dumps(args)}), True
    if name == "search_brochures":
        return _run_search(args, sources)
    if name == "list_brochures":
        models = retrieval.available_models()
        return (json.dumps(models, indent=1) if models else "No brochures are indexed."), False
    return f"Unknown tool: {name}", True


# ---------------------------------------------------------------- history helpers
def _block_to_param(block) -> dict:
    d = block.model_dump(mode="json", by_alias=True, exclude_none=True)
    d.pop("parsed_output", None)  # client-side helper field, not part of the API schema
    return d


def _content_for_history(content) -> list[dict]:
    """Assistant content to append to history, following the fallback echo rule: after a
    mid-output model fallback, drop thinking / tool_use blocks that precede the last boundary."""
    blocks = [_block_to_param(b) for b in content]
    last_fb = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    if last_fb < 0:
        return blocks
    drop = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}
    return [b for i, b in enumerate(blocks) if i >= last_fb or b.get("type") not in drop]


def _runnable_tool_uses(content) -> list:
    """tool_use blocks the model wants run (only those after the last fallback boundary)."""
    last_fb = max((i for i, b in enumerate(content) if b.type == "fallback"), default=-1)
    return [b for i, b in enumerate(content) if b.type == "tool_use" and i > last_fb]


# ---------------------------------------------------------------- conversation turn
def run_turn(conversation_id: int, user_text: str) -> Iterator[dict]:
    """Run one user turn. Yields UI events; persists messages when done."""
    global _claude_ok, _last_check
    prev_vehicles = offline.previous_vehicles(conversation_id)
    use_claude = claude_enabled()
    with connect() as conn:
        row = conn.execute("SELECT api_messages FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        conn.execute("INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                     (conversation_id, user_text, now_iso()))
    history: list = json.loads(row["api_messages"])
    new_msgs: list = [{"role": "user", "content": [
        {"type": "text", "text": _library_note()},
        {"type": "text", "text": user_text},
    ]}]

    sources: dict[str, dict] = {}
    answer_parts: list[str] = []
    error: str | None = None
    rounds = 0
    json_retries = 0
    streamed = False        # any Claude text already shown to the user
    can_fall_back = False   # the failure was infrastructure (key, network, service), not the answer itself
    engine = "claude"

    try:
        if not use_claude:
            raise _UseOffline()
        if _client is None and not credentials_configured():
            raise MissingCredentials()
        while True:
            round_text: list[str] = []
            yield {"type": "round_start"}
            params = dict(
                model=CLAUDE_MODEL,
                max_tokens=64000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=history + new_msgs,
                thinking={"type": "adaptive"},
                output_config={"effort": CLAUDE_EFFORT},
                cache_control={"type": "ephemeral"},
            )
            if not using_foundry():
                # Server-side refusal fallback is a Claude API feature; Foundry doesn't offer it.
                params.update(betas=[FALLBACK_BETA], fallbacks="default")
            if rounds >= MAX_TOOL_ROUNDS:
                params["tool_choice"] = {"type": "none"}  # research budget spent: answer now
            try:
                with client().beta.messages.stream(**params) as stream:
                    for event in stream:
                        if event.type == "text":
                            round_text.append(event.text)
                            streamed = True
                            yield {"type": "text", "text": event.text}
                        elif event.type == "content_block_start" and event.content_block.type == "fallback":
                            yield {"type": "status", "text": "Continuing on a fallback model..."}
                        elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                            yield {"type": "status", "text": "Searching the brochures..."}
                    response = stream.get_final_message()
                json_retries = 0
            except ValueError:
                # Tool input the SDK could not parse at all: re-issue this round (bounded).
                json_retries += 1
                if json_retries > 2:
                    raise
                yield {"type": "round_reset"}
                continue

            if response.stop_reason == "refusal":
                error = "The model declined to answer this request. Try rephrasing the question."
                yield {"type": "round_reset"}
                break

            new_msgs.append({"role": "assistant", "content": _content_for_history(response.content)})
            if round_text:
                answer_parts.append("".join(round_text))

            if response.stop_reason == "pause_turn":
                continue
            tool_uses = _runnable_tool_uses(response.content)
            if not tool_uses:
                if response.stop_reason == "max_tokens":
                    answer_parts.append("\n\n_(Answer cut off: length limit reached.)_")
                break
            if response.stop_reason == "max_tokens":
                raise RuntimeError("A tool call was cut off by the output limit.")

            results = []
            for tu in tool_uses:
                args = tu.input
                if tu.name == "search_brochures" and isinstance(args, dict):
                    label = args.get("query", "")
                    if args.get("vehicle_model"):
                        label = f"{args['vehicle_model']}: {label}"
                    yield {"type": "status", "text": f"Searching brochures - {label}"}
                content, is_error = _run_tool(tu.name, args, sources)
                results.append({"type": "tool_result", "tool_use_id": tu.id,
                                "content": content, "is_error": is_error})
            new_msgs.append({"role": "user", "content": results})
            yield {"type": "sources", "sources": sources}
            rounds += 1

    except _UseOffline:
        pass
    except MissingCredentials:
        error = NO_CREDENTIALS
        can_fall_back = True
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
            anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
        error = _api_error_message(exc)
        can_fall_back = True
    except TypeError as exc:
        # The SDK raises TypeError when it finds no credentials at request time.
        if "authentication method" not in str(exc):
            log.exception("Chat turn failed")
            error = "Something went wrong while answering. Please try again."
        else:
            error = NO_CREDENTIALS
            can_fall_back = True
    except Exception:
        log.exception("Chat turn failed")
        error = "Something went wrong while answering. Please try again."

    fallback = CHAT_ENGINE != "claude" and (not use_claude or (error and can_fall_back and not streamed))
    if fallback:
        if use_claude:
            log.warning("Claude unavailable (%s); answering offline, re-checking in %d min", error, CLAUDE_RECHECK_S // 60)
            _claude_ok, _last_check = False, time.time()
            yield {"type": "round_reset"}
        reason = ""
        error, answer_parts, sources, engine = None, [], {}, "local"
        new_msgs = new_msgs[:1]
        yield {"type": "round_start"}
        try:
            for ev in offline.run(user_text, prev_vehicles, sources, reason):
                if ev["type"] == "final":
                    answer_parts = [ev["text"]]
                else:
                    yield ev
            new_msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer_parts[0]}]})
        except Exception:
            log.exception("Offline answer failed")
            error = "Something went wrong while reading the brochures. Please try again."

    answer = "\n\n".join(p.strip() for p in answer_parts if p.strip())
    cited = {sid: sources[sid] for sid in dict.fromkeys(CITE_RE.findall(answer)) if sid in sources}
    if error:
        answer = (answer + "\n\n" if answer else "") + f"**Error:** {error}"

    with connect() as conn:
        if error is None:
            # A failed turn is left out of the model's history (append-only), so the next turn
            # continues from the last completed one.
            history.extend(new_msgs)
        conn.execute("INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, 'assistant', ?, ?, ?)",
                     (conversation_id, answer, json.dumps(cited), now_iso()))
        conn.execute("UPDATE conversations SET api_messages = ?, updated_at = ? WHERE id = ?",
                     (json.dumps(history), now_iso(), conversation_id))

    yield {"type": "done", "content": answer, "sources": cited, "error": error, "engine": engine}


def _api_error_message(exc: Exception) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return ("The configured key was rejected (invalid or revoked). Check the key in .env "
                f"({'ANTHROPIC_FOUNDRY_API_KEY' if using_foundry() else 'ANTHROPIC_API_KEY'}) and restart the server.")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "The key doesn't have permission to use this model. Check the key's access settings."
    if isinstance(exc, anthropic.NotFoundError):
        return (f"Model or deployment '{CLAUDE_MODEL}' wasn't found. "
                + ("On Azure, CLAUDE_MODEL must equal your Foundry deployment name, and "
                   "ANTHROPIC_FOUNDRY_RESOURCE must be the resource name." if using_foundry()
                   else "Check CLAUDE_MODEL in .env."))
    if isinstance(exc, anthropic.RateLimitError):
        return "The Claude API is rate-limiting requests. Wait a moment and try again."
    if isinstance(exc, anthropic.APIStatusError):
        log.error("Claude API error %s", exc.status_code)
        return f"Claude API error ({exc.status_code}). Please try again."
    return "Could not reach the Claude API. Check the network connection."

