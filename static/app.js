(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const state = { convId: null, busy: false, docTimer: null, toastTimer: null };
  const TYPING = '<span class="typing"><i></i><i></i><i></i></span>';

  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    if (res.status === 401) { window.location.href = "/login"; throw new Error("signed out"); }
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
    }
    return res.json();
  }
  const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });

  function toast(text, isError = false) {
    const t = $("toast");
    t.textContent = text;
    t.classList.toggle("error", isError);
    t.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => t.classList.add("hidden"), 3200);
  }

  function relTime(iso) {
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 60) return "just now";
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    if (s < 7 * 86400) return `${Math.floor(s / 86400)} d ago`;
    return new Date(iso).toLocaleDateString();
  }

  // ---------------------------------------------------------------- navigation
  function showView(view) {
    document.querySelectorAll(".rail-item[data-view]").forEach((x) => x.classList.toggle("active", x.dataset.view === view));
    $("view-chat").classList.toggle("hidden", view !== "chat");
    $("view-docs").classList.toggle("hidden", view !== "docs");
    if (view === "docs") loadDocs(); else refreshLibrary();
  }
  document.querySelectorAll(".rail-item[data-view]").forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));
  $("library-chip").addEventListener("click", () => showView("docs"));
  $("logout").addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/login";
  });

  async function refreshLibrary() {
    const { documents } = await api("/api/documents");
    const ready = documents.filter((d) => d.status === "ready");
    const models = [...new Set(ready.map((d) => d.vehicle_model))];
    const chip = $("library-chip");
    chip.classList.toggle("ok", ready.length > 0);
    chip.classList.toggle("empty", ready.length === 0);
    $("library-text").textContent = ready.length
      ? `${ready.length} brochure${ready.length > 1 ? "s" : ""} · ${models.slice(0, 4).join(", ")}${models.length > 4 ? "…" : ""}`
      : "No brochures indexed. Upload one";
  }

  // conversation drawer (tablet / phone)
  const openDrawer = (open) => {
    $("sidebar").classList.toggle("open", open);
    $("backdrop").classList.toggle("hidden", !open);
  };
  $("drawer-btn").addEventListener("click", () => openDrawer(true));
  $("backdrop").addEventListener("click", () => openDrawer(false));

  async function loadSystem() {
    const s = await api("/api/system");
    const chip = $("engine-chip");
    chip.classList.toggle("keyword", s.retrieval !== "hybrid");
    $("engine-text").textContent = s.retrieval === "hybrid"
      ? "Hybrid retrieval: semantic + keyword"
      : "Keyword retrieval (embedding model unavailable)";
    chip.title = `Embeddings: ${s.embedding_model} · Answers: ${s.claude_active ? s.llm_model : "offline brochure engine"}`;
  }

  // ---------------------------------------------------------------- conversations
  async function loadConversations() {
    const { conversations } = await api("/api/conversations");
    const list = $("conv-list");
    list.innerHTML = "";
    $("conv-empty").classList.toggle("hidden", conversations.length > 0);
    for (const c of conversations) {
      const li = document.createElement("li");
      li.className = "conv" + (c.id === state.convId ? " active" : "");
      li.innerHTML = `<div class="conv-title"><span>${esc(c.title)}</span><small>${esc(relTime(c.updated_at))}</small></div>
        <button class="icon-btn" title="Delete conversation">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>
        </button>`;
      li.querySelector(".conv-title").addEventListener("click", () => { openDrawer(false); openConversation(c.id); });
      li.querySelector("button").addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm("Delete this conversation?")) return;
        await api(`/api/conversations/${c.id}`, { method: "DELETE" });
        if (state.convId === c.id) newConversationView();
        loadConversations();
        toast("Conversation deleted");
      });
      if (c.id === state.convId) $("chat-title").textContent = c.title;
      list.appendChild(li);
    }
  }

  function newConversationView() {
    state.convId = null;
    $("messages").innerHTML = "";
    $("messages").appendChild(welcome);
    $("chat-title").textContent = "New conversation";
    document.querySelectorAll(".conv").forEach((x) => x.classList.remove("active"));
    $("chat-input").focus();
  }

  async function openConversation(id) {
    if (state.busy) return;
    const conv = await api(`/api/conversations/${id}`);
    state.convId = id;
    $("chat-title").textContent = conv.title;
    $("messages").innerHTML = "";
    for (const m of conv.messages) addMessage(m.role, m.content, m.sources);
    loadConversations();
    scrollDown();
  }

  // ---------------------------------------------------------------- messages
  const welcome = $("welcome");

  function sourcesHtml(sources) {
    const entries = Object.values(sources || {});
    if (!entries.length) return "";
    const seen = new Map();
    for (const s of entries) {
      const key = `${s.doc_id}:${s.page}`;
      if (!seen.has(key)) seen.set(key, s);
    }
    const items = [...seen.values()].sort((a, b) => a.model.localeCompare(b.model) || a.page - b.page)
      .map((s) => `<a href="/api/documents/${Number(s.doc_id)}/file#page=${Number(s.page)}" target="_blank" rel="noopener" title="${esc(s.filename)}">
        <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2"><path d="M7 3h7l5 5v13H7z"/></svg>
        ${esc(s.model)} · p.${Number(s.page)}</a>`);
    return `<div class="sources"><span class="sources-label">Sources</span>${items.join("")}</div>`;
  }

  function addMessage(role, content, sources) {
    const el = document.createElement("div");
    el.className = `msg ${role}`;
    if (role === "user") {
      el.innerHTML = `<div class="bubble">${esc(content).replace(/\n/g, "<br>")}</div>`;
    } else {
      el.innerHTML = `<div class="avatar">H</div><div class="bubble"><div class="md">${renderMarkdown(content, sources)}</div>${sourcesHtml(sources)}</div>`;
    }
    $("messages").appendChild(el);
    return el;
  }

  const scrollDown = () => { const m = $("messages"); m.scrollTop = m.scrollHeight; };
  const joinText = (a, b) => (a && b ? `${a.trim()}\n\n${b}` : a || b);

  async function send(text) {
    if (state.busy || !text.trim()) return;
    state.busy = true;
    $("send").disabled = true;
    welcome.remove();

    try {
      if (!state.convId) {
        const c = await api("/api/conversations", json("POST"));
        state.convId = c.id;
        $("chat-title").textContent = text.slice(0, 70);
      }
      addMessage("user", text);
      const el = addMessage("assistant", "", {});
      const md = el.querySelector(".md");
      const status = document.createElement("div");
      status.className = "status";
      const setStatus = (t) => { status.innerHTML = t ? `${TYPING}<span>${esc(t)}</span>` : ""; };
      setStatus("Thinking…");
      el.querySelector(".bubble").prepend(status);
      scrollDown();

      const res = await fetch(`/api/conversations/${state.convId}/messages`, json("POST", { message: text }));
      if (res.status === 401) { window.location.href = "/login"; return; }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.detail || "Request failed");
      }

      // Stream: text deltas, tool status, retrieved sources, and a final "done" event.
      let committed = "", round = "", sources = {};
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      const paint = () => { md.innerHTML = renderMarkdown(joinText(committed, round), sources); scrollDown(); };
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
          if (!raw.startsWith("data: ")) continue;
          const ev = JSON.parse(raw.slice(6));
          if (ev.type === "round_start") { committed = joinText(committed, round); round = ""; }
          else if (ev.type === "round_reset") { round = ""; paint(); }
          else if (ev.type === "text") { setStatus(""); round += ev.text; paint(); }
          else if (ev.type === "status") { setStatus(ev.text); }
          else if (ev.type === "sources") { sources = ev.sources; }
          else if (ev.type === "done") {
            status.remove();
            md.innerHTML = renderMarkdown(ev.content, ev.sources);
            el.querySelector(".bubble").insertAdjacentHTML("beforeend", sourcesHtml(ev.sources));
            scrollDown();
          }
        }
      }
      loadConversations();
    } catch (err) {
      if (err.message !== "signed out") addMessage("assistant", `**Error:** ${err.message}`, {});
    } finally {
      state.busy = false;
      $("send").disabled = false;
      $("chat-input").focus();
    }
  }

  const input = $("chat-input");
  const autosize = () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 180) + "px"; };
  input.addEventListener("input", autosize);
  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value;
    input.value = "";
    autosize();
    send(text);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chat-form").requestSubmit(); }
  });
  document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => send(b.dataset.prompt)));
  $("new-chat").addEventListener("click", () => { if (!state.busy) { openDrawer(false); newConversationView(); } });

  // ---------------------------------------------------------------- documents
  const STATUS = { queued: "Queued", processing: "Processing", ready: "Indexed", failed: "Failed" };
  const PENCIL = '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 20h4L19 9l-4-4L4 16z"/></svg>';

  async function loadDocs() {
    const { documents } = await api("/api/documents");
    const rows = $("doc-rows");
    rows.innerHTML = "";
    $("doc-empty").classList.toggle("hidden", documents.length > 0);
    $("stat-total").textContent = documents.length;
    $("stat-ready").textContent = documents.filter((d) => d.status === "ready").length;
    $("stat-pending").textContent = documents.filter((d) => d.status === "queued" || d.status === "processing").length;
    $("stat-models").textContent = new Set(documents.map((d) => d.vehicle_model)).size;

    for (const d of documents) {
      const tr = document.createElement("tr");
      const when = new Date(d.uploaded_at);
      tr.innerHTML = `
        <td><div class="doc-name"><span class="file-icon">PDF</span><div>
          <a href="/api/documents/${d.id}/file" target="_blank" rel="noopener">${esc(d.filename)}</a>
          <div class="muted tiny">${(d.size_bytes / 1048576).toFixed(1)} MB${d.uploaded_by ? " · " + esc(d.uploaded_by) : ""}</div>
        </div></div></td>
        <td><button class="model-pill" title="Change vehicle model">${esc(d.vehicle_model)} ${PENCIL}</button></td>
        <td class="small"><div>${esc(when.toLocaleDateString())}</div><div class="muted tiny">${esc(when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }))}</div></td>
        <td><span class="badge ${esc(d.status)}">${STATUS[d.status] || esc(d.status)}</span>
            ${d.error ? `<div class="error-text">${esc(d.error)}</div>` : ""}</td>
        <td class="small">${d.page_count ?? "–"}${d.chunk_count ? `<div class="muted tiny">${d.chunk_count} passages</div>` : ""}</td>
        <td class="actions">
          <a class="btn ghost xs" href="/api/documents/${d.id}/file" target="_blank" rel="noopener">View</a>
          <button class="btn ghost xs reprocess">Re-index</button>
          <button class="btn danger xs delete">Delete</button>
        </td>`;
      tr.querySelector(".model-pill").addEventListener("click", async () => {
        const v = prompt("Vehicle model for this brochure:", d.vehicle_model);
        if (v && v.trim()) {
          await api(`/api/documents/${d.id}`, json("PATCH", { vehicle_model: v }));
          toast("Vehicle model updated");
          loadDocs();
        }
      });
      tr.querySelector(".reprocess").addEventListener("click", async () => {
        await api(`/api/documents/${d.id}/reprocess`, { method: "POST" });
        toast("Re-indexing started");
        loadDocs();
      });
      tr.querySelector(".delete").addEventListener("click", async () => {
        if (!confirm(`Delete "${d.filename}"? It will no longer be used to answer questions.`)) return;
        await api(`/api/documents/${d.id}`, { method: "DELETE" });
        toast("Brochure deleted");
        loadDocs();
      });
      rows.appendChild(tr);
    }
    clearTimeout(state.docTimer);
    if (documents.some((d) => d.status === "queued" || d.status === "processing")) {
      state.docTimer = setTimeout(loadDocs, 2000);
    }
  }

  // upload: drag & drop or browse
  const fileInput = $("upload-file");
  const dz = $("dropzone");
  function updateDropzone() {
    const files = [...fileInput.files];
    dz.classList.toggle("has-files", files.length > 0);
    $("upload-btn").disabled = files.length === 0;
    if (files.length) {
      $("dz-title").textContent = files.length === 1 ? files[0].name : `${files.length} files selected`;
      $("dz-sub").textContent = `${(files.reduce((n, f) => n + f.size, 0) / 1048576).toFixed(1)} MB · click to change`;
    } else {
      $("dz-title").innerHTML = "Drop PDF brochures here, or <u>browse</u>";
      $("dz-sub").textContent = "PDF only · up to 60 MB each";
    }
  }
  fileInput.addEventListener("change", updateDropzone);
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => {
    const pdfs = [...e.dataTransfer.files].filter((f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) { toast("Only PDF files can be uploaded", true); return; }
    const dt = new DataTransfer();
    pdfs.forEach((f) => dt.items.add(f));
    fileInput.files = dt.files;
    updateDropzone();
  });

  $("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = [...fileInput.files];
    if (!files.length) return;
    $("upload-btn").disabled = true;
    $("upload-btn").textContent = "Uploading…";
    $("upload-error").textContent = "";
    const errors = [];
    for (const f of files) {
      const fd = new FormData();
      fd.append("file", f);
      fd.append("vehicle_model", $("upload-model").value);
      try { await api("/api/documents", { method: "POST", body: fd }); }
      catch (err) { errors.push(`${f.name}: ${err.message}`); }
    }
    $("upload-error").textContent = errors.join(" ");
    $("upload-form").reset();
    $("upload-btn").textContent = "Upload & index";
    updateDropzone();
    if (files.length > errors.length) toast(`${files.length - errors.length} brochure(s) uploaded. Indexing…`);
    loadDocs();
  });

  // ---------------------------------------------------------------- init
  (async () => {
    const me = await api("/api/auth/me");
    const name = (me.full_name || "").trim();
    const initials = name ? name.split(/\s+/).slice(0, 2).map((w) => w[0]).join("") : me.email.charAt(0);
    $("user-initial").textContent = initials;
    $("user-initial").title = name ? `${name} · ${me.email}` : me.email;
    if (name) $("welcome-title").textContent = `Hi ${name.split(/\s+/)[0]}, how can I help you choose a Hyundai?`;
    const { models } = await api("/api/models");
    $("model-options").innerHTML = models.map((m) => `<option value="${esc(m)}">`).join("");
    loadConversations();
    refreshLibrary();
    loadSystem();
  })();
})();
