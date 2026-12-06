// Minimal, safe Markdown renderer: all text is HTML-escaped before any markup is added.
// Supports headings, bold/italic, inline code, lists, tables, rules, paragraphs, and [S123] citations.
window.renderMarkdown = (function () {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  function inline(text, sources) {
    let s = esc(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
    s = s.replace(/(^|\W)_([^_]+)_(?=\W|$)/g, "$1<em>$2</em>");
    s = s.replace(/\[S(\d+)\]/g, (m, id) => {
      const src = sources && sources[id];
      if (!src) return '<sup class="cite missing" title="Source not available">?</sup>';
      const title = esc(`${src.filename}, page ${src.page}`);
      return `<a class="cite" href="/api/documents/${Number(src.doc_id)}/file#page=${Number(src.page)}" target="_blank" rel="noopener" title="${title}" data-sid="${id}">p.${Number(src.page)}</a>`;
    });
    return s;
  }

  const isTableRow = (l) => /^\s*\|.*\|\s*$/.test(l);
  const isSep = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
  const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

  return function render(md, sources) {
    const lines = (md || "").replace(/\r/g, "").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }

      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) { const n = Math.min(h[1].length + 1, 5); out.push(`<h${n}>${inline(h[2], sources)}</h${n}>`); i++; continue; }

      if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { out.push("<hr>"); i++; continue; }

      if (isTableRow(line) && i + 1 < lines.length && isSep(lines[i + 1])) {
        const head = cells(line);
        i += 2;
        const body = [];
        while (i < lines.length && isTableRow(lines[i])) { body.push(cells(lines[i])); i++; }
        out.push('<div class="table-wrap"><table><thead><tr>' +
          head.map((c) => `<th>${inline(c, sources)}</th>`).join("") + "</tr></thead><tbody>" +
          body.map((r) => "<tr>" + head.map((_, k) => `<td>${inline(r[k] || "", sources)}</td>`).join("") + "</tr>").join("") +
          "</tbody></table></div>");
        continue;
      }

      const listRe = /^\s*([-*+]|\d+[.)])\s+(.*)$/;
      if (listRe.test(line)) {
        const ordered = /^\s*\d/.test(line);
        const items = [];
        while (i < lines.length && listRe.test(lines[i])) {
          const m = lines[i].match(listRe);
          const nested = /^\s{2,}/.test(lines[i]);
          items.push(`<li${nested ? ' class="nested"' : ""}>${inline(m[2], sources)}</li>`);
          i++;
        }
        out.push(ordered ? `<ol>${items.join("")}</ol>` : `<ul>${items.join("")}</ul>`);
        continue;
      }

      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,4})\s/.test(lines[i]) &&
             !isTableRow(lines[i]) && !listRe.test(lines[i])) {
        para.push(inline(lines[i], sources));
        i++;
      }
      out.push(`<p>${para.join("<br>")}</p>`);
    }
    return out.join("\n");
  };
})();
