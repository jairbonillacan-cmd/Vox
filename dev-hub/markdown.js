// Renderizador Markdown ligero (sin dependencias) + exportadores de Changelog / Discord.

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderInline(raw) {
  const codeSpans = [];
  let text = escapeHtml(raw).replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  text = text
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^\w])__([^_\n]+)__(?=[^\w]|$)/g, "$1<strong>$2</strong>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
    .replace(/(^|[^\w])_([^_\s][^_\n]*?)_(?=[^\w]|$)/g, "$1<em>$2</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );

  return text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)] || "");
}

export function renderInlineMarkdown(raw) {
  return renderInline(raw);
}

export function renderMarkdown(source) {
  const lines = String(source ?? "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Bloque de código con triple backtick
    const fenceMatch = line.match(/^```([\w-]*)\s*$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] || "text";
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      i += 1; // saltar cierre ```
      const rawCode = codeLines.join("\n");
      const escaped = escapeHtml(rawCode);
      const b64 = encodeURIComponent(rawCode);
      out.push(
        `<div class="md-code-block"><div class="md-code-head"><span>${escapeHtml(
          lang
        )}</span><button type="button" class="btn-ghost-xs" data-copy-code="${b64}">Copiar</button></div><pre><code>${escaped}</code></pre></div>`
      );
      continue;
    }

    // Línea vacía
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Separador horizontal
    if (/^(-{3,}|\*{3,}|_{3,})\s*$/.test(line.trim())) {
      out.push("<hr />");
      i += 1;
      continue;
    }

    // Encabezados
    const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const level = hMatch[1].length;
      out.push(`<h${level}>${renderInline(hMatch[2])}</h${level}>`);
      i += 1;
      continue;
    }

    // Cita / Blockquote
    if (line.startsWith("> ")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].startsWith("> ")) {
        quoteLines.push(renderInline(lines[i].slice(2)));
        i += 1;
      }
      out.push(`<blockquote>${quoteLines.join("<br />")}</blockquote>`);
      continue;
    }

    // Lista desordenada o checklist
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const body = lines[i].replace(/^\s*[-*]\s+/, "");
        const checkMatch = body.match(/^\[( |x|X)\]\s+(.+)$/);
        if (checkMatch) {
          const checked = checkMatch[1].toLowerCase() === "x";
          items.push(
            `<li class="md-check ${checked ? "done" : ""}"><span>${checked ? "☑" : "☐"}</span> ${renderInline(
              checkMatch[2]
            )}</li>`
          );
        } else {
          items.push(`<li>${renderInline(body)}</li>`);
        }
        i += 1;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Lista ordenada
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const body = lines[i].replace(/^\s*\d+\.\s+/, "");
        items.push(`<li>${renderInline(body)}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Párrafo normal
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].startsWith("```") &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !lines[i].startsWith("> ") &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      para.push(renderInline(lines[i]));
      i += 1;
    }
    out.push(`<p>${para.join("<br />")}</p>`);
  }

  return out.join("\n");
}

const CAT_LABELS = {
  breaking: "⚠️ Breaking / Migración",
  added: "✨ Nuevo",
  changed: "⚡ Mejorado",
  fixed: "🐛 Corregido",
  tech: "🔧 Técnico / Motor",
};
const CAT_ORDER = ["breaking", "added", "changed", "fixed", "tech"];
const STATUS_LABELS = {
  released: "Publicado",
  dev: "En Desarrollo",
  draft: "Borrador",
  planned: "Planeado",
};

export function releaseToMarkdown(rel) {
  const badge = STATUS_LABELS[rel.status] || rel.status;
  const codename = rel.codename ? ` — ${rel.codename}` : "";
  const lines = [`## [v${rel.version}]${codename} (${rel.date || "Sin fecha"}) — _${badge}_`, ""];
  if (rel.summary) {
    lines.push(rel.summary.trim(), "");
  }
  if (Array.isArray(rel.highlights) && rel.highlights.length > 0) {
    lines.push("**Destacados:**");
    for (const h of rel.highlights) {
      if (h && h.trim()) lines.push(`- ${h.trim()}`);
    }
    lines.push("");
  }
  for (const cat of CAT_ORDER) {
    const items = (rel.entries || []).filter((e) => e.category === cat);
    if (!items.length) continue;
    lines.push(`### ${CAT_LABELS[cat]}`);
    for (const item of items) {
      const crateTag = item.crate ? `**\`${item.crate}\`**: ` : "";
      const refTag = item.ref ? ` _(${item.ref})_` : "";
      lines.push(`- ${crateTag}${item.text}${refTag}`);
    }
    lines.push("");
  }
  return lines.join("\n").trim();
}

export function allReleasesToChangelog(releases) {
  const header = [
    "# Changelog — Vox Engine",
    "",
    "Registro oficial de versiones, hitos técnicos y cambios notables de **Vox**.",
    "Generado y sincronizado desde **Vox Dev Hub** (`docs/dev-hub.json`).",
    "",
  ];
  const body = (releases || []).map((r) => `${releaseToMarkdown(r)}\n\n---`).join("\n\n");
  return `${header.join("\n")}\n${body}\n`;
}

export function releaseToDiscordPost(rel) {
  const codename = rel.codename ? ` — ${rel.codename}` : "";
  const lines = [
    `# 🚀 Vox v${rel.version}${codename}`,
    rel.summary ? `> ${rel.summary.trim()}` : "",
    "",
  ];
  if (Array.isArray(rel.highlights) && rel.highlights.length > 0) {
    lines.push("**🔥 Lo más destacado**");
    for (const h of rel.highlights) {
      if (h && h.trim()) lines.push(`• ${h.trim()}`);
    }
    lines.push("");
  }
  for (const cat of CAT_ORDER) {
    const items = (rel.entries || []).filter((e) => e.category === cat);
    if (!items.length) continue;
    lines.push(`**${CAT_LABELS[cat]}**`);
    for (const item of items) {
      const crate = item.crate ? `\`${item.crate}\` ` : "";
      lines.push(`- ${crate}${item.text}`);
    }
    lines.push("");
  }
  return lines.filter((l, idx) => !(idx === 1 && l === "")).join("\n").trim();
}
