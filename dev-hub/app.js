import { SEED_DATA } from "./seed-data.js";
import { initHalftoneHero } from "./halftone-hero.js";
import {
  escapeHtml,
  renderInlineMarkdown,
  renderMarkdown,
  releaseToMarkdown,
  allReleasesToChangelog,
  releaseToDiscordPost,
} from "./markdown.js";

const STORAGE_KEY = "vox-dev-hub-data-v1";
const MODE_KEY = "vox-dev-hub-mode";

const CRATE_CHOICES = [
  "workspace",
  "vox-core",
  "vox-voxel",
  "vox-worldgen",
  "vox-render",
  "vox-physics",
  "vox-ui",
  "vox-storage",
  "vox-audio",
  "vox-ecs",
  "vox-net",
  "vox-scripting",
  "vox-client",
  "vox-server",
  "vox-launcher",
];

const ENTRY_CATEGORIES = {
  breaking: "Breaking / Migración",
  added: "Nuevo",
  changed: "Mejorado",
  fixed: "Corregido",
  tech: "Técnico / Motor",
};

const RELEASE_STATUS = {
  dev: "En desarrollo",
  released: "Publicado",
  draft: "Borrador",
  planned: "Planeado",
};

const TASK_STATUS = {
  backlog: "Backlog",
  in_progress: "En curso",
  review: "Revisión",
  done: "Hecho",
};

const TASK_TYPES = {
  feature: "Feature",
  bug: "Bug",
  perf: "Perf",
  shader: "Shader",
  refactor: "Refactor",
  docs: "Docs / QA",
};

const TASK_PRIORITIES = {
  critical: "Crítica",
  high: "Alta",
  medium: "Media",
  low: "Baja",
};

const NOTE_CATEGORIES = {
  devlog: "Devlog",
  adr: "ADR",
  runbook: "Runbook",
  idea: "Idea",
};

const state = {
  mode: sessionStorage.getItem(MODE_KEY) || "read",
  data: structuredClone(SEED_DATA),
  serverOnline: false,
  repoLive: null,
  diskAudit: null,
  diskAuditing: false,
  activeAuthor: "Jair",
  // Filtros editoriales
  taskFilter: "active",
  relSearch: "",
  relStatus: "all",
  relCrate: "all",
  noteCat: "all",
  editingNoteId: null,
  openNoteIds: new Set(["note-1"]),
};

// ============================================================================
// Helpers & Persistencia
// ============================================================================

function uid(prefix) {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function todayIso() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(
    now.getDate()
  ).padStart(2, "0")}`;
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function formatNumber(n) {
  return new Intl.NumberFormat("es-MX").format(Number(n || 0));
}

function showToast(message) {
  const stack = document.getElementById("toastStack");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.18s";
    setTimeout(() => el.remove(), 200);
  }, 2900);
}

async function copyText(text, msg = "Copiado") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(msg);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(msg);
  }
}

function downloadFile(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function nextTaskId() {
  let maxNum = 100;
  for (const t of state.data.tasks || []) {
    const m = String(t.id || "").match(/VOX-(\d+)/i);
    if (m) maxNum = Math.max(maxNum, Number(m[1]));
  }
  return `VOX-${maxNum + 1}`;
}

function suggestNextVersion() {
  const first = state.data.releases?.[0]?.version || "0.1.0";
  const m = first.match(/^(\d+)\.(\d+)\.(\d+)/);
  if (!m) return "0.2.0";
  return `${m[1]}.${Number(m[2]) + 1}.0`;
}

function milestoneProgress(m) {
  const list = m.deliverables || [];
  if (!list.length) return m.status === "done" ? 100 : 0;
  return Math.round((list.filter((d) => d.done).length / list.length) * 100);
}

let saveTimer = null;
async function persistData(toastMsg = null) {
  state.data.meta = {
    ...(state.data.meta || {}),
    updatedAt: new Date().toISOString(),
  };

  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.data));
  } catch {
    // ignore storage quota errors
  }

  if (state.serverOnline) {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      try {
        const res = await fetch("/api/data", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(state.data),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        updateSyncFootnote("online", "docs/dev-hub.json · guardado");
        if (toastMsg) showToast(toastMsg);
      } catch (err) {
        updateSyncFootnote("static", "respaldo local (navegador)");
        showToast(`Error guardando: ${err.message}`);
      }
    }, 100);
  } else if (toastMsg) {
    showToast(`${toastMsg} (local)`);
  }
}

async function syncChangelogToRepo() {
  const md = allReleasesToChangelog(state.data.releases);
  if (state.serverOnline) {
    try {
      const res = await fetch("/api/export-changelog", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.data),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
      showToast(`CHANGELOG.md sincronizado (${formatBytes(json.bytes)})`);
    } catch (err) {
      showToast(`Error al escribir CHANGELOG.md: ${err.message}`);
    }
  } else {
    downloadFile("CHANGELOG.md", md, "text/markdown;charset=utf-8");
    showToast("CHANGELOG.md descargado");
  }
}

function updateSyncFootnote(mode, label) {
  const dot = document.getElementById("syncDot");
  const text = document.getElementById("syncText");
  if (!dot || !text) return;
  dot.className = `sync-dot ${mode}`;
  text.textContent = label;
}

async function fetchRepoLive(quiet = true) {
  if (!state.serverOnline) return;
  try {
    const res = await fetch("/api/repo/live", { cache: "no-store" });
    if (res.ok) {
      state.repoLive = await res.json();
      renderHeroAndStrip();
      renderWorkspaceDrawer();
      if (!quiet) showToast("Git y workspace Cargo actualizados");
    }
  } catch {
    if (!quiet) showToast("No se pudo actualizar telemetría del repo");
  }
}

async function runDiskAudit() {
  if (!state.serverOnline) {
    showToast("Inicia Vox-DevHub.bat para auditar C:\\VoxRust en vivo");
    return;
  }
  state.diskAuditing = true;
  renderWorkspaceDrawer();
  try {
    const res = await fetch("/api/repo/disk", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.diskAudit = await res.json();
    showToast("Auditoría de C:\\VoxRust completada");
  } catch (err) {
    showToast(`Error en auditoría: ${err.message}`);
  } finally {
    state.diskAuditing = false;
    renderWorkspaceDrawer();
  }
}

// ============================================================================
// Animaciones de entrada y scroll halftone (estilo devand.net)
// ============================================================================

function initPrintMotion() {
  const entry = document.getElementById("entryScreen");
  if (entry) {
    const finish = () => entry.classList.add("done");
    entry.addEventListener("animationend", finish, { once: true });
    setTimeout(finish, 1800);
  }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduceMotion) return;

  const nodes = Array.from(document.querySelectorAll("[data-print]"));
  if (!("IntersectionObserver" in window)) return;

  const observer = new IntersectionObserver(
    (entries) => {
      for (const item of entries) {
        if (!item.isIntersecting) continue;
        const el = item.target;
        el.classList.remove("is-pending");
        el.classList.add("is-developing");
        el.addEventListener(
          "animationend",
          () => {
            el.classList.remove("is-developing");
          },
          { once: true }
        );
        observer.unobserve(el);
      }
    },
    { threshold: 0.08 }
  );

  nodes.forEach((el, idx) => {
    // El hero se revela inmediatamente al desaparecer la cortina
    if (idx === 0) return;
    el.classList.add("is-pending");
    el.addEventListener(
      "focusin",
      () => {
        el.classList.remove("is-pending", "is-developing");
      },
      { once: true }
    );
    observer.observe(el);
  });
}

// ============================================================================
// Renderizado de Secciones
// ============================================================================

function setMode(nextMode) {
  state.mode = nextMode === "dev" ? "dev" : "read";
  sessionStorage.setItem(MODE_KEY, state.mode);
  document.body.dataset.mode = state.mode;
  document.querySelectorAll(".mode-btn[data-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.mode);
  });
  renderJourney();
  renderReleases();
  renderNotes();
}

function renderAll() {
  document.body.dataset.mode = state.mode;
  document.querySelectorAll(".mode-btn[data-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.mode);
  });
  renderAuthorSelect();
  renderCrateFilterSelect();
  renderHeroAndStrip();
  renderWorkspaceDrawer();
  renderJourney();
  renderReleases();
  renderNotes();
}

function renderAuthorSelect() {
  const sel = document.getElementById("activeAuthorSelect");
  const authors = Array.from(new Set([...(state.data.meta?.authors || ["Jair"]), state.activeAuthor]));
  sel.innerHTML = authors
    .map(
      (a) =>
        `<option value="${escapeHtml(a)}" ${a === state.activeAuthor ? "selected" : ""}>${escapeHtml(a)}</option>`
    )
    .join("");
}

function renderCrateFilterSelect() {
  const sel = document.getElementById("relCrateFilter");
  if (!sel) return;
  sel.innerHTML = [
    `<option value="all" ${state.relCrate === "all" ? "selected" : ""}>Todos los crates</option>`,
    ...CRATE_CHOICES.map(
      (c) => `<option value="${c}" ${state.relCrate === c ? "selected" : ""}>${c}</option>`
    ),
  ].join("");
}

function renderHeroAndStrip() {
  const { meta, releases, tasks } = state.data;
  const live = state.repoLive;
  const openTasks = (tasks || []).filter((t) => t.status !== "done").length;

  document.getElementById("heroEyebrow").textContent = `PURE RUST · WGPU VULKAN · v${
    meta?.activeVersion || "0.2.0-dev"
  }`;
  if (meta?.tagline) {
    document.getElementById("heroIntro").textContent =
      "Motor y juego de voxels escrito desde cero en Rust y wgpu Vulkan. Chunks 64³, RTGI por light probes cacheadas, 24 biomas en clima 5D y toolchain aislado en C:\\VoxRust.";
  }

  const branchLabel = live?.git?.branch
    ? `${live.git.branch}${live.git.dirtyCount ? ` · ${live.git.dirtyCount} cambios` : " · limpio"}`
    : "local";
  document.getElementById("footerMeta").textContent = `${
    meta?.engineLabel || "Vox Engine v2"
  } · v${meta?.activeVersion || "0.2.0-dev"} · ${branchLabel}`;

  const strip = document.getElementById("liveSpecStrip");
  const stats = [
    {
      val: `v${meta?.activeVersion || "0.2.0-dev"}`,
      key: `${(releases || []).length} versiones en historial`,
    },
    {
      val: live ? `${formatNumber(live.totals.lines)} LOC` : "14 crates Cargo",
      key: live
        ? `${live.totals.crates} crates · ${live.totals.rustFiles} .rs · ${live.totals.shaderFiles} .wgsl`
        : "Rust Edition 2024 · Pure Rust",
    },
    {
      val: "24 biomas",
      key: "70 materiales · clima 5D",
    },
    {
      val: live?.git?.branch ? `git:${live.git.branch}` : `${openTasks} abiertas`,
      key: live?.git?.available
        ? `${live.git.dirtyCount} cambios locales · ${openTasks} tareas`
        : "docs/dev-hub.json",
    },
  ];

  strip.innerHTML = stats
    .map(
      (s) => `
      <div>
        <div class="strip-stat-val">${escapeHtml(s.val)}</div>
        <div class="strip-stat-key">${escapeHtml(s.key)}</div>
      </div>
    `
    )
    .join("");
}

function renderWorkspaceDrawer() {
  const container = document.getElementById("workspaceDrawerBody");
  if (!container) return;
  const live = state.repoLive;
  const crateMeta = state.data.crateMeta || {};
  const liveByName = Object.fromEntries((live?.crates || []).map((c) => [c.name, c]));
  const names = Array.from(new Set([...(live?.crates || []).map((c) => c.name), ...Object.keys(crateMeta)]));
  const maxLines = Math.max(1, ...(live?.crates || []).map((c) => c.lines));
  const audit = state.diskAudit;

  container.innerHTML = `
    <div class="ws-subhead">
      <span>${
        live
          ? `Edition ${escapeHtml(live.edition)} · ${live.totals.crates} miembros · ${formatNumber(
              live.totals.lines
            )} líneas (${live.totals.rustFiles} .rs, ${live.totals.shaderFiles} .wgsl)`
          : "Inicia Vox-DevHub.bat para leer LOC y Git en vivo"
      }</span>
      <button type="button" class="btn-inline" data-ws-action="refresh">Re-escanear repo</button>
    </div>

    <div class="mono-table-wrap">
      <table class="mono-table">
        <thead>
          <tr>
            <th>Miembro</th>
            <th>Rol</th>
            <th>Shaders</th>
            <th>Tamaño</th>
          </tr>
        </thead>
        <tbody>
          ${names
            .map((name) => {
              const c = liveByName[name];
              const m = crateMeta[name] || { role: "" };
              const pct = c ? Math.max(3, Math.round((c.lines / maxLines) * 100)) : 0;
              return `
                <tr>
                  <td class="strong">${escapeHtml(name)}</td>
                  <td>${escapeHtml(m.role || "—")}</td>
                  <td style="font-family:var(--mono);font-size:0.75rem">${
                    c?.shaders?.length ? escapeHtml(c.shaders.join(", ")) : "—"
                  }</td>
                  <td class="strong">${
                    c
                      ? `${formatNumber(c.lines)}<span class="loc-bar"><span style="width:${pct}%"></span></span>`
                      : "—"
                  }</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    </div>

    <div class="ws-tools-grid">
      <div>
        <div class="ws-subhead">
          <span>GIT · ${live?.git?.branch ? `RAMA ${escapeHtml(live.git.branch.toUpperCase())}` : "HISTORIAL"}</span>
          <span>${live ? `${live.git.dirtyCount} cambios locales` : "—"}</span>
        </div>
        <div class="ws-list">
          ${
            live?.git?.commits?.length
              ? live.git.commits
                  .slice(0, 8)
                  .map(
                    (c) => `
                  <div class="ws-row">
                    <span class="ws-row-mono">${escapeHtml(c.shortHash)}</span>
                    <span style="flex:1;color:var(--muted)">${escapeHtml(c.subject)}</span>
                    <span style="font-family:var(--mono);font-size:0.72rem;color:var(--dim)">${escapeHtml(c.date)}</span>
                  </div>
                `
                  )
                  .join("")
              : `<div class="empty-line">Sin conexión al servidor local.</div>`
          }
        </div>
      </div>

      <div>
        <div class="ws-subhead">
          <span>DISCO · C:\\VoxRust</span>
          <button type="button" class="btn-inline" data-ws-action="audit" ${
            state.diskAuditing ? "disabled" : ""
          }>${state.diskAuditing ? "Escaneando..." : "Auditar disco"}</button>
        </div>
        ${
          audit
            ? `
          <div style="font-family:var(--mono);font-size:0.78rem;color:var(--text);margin-bottom:0.5rem">
            Total Rust aislado: ${formatBytes(audit.totalRustBytes)} · ${
                audit.leakCount === 0 ? "0 fugas" : `${audit.leakCount} fuga(s)`
              }
          </div>
          <div class="ws-list">
            ${audit.entries
              .map(
                (e) => `
              <div class="ws-row">
                <span style="color:var(--muted)">${escapeHtml(e.name)}</span>
                <span class="ws-row-mono">${e.exists ? formatBytes(e.bytes) : "limpio"}</span>
              </div>
            `
              )
              .join("")}
          </div>
        `
            : `<p style="margin:0;font-size:0.84rem;color:var(--muted)">Ejecuta una auditoría bajo demanda para verificar el peso de <code>C:\\VoxRust\\target</code>, caché de crates, <code>.vox-data</code> y cero fugas en <code>%USERPROFILE%</code>.</p>`
        }
      </div>
    </div>
  `;

  container.querySelector('[data-ws-action="refresh"]')?.addEventListener("click", () => fetchRepoLive(false));
  container.querySelector('[data-ws-action="audit"]')?.addEventListener("click", runDiskAudit);
}

function renderJourney() {
  const milestones = state.data.milestones || [];
  const totalDeliv = milestones.reduce((s, m) => s + (m.deliverables?.length || 0), 0);
  const doneDeliv = milestones.reduce((s, m) => s + (m.deliverables || []).filter((d) => d.done).length, 0);
  const pct = totalDeliv ? Math.round((doneDeliv / totalDeliv) * 100) : 0;

  document.getElementById("journeyProgressLabel").textContent = `${doneDeliv} de ${totalDeliv} entregables completados`;
  document.getElementById("journeyProgressPct").textContent = `${pct}%`;
  document.getElementById("journeyProgressFill").style.width = `${pct}%`;

  const devActions = document.getElementById("journeyDevActions");
  devActions.classList.toggle("dev-only", true);

  const msStatusText = {
    done: "Completado",
    in_progress: "En curso",
    planned: "Planeado",
  };

  const grid = document.getElementById("milestonesGrid");
  grid.innerHTML = milestones
    .map((m, idx) => {
      const mPct = milestoneProgress(m);
      const isDev = state.mode === "dev";
      return `
        <li class="milestone-item ${m.status === "in_progress" ? "is-active" : ""}">
          <div class="milestone-top">
            <span>${String(idx).padStart(2, "0")} · ${escapeHtml(m.code)}</span>
            <span class="${m.status === "done" ? "milestone-status-done" : ""}">${
              msStatusText[m.status] || m.status
            } · ${mPct}%</span>
          </div>
          <h3 class="milestone-title">${escapeHtml(m.title)}</h3>
          <p class="milestone-desc">${renderInlineMarkdown(m.description || "")}</p>
          <ul class="deliv-list">
            ${(m.deliverables || [])
              .map(
                (d) => `
              <li class="deliv-item ${d.done ? "done" : ""}">
                ${
                  isDev
                    ? `<input type="checkbox" ${d.done ? "checked" : ""} data-toggle-deliv="${escapeHtml(
                        m.id
                      )}" data-deliv-id="${escapeHtml(d.id)}" />`
                    : `<span class="deliv-mark">${d.done ? "✓" : "—"}</span>`
                }
                <span class="deliv-text">${escapeHtml(d.text)}</span>
                ${
                  isDev
                    ? `<button type="button" class="deliv-remove" data-del-deliv="${escapeHtml(
                        m.id
                      )}" data-deliv-id="${escapeHtml(d.id)}" title="Quitar">×</button>`
                    : ""
                }
              </li>
            `
              )
              .join("")}
          </ul>
          ${
            isDev
              ? `
            <form class="inline-add-form" data-add-deliv="${escapeHtml(m.id)}">
              <input type="text" name="text" placeholder="Añadir entregable..." />
              <button type="submit" class="btn-inline">+ Añadir</button>
            </form>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.2rem">
              <span style="font-family:var(--mono);font-size:0.72rem;color:var(--dim)">${
                m.targetVersion ? `meta v${escapeHtml(m.targetVersion)}` : ""
              }</span>
              <button type="button" class="btn-inline" data-edit-milestone="${escapeHtml(m.id)}">Editar hito</button>
            </div>
          `
              : m.targetVersion
              ? `<span style="font-family:var(--mono);font-size:0.72rem;color:var(--dim);margin-top:auto">meta v${escapeHtml(
                  m.targetVersion
                )}</span>`
              : ""
          }
        </li>
      `;
    })
    .join("");

  grid.querySelectorAll("[data-toggle-deliv]").forEach((cb) => {
    cb.addEventListener("change", () => {
      const m = state.data.milestones.find((x) => x.id === cb.dataset.toggleDeliv);
      const d = m?.deliverables.find((x) => x.id === cb.dataset.delivId);
      if (d) {
        d.done = cb.checked;
        const p = milestoneProgress(m);
        if (p === 100) m.status = "done";
        else if (p > 0 && m.status === "planned") m.status = "in_progress";
        renderJourney();
        persistData();
      }
    });
  });

  grid.querySelectorAll("[data-del-deliv]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = state.data.milestones.find((x) => x.id === btn.dataset.delDeliv);
      if (m) {
        m.deliverables = m.deliverables.filter((x) => x.id !== btn.dataset.delivId);
        renderJourney();
        persistData("Entregable eliminado");
      }
    });
  });

  grid.querySelectorAll("[data-add-deliv]").forEach((form) => {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const input = form.querySelector('input[name="text"]');
      const text = input.value.trim();
      if (!text) return;
      const m = state.data.milestones.find((x) => x.id === form.dataset.addDeliv);
      if (m) {
        m.deliverables.push({ id: uid("d"), text, done: false });
        if (m.status === "done") m.status = "in_progress";
        renderJourney();
        persistData("Entregable añadido");
      }
    });
  });

  grid.querySelectorAll("[data-edit-milestone]").forEach((btn) => {
    btn.addEventListener("click", () => openMilestoneModal(btn.dataset.editMilestone));
  });

  renderTracker();
}

function renderTracker() {
  const tasks = (state.data.tasks || []).filter((t) => {
    if (state.taskFilter === "active") return t.status !== "done";
    if (state.taskFilter === "in_progress") return t.status === "in_progress";
    if (state.taskFilter === "review") return t.status === "review";
    if (state.taskFilter === "bug") return t.type === "bug";
    if (state.taskFilter === "done") return t.status === "done";
    return true;
  });

  document.querySelectorAll("#taskFilterTabs [data-task-filter]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.taskFilter === state.taskFilter);
  });

  const list = document.getElementById("trackerList");
  if (!tasks.length) {
    list.innerHTML = `<div class="empty-line">Sin elementos en esta vista.</div>`;
    return;
  }

  const isDev = state.mode === "dev";
  list.innerHTML = tasks
    .map(
      (t) => `
      <div class="tracker-row">
        <span class="tracker-id">${escapeHtml(t.id)}</span>
        <div class="tracker-main">
          <div class="tracker-row-title" data-edit-task="${escapeHtml(t.id)}">${renderInlineMarkdown(t.title)}</div>
          ${t.description ? `<p class="tracker-row-desc">${renderInlineMarkdown(t.description)}</p>` : ""}
        </div>
        <div class="tracker-meta">
          <span>${escapeHtml(t.crate)}</span>
          <span>·</span>
          <span>${escapeHtml(TASK_TYPES[t.type] || t.type)}</span>
          ${t.priority === "critical" || t.priority === "high" ? `<span>· ${escapeHtml(TASK_PRIORITIES[t.priority])}</span>` : ""}
          ${
            isDev
              ? `<select class="tracker-status-select" data-task-status="${escapeHtml(t.id)}" aria-label="Estado de ${escapeHtml(
                  t.id
                )}">
                  ${Object.entries(TASK_STATUS)
                    .map(([k, v]) => `<option value="${k}" ${t.status === k ? "selected" : ""}>${v}</option>`)
                    .join("")}
                </select>`
              : `<span style="color:var(--text)">${escapeHtml(TASK_STATUS[t.status] || t.status)}</span>`
          }
        </div>
      </div>
    `
    )
    .join("");

  list.querySelectorAll("[data-edit-task]").forEach((el) => {
    el.addEventListener("click", () => openTaskModal(el.dataset.editTask));
  });

  list.querySelectorAll("[data-task-status]").forEach((sel) => {
    sel.addEventListener("change", () => {
      const t = state.data.tasks.find((x) => x.id === sel.dataset.taskStatus);
      if (t) {
        t.status = sel.value;
        renderTracker();
        renderHeroAndStrip();
        persistData(`${t.id} → ${TASK_STATUS[t.status]}`);
      }
    });
  });
}

function renderReleases() {
  const q = state.relSearch.trim().toLowerCase();
  const filtered = (state.data.releases || []).filter((rel) => {
    if (state.relStatus !== "all" && rel.status !== state.relStatus) return false;
    if (state.relCrate !== "all" && !(rel.entries || []).some((e) => e.crate === state.relCrate)) return false;
    if (q) {
      const hay = [
        rel.version,
        rel.codename,
        rel.summary,
        rel.author,
        ...(rel.highlights || []),
        ...(rel.entries || []).map((e) => `${e.crate} ${e.text} ${e.ref}`),
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const milestonesMap = Object.fromEntries((state.data.milestones || []).map((m) => [m.id, m.code]));
  const container = document.getElementById("releasesContainer");

  if (!filtered.length) {
    container.innerHTML = `<div class="empty-line">No hay versiones que coincidan con el filtro actual.</div>`;
    return;
  }

  const catOrder = ["breaking", "added", "changed", "fixed", "tech"];
  const isDev = state.mode === "dev";

  container.innerHTML = filtered
    .map((rel, idx) => {
      const entries = (rel.entries || []).filter(
        (e) => state.relCrate === "all" || e.crate === state.relCrate
      );
      const msCode = milestonesMap[rel.milestoneId];

      return `
        <article class="release-entry" id="release-${escapeHtml(rel.id)}">
          <div class="release-kicker">
            <span class="release-ver">v${escapeHtml(rel.version)}</span>
            <span>·</span>
            <span>${escapeHtml(rel.date || "Sin fecha")}</span>
            <span>·</span>
            <span class="${rel.status === "dev" ? "release-state-active" : ""}">${escapeHtml(
              RELEASE_STATUS[rel.status] || rel.status
            )}</span>
            ${msCode ? `<span>· ${escapeHtml(msCode)}</span>` : ""}
            <span>· ${escapeHtml(rel.author || "Equipo Vox")}</span>
          </div>

          <h3 class="release-heading">${escapeHtml(rel.codename || `Versión ${rel.version}`)}</h3>
          ${rel.summary ? `<p class="release-summary">${renderInlineMarkdown(rel.summary)}</p>` : ""}

          ${
            rel.highlights?.length
              ? `<ul class="release-highlights">${rel.highlights
                  .map((h) => `<li>${renderInlineMarkdown(h)}</li>`)
                  .join("")}</ul>`
              : ""
          }

          <details class="release-details" ${idx === 0 ? "open" : ""}>
            <summary>
              <span>${entries.length} cambio(s) documentados</span>
              <span class="details-toggle" aria-hidden="true"></span>
            </summary>
            <div style="padding-top:0.4rem">
              ${catOrder
                .map((cat) => {
                  const group = entries.filter((e) => e.category === cat);
                  if (!group.length) return "";
                  return `
                    <div class="changelog-group">
                      <p class="changelog-group-label">${ENTRY_CATEGORIES[cat]} (${group.length})</p>
                      <ul class="changelog-items">
                        ${group
                          .map(
                            (e) => `
                          <li class="changelog-row">
                            <span class="changelog-crate">${escapeHtml(e.crate || "workspace")}</span>
                            <span class="changelog-text">${renderInlineMarkdown(e.text)}</span>
                            <span class="changelog-ref">${escapeHtml(e.ref || "")}</span>
                          </li>
                        `
                          )
                          .join("")}
                      </ul>
                    </div>
                  `;
                })
                .join("")}
            </div>
          </details>

          <div class="release-actions-row">
            <button type="button" class="btn-inline" data-rel-action="edit" data-id="${escapeHtml(rel.id)}">Editar</button>
            ${
              rel.status !== "released"
                ? `<button type="button" class="btn-inline" data-rel-action="publish" data-id="${escapeHtml(
                    rel.id
                  )}">Marcar publicada</button>`
                : ""
            }
            <button type="button" class="btn-inline" data-rel-action="copy-md" data-id="${escapeHtml(
              rel.id
            )}">Copiar Markdown</button>
            <button type="button" class="btn-inline" data-rel-action="copy-discord" data-id="${escapeHtml(
              rel.id
            )}">Formato Discord</button>
            ${
              isDev
                ? `<button type="button" class="btn-inline" data-rel-action="delete" data-id="${escapeHtml(
                    rel.id
                  )}">Eliminar</button>`
                : ""
            }
          </div>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll("[data-rel-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.relAction;
      const id = btn.dataset.id;
      const rel = state.data.releases.find((r) => r.id === id);
      if (!rel) return;

      if (action === "edit") {
        openReleaseModal(id);
      } else if (action === "publish") {
        rel.status = "released";
        rel.date = todayIso();
        state.data.meta.activeVersion = rel.version;
        renderHeroAndStrip();
        renderReleases();
        persistData(`v${rel.version} marcada como publicada`);
      } else if (action === "copy-md") {
        copyText(releaseToMarkdown(rel), `Markdown de v${rel.version} copiado`);
      } else if (action === "copy-discord") {
        copyText(releaseToDiscordPost(rel), `Post de Discord para v${rel.version} copiado`);
      } else if (action === "delete") {
        if (confirm(`¿Eliminar la versión v${rel.version}?`)) {
          state.data.releases = state.data.releases.filter((r) => r.id !== id);
          renderHeroAndStrip();
          renderReleases();
          persistData(`v${rel.version} eliminada`);
        }
      }
    });
  });
}

function renderNotes() {
  document.querySelectorAll("#noteFilterTabs [data-note-cat]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.noteCat === state.noteCat);
  });

  const notes = [...(state.data.notes || [])]
    .filter((n) => state.noteCat === "all" || n.category === state.noteCat)
    .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)));

  const container = document.getElementById("notesContainer");
  if (!notes.length) {
    container.innerHTML = `<div class="empty-line">Sin notas en esta categoría.</div>`;
    return;
  }

  container.innerHTML = notes
    .map((n) => {
      const isEditing = state.editingNoteId === n.id;
      const isOpen = isEditing || state.openNoteIds.has(n.id);
      const catLabel = NOTE_CATEGORIES[n.category] || n.category;

      return `
        <details class="note-details" data-note-details="${escapeHtml(n.id)}" ${isOpen ? "open" : ""}>
          <summary class="note-summary">
            <div class="note-summary-main">
              <span class="note-summary-meta">${escapeHtml(catLabel)} · ${escapeHtml(
                n.updatedAt || "—"
              )} · ${escapeHtml(n.author || "—")}${n.pinned ? " · FIJADA" : ""}</span>
              <span class="note-summary-title">${escapeHtml(n.title)}</span>
            </div>
            <span class="details-toggle" aria-hidden="true"></span>
          </summary>
          <div class="note-body-wrap">
            ${
              isEditing
                ? `
              <form class="note-editor-box" data-save-note-form="${escapeHtml(n.id)}">
                <div class="form-grid">
                  <div class="form-field full">
                    <label>Título</label>
                    <input type="text" class="field-input" name="title" required value="${escapeHtml(n.title)}" />
                  </div>
                  <div class="form-field">
                    <label>Categoría</label>
                    <select class="field-select" name="category">
                      ${Object.entries(NOTE_CATEGORIES)
                        .map(([k, v]) => `<option value="${k}" ${n.category === k ? "selected" : ""}>${v}</option>`)
                        .join("")}
                    </select>
                  </div>
                  <div class="form-field">
                    <label>Etiquetas (coma)</label>
                    <input type="text" class="field-input" name="tags" value="${escapeHtml(
                      (n.tags || []).join(", ")
                    )}" />
                  </div>
                  <div class="form-field full">
                    <label>Contenido Markdown</label>
                    <textarea class="field-textarea mono" name="content" rows="12">${escapeHtml(n.content)}</textarea>
                  </div>
                </div>
                <div style="display:flex;justify-content:flex-end;gap:0.65rem">
                  <button type="button" class="btn btn-secondary btn-sm" data-note-action="cancel">Cancelar</button>
                  <button type="submit" class="btn btn-primary btn-sm">Guardar nota</button>
                </div>
              </form>
            `
                : `
              <div class="md-body">${renderMarkdown(n.content)}</div>
              <div class="note-toolbar">
                <button type="button" class="btn-inline" data-note-action="edit" data-id="${escapeHtml(
                  n.id
                )}">Editar Markdown</button>
                <button type="button" class="btn-inline" data-note-action="pin" data-id="${escapeHtml(n.id)}">${
                    n.pinned ? "Desfijar" : "Fijar arriba"
                  }</button>
                <button type="button" class="btn-inline dev-only" data-note-action="delete" data-id="${escapeHtml(
                  n.id
                )}">Eliminar</button>
              </div>
            `
            }
          </div>
        </details>
      `;
    })
    .join("");

  container.querySelectorAll("[data-note-details]").forEach((det) => {
    det.addEventListener("toggle", () => {
      const id = det.dataset.noteDetails;
      if (det.open) state.openNoteIds.add(id);
      else state.openNoteIds.delete(id);
    });
  });

  container.querySelectorAll("[data-note-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.noteAction;
      const id = btn.dataset.id;
      if (action === "edit") {
        state.editingNoteId = id;
        state.openNoteIds.add(id);
        renderNotes();
      } else if (action === "cancel") {
        state.editingNoteId = null;
        renderNotes();
      } else if (action === "pin") {
        const note = state.data.notes.find((x) => x.id === id);
        if (note) {
          note.pinned = !note.pinned;
          renderNotes();
          persistData(note.pinned ? "Nota fijada" : "Nota desfijada");
        }
      } else if (action === "delete") {
        const note = state.data.notes.find((x) => x.id === id);
        if (note && confirm(`¿Eliminar "${note.title}"?`)) {
          state.data.notes = state.data.notes.filter((x) => x.id !== id);
          state.editingNoteId = null;
          renderNotes();
          persistData("Nota eliminada");
        }
      }
    });
  });

  container.querySelectorAll("[data-save-note-form]").forEach((form) => {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const id = form.dataset.saveNoteForm;
      const note = state.data.notes.find((x) => x.id === id);
      if (!note) return;
      const fd = new FormData(form);
      note.title = String(fd.get("title") || "").trim() || "Sin título";
      note.category = String(fd.get("category") || "devlog");
      note.tags = String(fd.get("tags") || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      note.content = String(fd.get("content") || "");
      note.updatedAt = todayIso();
      note.author = state.activeAuthor;
      state.editingNoteId = null;
      state.openNoteIds.add(id);
      renderNotes();
      persistData("Nota guardada");
    });
  });

  container.querySelectorAll("[data-copy-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyText(decodeURIComponent(btn.dataset.copyCode), "Código copiado");
    });
  });
}

// ============================================================================
// Modales sobrios (#171717)
// ============================================================================

function openModal({ kicker = "EDITOR", title, bodyHtml, footerHtml, onMount }) {
  document.getElementById("modalKicker").textContent = kicker;
  document.getElementById("modalTitle").textContent = title;
  document.getElementById("modalBody").innerHTML = bodyHtml;
  document.getElementById("modalFooter").innerHTML = footerHtml;
  document.getElementById("modalBackdrop").classList.remove("hidden");
  if (onMount) onMount();
}

function closeModal() {
  document.getElementById("modalBackdrop").classList.add("hidden");
}

function openReleaseModal(releaseId = null) {
  const existing = releaseId ? state.data.releases.find((r) => r.id === releaseId) : null;
  const draft = existing
    ? structuredClone(existing)
    : {
        id: uid("rel"),
        version: suggestNextVersion(),
        codename: "",
        status: "draft",
        date: todayIso(),
        milestoneId: state.data.meta.activeMilestoneId || "hito-2",
        author: state.activeAuthor,
        summary: "",
        highlights: [],
        entries: [{ id: uid("e"), category: "added", crate: "vox-render", text: "", ref: "" }],
      };

  const gitCommits = state.repoLive?.git?.commits || [];

  const renderEntryRows = () =>
    draft.entries
      .map(
        (e, idx) => `
      <div class="editor-entry-row" data-entry-idx="${idx}">
        <select class="field-select" data-entry-field="category">
          ${Object.entries(ENTRY_CATEGORIES)
            .map(([k, v]) => `<option value="${k}" ${e.category === k ? "selected" : ""}>${v}</option>`)
            .join("")}
        </select>
        <select class="field-select" data-entry-field="crate">
          ${CRATE_CHOICES.map((c) => `<option value="${c}" ${e.crate === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
        <input type="text" class="field-input" data-entry-field="text" placeholder="Descripción del cambio..." value="${escapeHtml(
          e.text
        )}" />
        <input type="text" class="field-input" data-entry-field="ref" placeholder="Ref/Git" value="${escapeHtml(
          e.ref || ""
        )}" />
        <button type="button" class="icon-close" data-remove-entry="${idx}" title="Quitar">×</button>
      </div>
    `
      )
      .join("");

  openModal({
    kicker: "NOTAS DE VERSIÓN",
    title: existing ? `Editar v${existing.version}` : "Nueva nota de versión",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Versión (SemVer)</label>
          <input type="text" class="field-input" id="relFormVersion" value="${escapeHtml(draft.version)}" placeholder="0.2.0" />
        </div>
        <div class="form-field">
          <label>Nombre clave</label>
          <input type="text" class="field-input" id="relFormCodename" value="${escapeHtml(
            draft.codename
          )}" placeholder="RTGI & 24 Biomes" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="field-select" id="relFormStatus">
            ${Object.entries(RELEASE_STATUS)
              .map(([k, v]) => `<option value="${k}" ${draft.status === k ? "selected" : ""}>${v}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Fecha</label>
          <input type="date" class="field-input" id="relFormDate" value="${escapeHtml(draft.date)}" />
        </div>
        <div class="form-field">
          <label>Hito</label>
          <select class="field-select" id="relFormMilestone">
            <option value="">Ninguno</option>
            ${(state.data.milestones || [])
              .map(
                (m) =>
                  `<option value="${escapeHtml(m.id)}" ${draft.milestoneId === m.id ? "selected" : ""}>${escapeHtml(
                    m.code
                  )} — ${escapeHtml(m.title)}</option>`
              )
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Autor</label>
          <input type="text" class="field-input" id="relFormAuthor" value="${escapeHtml(
            draft.author || state.activeAuthor
          )}" />
        </div>
        <div class="form-field full">
          <label>Resumen</label>
          <textarea class="field-textarea" id="relFormSummary" rows="2">${escapeHtml(draft.summary)}</textarea>
        </div>
        <div class="form-field full">
          <label>Destacados (uno por línea)</label>
          <textarea class="field-textarea" id="relFormHighlights" rows="3">${escapeHtml(
            (draft.highlights || []).join("\n")
          )}</textarea>
        </div>
      </div>

      <div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:0.75rem;margin-bottom:0.55rem;flex-wrap:wrap">
          <span class="label" style="margin:0">CAMBIOS</span>
          <div style="display:flex;gap:0.75rem;align-items:center">
            ${
              gitCommits.length
                ? `<button type="button" class="btn-inline" id="btnToggleGitPicker">Importar commits de Git</button>`
                : ""
            }
            <button type="button" class="btn btn-secondary btn-sm" id="btnAddEntryRow">+ Añadir cambio</button>
          </div>
        </div>

        <div id="gitPickerBox" class="git-picker-panel hidden" style="margin-bottom:0.65rem">
          ${gitCommits
            .slice(0, 10)
            .map(
              (c, i) => `
            <button type="button" class="git-pick-btn" data-pick-commit="${i}">
              <span class="git-pick-text"><code>${escapeHtml(c.shortHash)}</code> ${escapeHtml(c.subject)}</span>
              <span class="git-pick-add">+ Añadir</span>
            </button>
          `
            )
            .join("")}
        </div>

        <div class="editor-entries" id="editorEntriesList">${renderEntryRows()}</div>
      </div>
    `,
    footerHtml: `
      <label style="display:flex;align-items:center;gap:0.5rem;font-size:0.84rem;color:var(--muted);cursor:pointer">
        <input type="checkbox" id="relSetActive" ${
          !existing || state.data.meta.activeVersion === draft.version ? "checked" : ""
        } />
        Marcar como versión activa
      </label>
      <div style="display:flex;gap:0.6rem">
        <button type="button" class="btn btn-secondary btn-sm" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary btn-sm" id="saveReleaseBtn">${
          existing ? "Guardar versión" : "Crear versión"
        }</button>
      </div>
    `,
    onMount: () => {
      const container = document.getElementById("editorEntriesList");
      const syncFromDom = () => {
        const rows = container.querySelectorAll(".editor-entry-row");
        draft.entries = Array.from(rows).map((row, idx) => ({
          id: draft.entries[idx]?.id || uid("e"),
          category: row.querySelector('[data-entry-field="category"]').value,
          crate: row.querySelector('[data-entry-field="crate"]').value,
          text: row.querySelector('[data-entry-field="text"]').value,
          ref: row.querySelector('[data-entry-field="ref"]').value.trim(),
        }));
      };
      const redraw = () => {
        container.innerHTML = renderEntryRows();
        container.querySelectorAll("[data-remove-entry]").forEach((btn) => {
          btn.addEventListener("click", () => {
            syncFromDom();
            draft.entries.splice(Number(btn.dataset.removeEntry), 1);
            redraw();
          });
        });
      };
      redraw();

      document.getElementById("btnAddEntryRow").addEventListener("click", () => {
        syncFromDom();
        draft.entries.push({ id: uid("e"), category: "added", crate: "vox-render", text: "", ref: "" });
        redraw();
      });

      const pickerBtn = document.getElementById("btnToggleGitPicker");
      if (pickerBtn) {
        pickerBtn.addEventListener("click", () => {
          document.getElementById("gitPickerBox").classList.toggle("hidden");
        });
        document.querySelectorAll("[data-pick-commit]").forEach((btn) => {
          btn.addEventListener("click", () => {
            syncFromDom();
            const c = gitCommits[Number(btn.dataset.pickCommit)];
            const lower = c.subject.toLowerCase();
            const cat = lower.startsWith("fix") ? "fixed" : lower.startsWith("chore") ? "tech" : "added";
            draft.entries.push({
              id: uid("e"),
              category: cat,
              crate: "workspace",
              text: c.subject,
              ref: c.shortHash,
            });
            redraw();
            showToast(`Commit ${c.shortHash} añadido`);
          });
        });
      }

      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      document.getElementById("saveReleaseBtn").addEventListener("click", () => {
        syncFromDom();
        const version = document.getElementById("relFormVersion").value.trim().replace(/^v/i, "");
        if (!version) {
          showToast("Indica un número de versión");
          return;
        }
        const saved = {
          ...draft,
          version,
          codename: document.getElementById("relFormCodename").value.trim(),
          status: document.getElementById("relFormStatus").value,
          date: document.getElementById("relFormDate").value || todayIso(),
          milestoneId: document.getElementById("relFormMilestone").value,
          author: document.getElementById("relFormAuthor").value.trim() || state.activeAuthor,
          summary: document.getElementById("relFormSummary").value.trim(),
          highlights: document
            .getElementById("relFormHighlights")
            .value.split("\n")
            .map((s) => s.trim())
            .filter(Boolean),
          entries: draft.entries.filter((e) => e.text.trim().length > 0),
        };
        if (existing) {
          const i = state.data.releases.findIndex((r) => r.id === existing.id);
          if (i !== -1) state.data.releases[i] = saved;
        } else {
          state.data.releases.unshift(saved);
        }
        if (document.getElementById("relSetActive").checked) {
          state.data.meta.activeVersion = saved.version;
        }
        closeModal();
        renderHeroAndStrip();
        renderReleases();
        persistData(`Versión v${saved.version} guardada`);
      });
    },
  });
}

function openTaskModal(taskId = null) {
  const existing = taskId ? state.data.tasks.find((t) => t.id === taskId) : null;
  const task = existing
    ? structuredClone(existing)
    : {
        id: nextTaskId(),
        title: "",
        description: "",
        status: "backlog",
        type: "feature",
        priority: "medium",
        crate: "vox-render",
        milestoneId: state.data.meta.activeMilestoneId || "hito-2",
        releaseVersion: state.data.meta.activeVersion || "",
        assignee: state.activeAuthor,
        createdAt: todayIso(),
      };

  openModal({
    kicker: "SEGUIMIENTO",
    title: existing ? `Editar ${existing.id}` : `Nueva tarea / bug (${task.id})`,
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field full">
          <label>Título</label>
          <input type="text" class="field-input" id="taskTitle" value="${escapeHtml(task.title)}" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="field-select" id="taskStatus">
            ${Object.entries(TASK_STATUS)
              .map(([k, v]) => `<option value="${k}" ${task.status === k ? "selected" : ""}>${v}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Tipo</label>
          <select class="field-select" id="taskType">
            ${Object.entries(TASK_TYPES)
              .map(([k, v]) => `<option value="${k}" ${task.type === k ? "selected" : ""}>${v}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Prioridad</label>
          <select class="field-select" id="taskPriority">
            ${Object.entries(TASK_PRIORITIES)
              .map(([k, v]) => `<option value="${k}" ${task.priority === k ? "selected" : ""}>${v}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Crate</label>
          <select class="field-select" id="taskCrate">
            ${CRATE_CHOICES.map((c) => `<option value="${c}" ${task.crate === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Hito</label>
          <select class="field-select" id="taskMilestone">
            <option value="">Ninguno</option>
            ${(state.data.milestones || [])
              .map(
                (m) =>
                  `<option value="${escapeHtml(m.id)}" ${task.milestoneId === m.id ? "selected" : ""}>${escapeHtml(
                    m.code
                  )} — ${escapeHtml(m.title)}</option>`
              )
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Responsable</label>
          <input type="text" class="field-input" id="taskAssignee" value="${escapeHtml(
            task.assignee || state.activeAuthor
          )}" />
        </div>
        <div class="form-field full">
          <label>Detalle técnico</label>
          <textarea class="field-textarea" id="taskDesc" rows="4">${escapeHtml(task.description || "")}</textarea>
        </div>
      </div>
    `,
    footerHtml: `
      <div>
        ${
          existing
            ? `<button type="button" class="btn btn-danger btn-sm" id="deleteTaskBtn">Eliminar ${escapeHtml(
                existing.id
              )}</button>`
            : ""
        }
      </div>
      <div style="display:flex;gap:0.6rem">
        <button type="button" class="btn btn-secondary btn-sm" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary btn-sm" id="saveTaskBtn">${existing ? "Guardar" : "Crear"}</button>
      </div>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      if (existing) {
        document.getElementById("deleteTaskBtn").addEventListener("click", () => {
          state.data.tasks = state.data.tasks.filter((t) => t.id !== existing.id);
          closeModal();
          renderTracker();
          renderHeroAndStrip();
          persistData(`${existing.id} eliminada`);
        });
      }
      document.getElementById("saveTaskBtn").addEventListener("click", () => {
        const title = document.getElementById("taskTitle").value.trim();
        if (!title) {
          showToast("Escribe un título");
          return;
        }
        const saved = {
          ...task,
          title,
          status: document.getElementById("taskStatus").value,
          type: document.getElementById("taskType").value,
          priority: document.getElementById("taskPriority").value,
          crate: document.getElementById("taskCrate").value,
          milestoneId: document.getElementById("taskMilestone").value,
          assignee: document.getElementById("taskAssignee").value.trim() || state.activeAuthor,
          description: document.getElementById("taskDesc").value.trim(),
        };
        if (existing) {
          const i = state.data.tasks.findIndex((t) => t.id === existing.id);
          if (i !== -1) state.data.tasks[i] = saved;
        } else {
          state.data.tasks.unshift(saved);
        }
        closeModal();
        renderTracker();
        renderHeroAndStrip();
        persistData(`${saved.id} guardada`);
      });
    },
  });
}

function openMilestoneModal(milestoneId = null) {
  const existing = milestoneId ? state.data.milestones.find((m) => m.id === milestoneId) : null;
  const ms = existing
    ? structuredClone(existing)
    : {
        id: uid("hito"),
        code: `Hito ${state.data.milestones.length}`,
        title: "",
        status: "planned",
        targetVersion: "",
        description: "",
        deliverables: [],
      };

  openModal({
    kicker: "DEV JOURNEY",
    title: existing ? `Editar ${existing.code}` : "Nuevo hito",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Código</label>
          <input type="text" class="field-input" id="msCode" value="${escapeHtml(ms.code)}" />
        </div>
        <div class="form-field">
          <label>Versión meta</label>
          <input type="text" class="field-input" id="msVersion" value="${escapeHtml(ms.targetVersion || "")}" />
        </div>
        <div class="form-field full">
          <label>Título</label>
          <input type="text" class="field-input" id="msTitle" value="${escapeHtml(ms.title)}" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="field-select" id="msStatus">
            <option value="planned" ${ms.status === "planned" ? "selected" : ""}>Planeado</option>
            <option value="in_progress" ${ms.status === "in_progress" ? "selected" : ""}>En curso</option>
            <option value="done" ${ms.status === "done" ? "selected" : ""}>Completado</option>
          </select>
        </div>
        <div class="form-field full">
          <label>Descripción</label>
          <textarea class="field-textarea" id="msDesc" rows="3">${escapeHtml(ms.description || "")}</textarea>
        </div>
      </div>
    `,
    footerHtml: `
      <div>${
        existing ? `<button type="button" class="btn btn-danger btn-sm" id="delMsBtn">Eliminar</button>` : ""
      }</div>
      <div style="display:flex;gap:0.6rem">
        <button type="button" class="btn btn-secondary btn-sm" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary btn-sm" id="saveMsBtn">Guardar</button>
      </div>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      if (existing) {
        document.getElementById("delMsBtn").addEventListener("click", () => {
          state.data.milestones = state.data.milestones.filter((m) => m.id !== existing.id);
          closeModal();
          renderJourney();
          persistData(`${existing.code} eliminado`);
        });
      }
      document.getElementById("saveMsBtn").addEventListener("click", () => {
        const title = document.getElementById("msTitle").value.trim();
        if (!title) {
          showToast("Indica un título para el hito");
          return;
        }
        const saved = {
          ...ms,
          code: document.getElementById("msCode").value.trim() || "Hito",
          title,
          targetVersion: document.getElementById("msVersion").value.trim().replace(/^v/i, ""),
          status: document.getElementById("msStatus").value,
          description: document.getElementById("msDesc").value.trim(),
        };
        if (existing) {
          const i = state.data.milestones.findIndex((m) => m.id === existing.id);
          if (i !== -1) state.data.milestones[i] = saved;
        } else {
          state.data.milestones.push(saved);
        }
        closeModal();
        renderJourney();
        persistData(`${saved.code} guardado`);
      });
    },
  });
}

function createNewNote() {
  const note = {
    id: uid("note"),
    title: `Devlog — ${todayIso()}`,
    category: state.noteCat === "all" ? "devlog" : state.noteCat,
    pinned: false,
    author: state.activeAuthor,
    updatedAt: todayIso(),
    tags: ["vox"],
    content: "## Resumen\n\n- \n\n## Siguiente paso\n\n- [ ] \n",
  };
  state.data.notes.unshift(note);
  state.editingNoteId = note.id;
  state.openNoteIds.add(note.id);
  renderNotes();
  persistData("Nueva nota creada");
  document.getElementById("notas")?.scrollIntoView({ behavior: "smooth" });
}

function openSettingsModal() {
  const { meta } = state.data;
  openModal({
    kicker: "PROYECTO",
    title: "Configuración del equipo",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Nombre del motor</label>
          <input type="text" class="field-input" id="cfgEngine" value="${escapeHtml(meta.engineLabel || "Vox Engine v2")}" />
        </div>
        <div class="form-field">
          <label>Versión activa</label>
          <input type="text" class="field-input" id="cfgVersion" value="${escapeHtml(meta.activeVersion || "0.2.0-dev")}" />
        </div>
        <div class="form-field full">
          <label>Desarrolladores (separados por coma)</label>
          <input type="text" class="field-input" id="cfgAuthors" value="${escapeHtml((meta.authors || []).join(", "))}" />
        </div>
      </div>
    `,
    footerHtml: `
      <span></span>
      <div style="display:flex;gap:0.6rem">
        <button type="button" class="btn btn-secondary btn-sm" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary btn-sm" id="saveCfgBtn">Guardar</button>
      </div>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      document.getElementById("saveCfgBtn").addEventListener("click", () => {
        const authors = document
          .getElementById("cfgAuthors")
          .value.split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        state.data.meta = {
          ...state.data.meta,
          engineLabel: document.getElementById("cfgEngine").value.trim() || "Vox Engine v2",
          activeVersion: document.getElementById("cfgVersion").value.trim().replace(/^v/i, "") || "0.2.0-dev",
          authors: authors.length ? authors : ["Jair"],
        };
        if (!state.data.meta.authors.includes(state.activeAuthor)) {
          state.activeAuthor = state.data.meta.authors[0];
        }
        closeModal();
        renderAll();
        persistData("Configuración actualizada");
      });
    },
  });
}

function openBackupModal() {
  openModal({
    kicker: "DATOS",
    title: "Respaldo y exportación",
    bodyHtml: `
      <p style="margin:0;color:var(--muted);font-size:0.9rem">
        Los datos del proyecto viven en <code>docs/dev-hub.json</code>. Desde aquí puedes exportar
        respaldos o regenerar <code>CHANGELOG.md</code>.
      </p>
      <div style="display:flex;gap:0.65rem;flex-wrap:wrap">
        <button type="button" class="btn btn-primary btn-sm" id="expSyncMd">Escribir CHANGELOG.md</button>
        <button type="button" class="btn btn-secondary btn-sm" id="expDownMd">Descargar CHANGELOG.md</button>
        <button type="button" class="btn btn-secondary btn-sm" id="expDownJson">Descargar dev-hub.json</button>
      </div>
      <div class="form-field" style="padding-top:0.65rem;border-top:1px solid var(--rule)">
        <label>Importar dev-hub.json</label>
        <input type="file" id="impJsonFile" accept="application/json,.json" class="field-input" />
      </div>
      <div style="padding-top:0.65rem;border-top:1px solid var(--rule);display:flex;justify-content:space-between;align-items:center">
        <span style="font-size:0.84rem;color:var(--muted)">Restablecer plantilla inicial de Vox</span>
        <button type="button" class="btn btn-danger btn-sm" id="expResetSeed">Restablecer</button>
      </div>
    `,
    footerHtml: `
      <span style="font-family:var(--mono);font-size:0.75rem;color:var(--muted)">${
        state.serverOnline ? "Git Sync Local activo" : "Modo estático (localStorage)"
      }</span>
      <button type="button" class="btn btn-secondary btn-sm" id="modalCancelBtn">Cerrar</button>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      document.getElementById("expSyncMd").addEventListener("click", syncChangelogToRepo);
      document.getElementById("expDownMd").addEventListener("click", () => {
        downloadFile("CHANGELOG.md", allReleasesToChangelog(state.data.releases), "text/markdown;charset=utf-8");
        showToast("CHANGELOG.md descargado");
      });
      document.getElementById("expDownJson").addEventListener("click", () => {
        downloadFile("dev-hub.json", JSON.stringify(state.data, null, 2), "application/json;charset=utf-8");
        showToast("dev-hub.json descargado");
      });
      document.getElementById("impJsonFile").addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        try {
          const parsed = JSON.parse(await file.text());
          if (!parsed || !Array.isArray(parsed.releases)) throw new Error("JSON sin releases");
          state.data = parsed;
          closeModal();
          renderAll();
          persistData("Datos importados");
        } catch (err) {
          showToast(`Archivo inválido: ${err.message}`);
        }
      });
      document.getElementById("expResetSeed").addEventListener("click", () => {
        if (!confirm("¿Restablecer todos los datos a la plantilla base?")) return;
        state.data = structuredClone(SEED_DATA);
        closeModal();
        renderAll();
        persistData("Plantilla base restablecida");
      });
    },
  });
}

// ============================================================================
// Command Palette (Ctrl+K)
// ============================================================================

function openCmdPalette() {
  const backdrop = document.getElementById("cmdBackdrop");
  const input = document.getElementById("cmdInput");
  backdrop.classList.remove("hidden");
  input.value = "";
  renderCmdResults("");
  setTimeout(() => input.focus(), 10);
}

function closeCmdPalette() {
  document.getElementById("cmdBackdrop").classList.add("hidden");
}

function renderCmdResults(query) {
  const q = query.trim().toLowerCase();
  const items = [
    { kind: "Acción", label: "+ Nueva nota de versión", run: () => openReleaseModal() },
    { kind: "Acción", label: "+ Nueva tarea / bug", run: () => openTaskModal() },
    { kind: "Acción", label: "+ Nueva nota de desarrollo", run: () => createNewNote() },
    { kind: "Acción", label: "Sincronizar CHANGELOG.md", run: () => syncChangelogToRepo() },
    {
      kind: "Modo",
      label: state.mode === "dev" ? "Cambiar a modo VER (lectura)" : "Cambiar a modo DEV (edición)",
      run: () => setMode(state.mode === "dev" ? "read" : "dev"),
    },
    ...(state.data.releases || []).map((r) => ({
      kind: "Versión",
      label: `v${r.version} — ${r.codename || ""}`,
      run: () => {
        document.getElementById(`release-${r.id}`)?.scrollIntoView({ behavior: "smooth" });
      },
    })),
    ...(state.data.tasks || []).map((t) => ({
      kind: t.type === "bug" ? "Bug" : "Tarea",
      label: `${t.id} · ${t.title}`,
      run: () => openTaskModal(t.id),
    })),
    ...(state.data.notes || []).map((n) => ({
      kind: "Nota",
      label: n.title,
      run: () => {
        state.openNoteIds.add(n.id);
        renderNotes();
        document.querySelector(`[data-note-details="${n.id}"]`)?.scrollIntoView({ behavior: "smooth" });
      },
    })),
  ].filter((it) => !q || `${it.kind} ${it.label}`.toLowerCase().includes(q));

  const box = document.getElementById("cmdResults");
  box.innerHTML = items.length
    ? items
        .slice(0, 12)
        .map(
          (it, idx) => `
        <button type="button" class="cmd-item" data-cmd-idx="${idx}">
          <span>${escapeHtml(it.label)}</span>
          <span class="cmd-kind">${escapeHtml(it.kind)}</span>
        </button>
      `
        )
        .join("")
    : `<div class="empty-line" style="padding:1rem;text-align:center">Sin resultados</div>`;

  box.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      closeCmdPalette();
      items[Number(btn.dataset.cmdIdx)].run();
    });
  });
}

// ============================================================================
// Bootstrap & Eventos globales
// ============================================================================

async function bootstrap() {
  initPrintMotion();
  initHalftoneHero();

  let loadedFromServer = false;
  try {
    const healthRes = await fetch("/api/health", { cache: "no-store" });
    if (healthRes.ok) {
      const health = await healthRes.json();
      if (health && health.ok) {
        state.serverOnline = true;
        updateSyncFootnote("online", `${health.dataFile || "docs/dev-hub.json"} · sincronizado`);
        const dataRes = await fetch("/api/data", { cache: "no-store" });
        if (dataRes.ok) {
          state.data = await dataRes.json();
          loadedFromServer = true;
        }
      }
    }
  } catch {
    state.serverOnline = false;
  }

  if (!loadedFromServer) {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && Array.isArray(parsed.releases)) state.data = parsed;
      }
    } catch {
      // fallback to SEED_DATA
    }
    if (!state.serverOnline) {
      updateSyncFootnote("static", "modo estático · guardado en navegador");
    }
  }

  state.activeAuthor = state.data.meta?.defaultAuthor || state.data.meta?.authors?.[0] || "Jair";
  renderAll();
  if (state.serverOnline) fetchRepoLive(true);
}

// Mode switcher (VER | DEV)
document.querySelectorAll(".mode-btn[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

// Filters & section buttons
document.getElementById("taskFilterTabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-task-filter]");
  if (!btn) return;
  state.taskFilter = btn.dataset.taskFilter;
  renderTracker();
});

document.getElementById("noteFilterTabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-note-cat]");
  if (!btn) return;
  state.noteCat = btn.dataset.noteCat;
  state.editingNoteId = null;
  renderNotes();
});

document.getElementById("relSearchInput").addEventListener("input", (e) => {
  state.relSearch = e.target.value;
  renderReleases();
});

document.getElementById("relStatusFilter").addEventListener("change", (e) => {
  state.relStatus = e.target.value;
  renderReleases();
});

document.getElementById("relCrateFilter").addEventListener("change", (e) => {
  state.relCrate = e.target.value;
  renderReleases();
});

document.getElementById("btnNewRelease").addEventListener("click", () => openReleaseModal());
document.getElementById("btnSyncChangelog").addEventListener("click", syncChangelogToRepo);
document.getElementById("btnCopyFullChangelog").addEventListener("click", () => {
  copyText(allReleasesToChangelog(state.data.releases), "CHANGELOG completo copiado");
});
document.getElementById("btnNewTask").addEventListener("click", () => openTaskModal());
document.getElementById("btnNewMilestone").addEventListener("click", () => openMilestoneModal());
document.getElementById("btnNewNote").addEventListener("click", createNewNote);

document.getElementById("activeAuthorSelect").addEventListener("change", (e) => {
  state.activeAuthor = e.target.value;
  state.data.meta.defaultAuthor = state.activeAuthor;
  persistData(`Dev activo: ${state.activeAuthor}`);
});

document.getElementById("btnRefreshRepo").addEventListener("click", () => fetchRepoLive(false));
document.getElementById("btnOpenSettings").addEventListener("click", openSettingsModal);
document.getElementById("btnOpenBackup").addEventListener("click", openBackupModal);

document.getElementById("modalCloseBtn").addEventListener("click", closeModal);
document.getElementById("modalBackdrop").addEventListener("click", (e) => {
  if (e.target.id === "modalBackdrop") closeModal();
});

document.getElementById("openCmdBtn").addEventListener("click", openCmdPalette);
document.getElementById("cmdBackdrop").addEventListener("click", (e) => {
  if (e.target.id === "cmdBackdrop") closeCmdPalette();
});
document.getElementById("cmdInput").addEventListener("input", (e) => renderCmdResults(e.target.value));

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    openCmdPalette();
  } else if (e.key === "Escape") {
    closeModal();
    closeCmdPalette();
  }
});

bootstrap();
