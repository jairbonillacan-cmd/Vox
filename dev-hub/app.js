import { SEED_DATA } from "./seed-data.js";
import {
  escapeHtml,
  renderInlineMarkdown,
  renderMarkdown,
  releaseToMarkdown,
  allReleasesToChangelog,
  releaseToDiscordPost,
} from "./markdown.js";

const STORAGE_KEY = "vox-dev-hub-data-v1";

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
  added: { label: "✨ Nuevo", pill: "pill-success" },
  changed: { label: "⚡ Mejorado", pill: "pill-teal" },
  fixed: { label: "🐛 Corregido", pill: "pill-sky" },
  breaking: { label: "⚠️ Breaking", pill: "pill-danger" },
  tech: { label: "🔧 Técnico / Motor", pill: "pill-purple" },
};

const RELEASE_STATUS = {
  dev: { label: "En Desarrollo", pill: "pill-amber" },
  released: { label: "Publicado", pill: "pill-success" },
  draft: { label: "Borrador", pill: "pill-muted" },
  planned: { label: "Planeado", pill: "pill-sky" },
};

const TASK_COLUMNS = [
  { id: "backlog", label: "Backlog", dot: "#66768e" },
  { id: "in_progress", label: "En Progreso", dot: "#2dd4bf" },
  { id: "review", label: "Revisión / Testing", dot: "#f5b841" },
  { id: "done", label: "Completado", dot: "#34d399" },
];

const TASK_TYPES = {
  feature: { label: "Feature", pill: "pill-teal" },
  bug: { label: "Bug", pill: "pill-danger" },
  perf: { label: "Perf", pill: "pill-amber" },
  shader: { label: "Shader / GPU", pill: "pill-purple" },
  refactor: { label: "Refactor", pill: "pill-sky" },
  docs: { label: "Docs / QA", pill: "pill-muted" },
};

const TASK_PRIORITIES = {
  critical: { label: "Crítica", pill: "pill-danger" },
  high: { label: "Alta", pill: "pill-amber" },
  medium: { label: "Media", pill: "pill-sky" },
  low: { label: "Baja", pill: "pill-muted" },
};

const NOTE_CATEGORIES = {
  devlog: { label: "Devlog", pill: "pill-teal" },
  adr: { label: "ADR (Arquitectura)", pill: "pill-amber" },
  runbook: { label: "Runbook / Comandos", pill: "pill-purple" },
  idea: { label: "Idea / Diseño", pill: "pill-sky" },
};

const CRATE_STATUS = {
  stable: { label: "Estable", pill: "pill-success" },
  active: { label: "En desarrollo", pill: "pill-teal" },
  stub: { label: "Base / Stub", pill: "pill-muted" },
};

const VIEW_HEADERS = {
  overview: {
    title: "Resumen del Proyecto",
    subtitle: "Estado general de Vox Engine, versión activa, hitos y telemetría Git/Cargo",
  },
  releases: {
    title: "Notas de Versión & Changelog",
    subtitle: "Gestiona releases, cambios por crate, exportación a CHANGELOG.md y anuncios",
  },
  board: {
    title: "Tablero Dev & Bugs",
    subtitle: "Seguimiento ágil de features, shaders, rendimiento y bugs por crate",
  },
  roadmap: {
    title: "Roadmap & Hitos",
    subtitle: "Hoja de ruta de Vox (Hito 0 → Hito 5) con entregables interactivos",
  },
  notes: {
    title: "Devlog, Notas Técnicas & ADRs",
    subtitle: "Bitácora de sesiones, decisiones arquitectónicas y comandos del día a día",
  },
  crates: {
    title: "Crates, Git & Almacenamiento",
    subtitle: "Mapa vivo de los 14 miembros del workspace Cargo, Git status y auditoría C:\\VoxRust",
  },
};

const state = {
  view: "overview",
  data: structuredClone(SEED_DATA),
  serverOnline: false,
  repoLive: null,
  diskAudit: null,
  diskAuditing: false,
  activeAuthor: "Jair",
  // Filtros por vista
  relSearch: "",
  relStatus: "all",
  relCrate: "all",
  relCategory: "all",
  boardView: "kanban",
  boardSearch: "",
  boardType: "all",
  boardPriority: "all",
  boardCrate: "all",
  noteFilter: "all",
  noteSearch: "",
  selectedNoteId: null,
  noteEditing: false,
  dragTaskId: null,
};

// ============================================================================
// Helpers & Persistencia
// ============================================================================

function uid(prefix) {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function todayIso() {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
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

function showToast(message, tone = "info") {
  const stack = document.getElementById("toastStack");
  const el = document.createElement("div");
  el.className = `toast ${tone}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateY(6px)";
    el.style.transition = "all 0.2s";
    setTimeout(() => el.remove(), 220);
  }, 3200);
}

async function copyText(text, okMsg = "Copiado al portapapeles") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(okMsg);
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

function milestoneProgress(m) {
  const list = m.deliverables || [];
  if (!list.length) return m.status === "done" ? 100 : 0;
  const done = list.filter((d) => d.done).length;
  return Math.round((done / list.length) * 100);
}

function overallRoadmapProgress() {
  const all = (state.data.milestones || []).flatMap((m) => m.deliverables || []);
  if (!all.length) return 0;
  const done = all.filter((d) => d.done).length;
  return Math.round((done / all.length) * 100);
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
        updateSyncIndicator("online", "Guardado en docs/dev-hub.json");
        if (toastMsg) showToast(toastMsg);
      } catch (err) {
        updateSyncIndicator("static", "Error guardando en disco (respaldo local)");
        showToast(`No se pudo guardar en docs/dev-hub.json: ${err.message}`, "error");
      }
    }, 120);
  } else if (toastMsg) {
    showToast(`${toastMsg} (guardado en navegador)`);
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
      showToast(`Error sincronizando CHANGELOG.md: ${err.message}`, "error");
    }
  } else {
    downloadFile("CHANGELOG.md", md, "text/markdown;charset=utf-8");
    showToast("CHANGELOG.md descargado (inicia Vox-DevHub.bat para escribir directo en el repo)");
  }
}

function updateSyncIndicator(mode, metaText) {
  const dot = document.getElementById("syncDot");
  const title = document.getElementById("syncModeText");
  const meta = document.getElementById("syncMetaText");
  dot.className = `sync-dot ${mode}`;
  if (mode === "online") {
    title.textContent = "Git Sync Local";
    meta.textContent = metaText || "docs/dev-hub.json";
  } else {
    title.textContent = "Modo Estático";
    meta.textContent = metaText || "Guardado en navegador (localStorage)";
  }
}

async function fetchRepoLive(quiet = true) {
  if (!state.serverOnline) return;
  try {
    const res = await fetch("/api/repo/live", { cache: "no-store" });
    if (res.ok) {
      state.repoLive = await res.json();
      renderAll();
      if (!quiet) showToast("Telemetría Git y Workspace Cargo actualizada");
    }
  } catch {
    if (!quiet) showToast("No se pudo actualizar telemetría del repo", "warn");
  }
}

async function runDiskAudit() {
  if (!state.serverOnline) {
    showToast("Inicia Vox-DevHub.bat para auditar C:\\VoxRust en vivo", "warn");
    return;
  }
  state.diskAuditing = true;
  renderMain();
  try {
    const res = await fetch("/api/repo/disk", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.diskAudit = await res.json();
    showToast("Auditoría de C:\\VoxRust completada");
  } catch (err) {
    showToast(`Error en auditoría de disco: ${err.message}`, "error");
  } finally {
    state.diskAuditing = false;
    renderMain();
  }
}

async function bootstrap() {
  let loadedFromServer = false;
  try {
    const healthRes = await fetch("/api/health", { cache: "no-store" });
    if (healthRes.ok) {
      const health = await healthRes.json();
      if (health && health.ok) {
        state.serverOnline = true;
        updateSyncIndicator("online", health.dataFile || "docs/dev-hub.json");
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
        if (parsed && Array.isArray(parsed.releases)) {
          state.data = parsed;
        }
      }
    } catch {
      // use SEED_DATA
    }
    if (!state.serverOnline) {
      updateSyncIndicator("static", "Sin servidor local • localStorage");
    }
  }

  state.activeAuthor = state.data.meta?.defaultAuthor || state.data.meta?.authors?.[0] || "Jair";
  if (state.data.notes?.length) {
    state.selectedNoteId = state.data.notes[0].id;
  }

  renderAll();
  if (state.serverOnline) {
    fetchRepoLive(true);
  }
}

// ============================================================================
// Renderizado General & Chrome
// ============================================================================

function renderChrome() {
  const { meta, releases, tasks, notes } = state.data;
  document.getElementById("sidebarEngineLabel").textContent = `${meta?.engineLabel || "Vox Engine v2"} • Pure Rust`;
  document.getElementById("topVersionPill").textContent = `v${meta?.activeVersion || "0.2.0-dev"}`;

  const openTasks = (tasks || []).filter((t) => t.status !== "done").length;
  document.getElementById("badgeReleases").textContent = String((releases || []).length);
  document.getElementById("badgeTasks").textContent = String(openTasks);
  document.getElementById("badgeRoadmap").textContent = `${overallRoadmapProgress()}%`;
  document.getElementById("badgeNotes").textContent = String((notes || []).length);
  document.getElementById("badgeCrates").textContent = String(
    state.repoLive?.totals?.crates || Object.keys(state.data.crateMeta || {}).length
  );

  // Active nav
  document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === state.view);
  });

  // Topbar header
  const h = VIEW_HEADERS[state.view] || VIEW_HEADERS.overview;
  document.getElementById("pageTitle").textContent = h.title;
  document.getElementById("pageSubtitle").textContent = h.subtitle;

  // Author select
  const sel = document.getElementById("activeAuthorSelect");
  const authors = Array.from(new Set([...(meta?.authors || ["Jair"]), state.activeAuthor]));
  sel.innerHTML = authors
    .map((a) => `<option value="${escapeHtml(a)}" ${a === state.activeAuthor ? "selected" : ""}>${escapeHtml(a)}</option>`)
    .join("");
}

function renderAll() {
  renderChrome();
  renderMain();
}

function renderMain() {
  const root = document.getElementById("mainContent");
  switch (state.view) {
    case "overview":
      root.innerHTML = renderOverviewView();
      break;
    case "releases":
      root.innerHTML = renderReleasesView();
      break;
    case "board":
      root.innerHTML = renderBoardView();
      break;
    case "roadmap":
      root.innerHTML = renderRoadmapView();
      break;
    case "notes":
      root.innerHTML = renderNotesView();
      break;
    case "crates":
      root.innerHTML = renderCratesView();
      break;
    default:
      root.innerHTML = renderOverviewView();
  }
  bindViewEvents();
}

// ============================================================================
// 1. Vista: RESUMEN / OVERVIEW
// ============================================================================

function renderOverviewView() {
  const { meta, releases, tasks, milestones } = state.data;
  const latest = releases[0];
  const openTasks = tasks.filter((t) => t.status !== "done");
  const inProgress = tasks.filter((t) => t.status === "in_progress" || t.status === "review");
  const bugsOpen = openTasks.filter((t) => t.type === "bug").length;
  const criticalOpen = openTasks.filter((t) => t.priority === "critical").length;
  const roadmapPct = overallRoadmapProgress();
  const activeMilestone = milestones.find((m) => m.id === meta.activeMilestoneId) || milestones[0];
  const live = state.repoLive;

  const topCrates = (live?.crates || []).slice(0, 6);
  const maxLines = Math.max(1, ...topCrates.map((c) => c.lines));

  return `
    <section class="hero-banner">
      <div>
        <div class="hero-eyebrow">
          <span>⬢ ${escapeHtml(meta.engineLabel || "Vox Engine v2")}</span>
          <span>•</span>
          <span>${escapeHtml(meta.targetHardware || "Vulkan wgpu 24")}</span>
          ${
            live?.git?.branch
              ? `<span>•</span><span>git:${escapeHtml(live.git.branch)}${
                  live.git.dirtyCount ? ` (${live.git.dirtyCount} cambios)` : " (limpio)"
                }</span>`
              : ""
          }
        </div>
        <h2 class="hero-title">Centro de Operaciones Dev — Vox v${escapeHtml(meta.activeVersion)}</h2>
        <p class="hero-desc">${escapeHtml(meta.tagline || "")}</p>
      </div>
      <div class="hero-actions">
        <button type="button" class="btn btn-primary" data-action="new-release">+ Redactar Notas de Versión</button>
        <button type="button" class="btn btn-teal" data-action="go-view" data-target="releases">Ver Changelog (${releases.length})</button>
        <button type="button" class="btn btn-secondary" data-action="new-note">+ Nota / Devlog</button>
      </div>
    </section>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Versión Activa</div>
        <div class="kpi-value" style="color:var(--teal)">v${escapeHtml(meta.activeVersion)}</div>
        <div class="kpi-sub">${releases.length} versiones registradas • ${
          latest ? escapeHtml(RELEASE_STATUS[latest.status]?.label || latest.status) : "—"
        }</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Roadmap Global</div>
        <div class="kpi-value" style="color:var(--amber)">${roadmapPct}%</div>
        <div class="kpi-sub">Foco: ${activeMilestone ? `${escapeHtml(activeMilestone.code)} (${milestoneProgress(activeMilestone)}%)` : "—"}</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Tablero Activo</div>
        <div class="kpi-value">${openTasks.length} <span style="font-size:14px;color:var(--text-muted)">abiertas</span></div>
        <div class="kpi-sub">${inProgress.length} en curso/revisión • ${bugsOpen} bug(s)${
          criticalOpen ? ` • ${criticalOpen} crítica` : ""
        }</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Código del Workspace</div>
        <div class="kpi-value">${live ? formatNumber(live.totals.lines) : "~20,000"} <span style="font-size:13px;color:var(--text-muted)">LOC</span></div>
        <div class="kpi-sub">${
          live
            ? `${live.totals.crates} crates • ${live.totals.rustFiles} .rs • ${live.totals.shaderFiles} .wgsl`
            : "14 crates Cargo • Rust 2024"
        }</div>
      </div>
    </section>

    <section class="grid-2-asym" style="margin-bottom:16px">
      <!-- Última versión -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker amber">ÚLTIMA VERSIÓN / BORRADOR ACTIVO</div>
            <h3 class="card-title">${
              latest ? `v${escapeHtml(latest.version)} — ${escapeHtml(latest.codename || "Sin nombre clave")}` : "Sin versiones"
            }</h3>
          </div>
          ${
            latest
              ? `<div style="display:flex;gap:6px">
                  <span class="pill ${RELEASE_STATUS[latest.status]?.pill || "pill-muted"}">${escapeHtml(
                    RELEASE_STATUS[latest.status]?.label || latest.status
                  )}</span>
                  <button type="button" class="btn btn-secondary btn-sm" data-action="edit-release" data-id="${escapeHtml(
                    latest.id
                  )}">Editar</button>
                </div>`
              : ""
          }
        </div>
        ${
          latest
            ? `
          <p class="release-summary">${renderInlineMarkdown(latest.summary || "")}</p>
          ${
            latest.highlights?.length
              ? `<div class="highlights-box">
                  <div class="highlights-title">DESTACADOS DE ESTA VERSIÓN</div>
                  <ul class="highlights-list">${latest.highlights.map((h) => `<li>${renderInlineMarkdown(h)}</li>`).join("")}</ul>
                </div>`
              : ""
          }
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
            <span style="font-size:12px;color:var(--text-muted)">${(latest.entries || []).length} cambios documentados • Autor: ${escapeHtml(
                latest.author || "—"
              )} • ${escapeHtml(latest.date || "")}</span>
            <div style="display:flex;gap:6px">
              <button type="button" class="btn btn-ghost-xs" data-action="copy-release-md" data-id="${escapeHtml(
                latest.id
              )}">Copiar MD</button>
              <button type="button" class="btn btn-ghost-xs" data-action="copy-release-discord" data-id="${escapeHtml(
                latest.id
              )}">Post Discord</button>
              <button type="button" class="btn btn-teal btn-sm" data-action="go-view" data-target="releases">Abrir historial →</button>
            </div>
          </div>
        `
            : `<div class="empty-state">Aún no hay versiones registradas.</div>`
        }
      </div>

      <!-- En Progreso ahora -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker">EN CURSO Y REVISIÓN</div>
            <h3 class="card-title">Foco del Sprint Actual</h3>
          </div>
          <button type="button" class="btn btn-ghost-xs" data-action="go-view" data-target="board">Ir al Tablero →</button>
        </div>
        ${
          inProgress.length
            ? `<div style="display:flex;flex-direction:column;gap:8px">
                ${inProgress
                  .slice(0, 5)
                  .map(
                    (t) => `
                  <div class="git-row" style="cursor:pointer" data-action="edit-task" data-id="${escapeHtml(t.id)}">
                    <span class="pill pill-mono ${t.status === "review" ? "pill-amber" : "pill-teal"}">${escapeHtml(t.id)}</span>
                    <div style="flex:1;min-width:0">
                      <div class="git-subject">${renderInlineMarkdown(t.title)}</div>
                      <div class="git-meta">${escapeHtml(t.crate)} • ${escapeHtml(
                        TASK_PRIORITIES[t.priority]?.label || t.priority
                      )} • ${escapeHtml(t.assignee || "Sin asignar")}</div>
                    </div>
                  </div>
                `
                  )
                  .join("")}
              </div>`
            : `<div class="empty-state">No hay tareas en curso ahora mismo.</div>`
        }
      </div>
    </section>

    <section class="grid-2">
      <!-- Git live -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker">TELEMETRÍA GIT EN VIVO</div>
            <h3 class="card-title">${
              live ? `Rama <code>${escapeHtml(live.git.branch)}</code> • ${live.git.dirtyCount} cambios locales` : "Historial Git"
            }</h3>
          </div>
          <button type="button" class="btn btn-ghost-xs" data-action="go-view" data-target="crates">Ver detalle →</button>
        </div>
        ${
          live?.git?.commits?.length
            ? `<div class="git-list">
                ${live.git.commits
                  .slice(0, 6)
                  .map(
                    (c) => `
                  <div class="git-row">
                    <span class="git-hash">${escapeHtml(c.shortHash)}</span>
                    <div style="flex:1;min-width:0">
                      <div class="git-subject">${escapeHtml(c.subject)}</div>
                      <div class="git-meta">${escapeHtml(c.author)} • ${escapeHtml(c.date)}</div>
                    </div>
                  </div>
                `
                  )
                  .join("")}
              </div>`
            : `<div class="empty-state">${
                state.serverOnline
                  ? "Cargando commits de Git..."
                  : "Inicia el hub con Vox-DevHub.bat para ver commits y git status en tiempo real."
              }</div>`
        }
      </div>

      <!-- Top Crates LOC -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker amber">MOTOR RUST • DISTRIBUCIÓN DE CÓDIGO</div>
            <h3 class="card-title">Crates Principales por LOC</h3>
          </div>
          <button type="button" class="btn btn-ghost-xs" data-action="go-view" data-target="crates">Ver los 14 →</button>
        </div>
        ${
          topCrates.length
            ? `<div style="display:flex;flex-direction:column;gap:10px">
                ${topCrates
                  .map((c) => {
                    const pct = Math.max(4, Math.round((c.lines / maxLines) * 100));
                    return `
                    <div>
                      <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px">
                        <span style="font-family:var(--font-mono);font-weight:600">${escapeHtml(c.name)}</span>
                        <span style="font-family:var(--font-mono);color:var(--text-secondary)">${formatNumber(
                          c.lines
                        )} LOC • ${c.files} arch.${c.shaderFiles ? ` (${c.shaderFiles} wgsl)` : ""}</span>
                      </div>
                      <div class="progress-track"><div class="progress-fill ${
                        c.kind === "app" ? "amber" : ""
                      }" style="width:${pct}%"></div></div>
                    </div>`;
                  })
                  .join("")}
              </div>`
            : `<div class="empty-state">Conecta el servidor local (Vox-DevHub.bat) para medir LOC en vivo.</div>`
        }
      </div>
    </section>
  `;
}

// ============================================================================
// 2. Vista: NOTAS DE VERSIÓN & CHANGELOG
// ============================================================================

function renderReleasesView() {
  const q = state.relSearch.trim().toLowerCase();
  const filtered = (state.data.releases || []).filter((rel) => {
    if (state.relStatus !== "all" && rel.status !== state.relStatus) return false;
    if (state.relCrate !== "all") {
      const hasCrate = (rel.entries || []).some((e) => e.crate === state.relCrate);
      if (!hasCrate) return false;
    }
    if (state.relCategory !== "all") {
      const hasCat = (rel.entries || []).some((e) => e.category === state.relCategory);
      if (!hasCat) return false;
    }
    if (q) {
      const haystack = [
        rel.version,
        rel.codename,
        rel.summary,
        rel.author,
        ...(rel.highlights || []),
        ...(rel.entries || []).map((e) => `${e.crate} ${e.text} ${e.ref}`),
      ]
        .join(" ")
        .toLowerCase();
      if (!haystack.includes(q)) return false;
    }
    return true;
  });

  const milestonesMap = Object.fromEntries((state.data.milestones || []).map((m) => [m.id, m]));

  return `
    <div class="toolbar">
      <div class="filter-group">
        <input type="text" class="input" id="relSearchInput" placeholder="Buscar versión, cambio, commit o crate..." value="${escapeHtml(
          state.relSearch
        )}" style="min-width:250px" />
        <select class="select" id="relStatusFilter">
          <option value="all" ${state.relStatus === "all" ? "selected" : ""}>Todos los estados</option>
          ${Object.entries(RELEASE_STATUS)
            .map(([k, v]) => `<option value="${k}" ${state.relStatus === k ? "selected" : ""}>${v.label}</option>`)
            .join("")}
        </select>
        <select class="select" id="relCategoryFilter">
          <option value="all" ${state.relCategory === "all" ? "selected" : ""}>Todas las categorías</option>
          ${Object.entries(ENTRY_CATEGORIES)
            .map(([k, v]) => `<option value="${k}" ${state.relCategory === k ? "selected" : ""}>${v.label}</option>`)
            .join("")}
        </select>
        <select class="select" id="relCrateFilter">
          <option value="all" ${state.relCrate === "all" ? "selected" : ""}>Todos los crates</option>
          ${CRATE_CHOICES.map((c) => `<option value="${c}" ${state.relCrate === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>
      <div class="filter-group">
        <button type="button" class="btn btn-secondary btn-sm" data-action="copy-all-changelog">📋 Copiar CHANGELOG completo</button>
        <button type="button" class="btn btn-primary btn-sm" data-action="new-release">+ Nueva Versión</button>
      </div>
    </div>

    <div class="release-list">
      ${
        filtered.length
          ? filtered
              .map((rel) => {
                const st = RELEASE_STATUS[rel.status] || RELEASE_STATUS.draft;
                const ms = milestonesMap[rel.milestoneId];
                const entries = (rel.entries || []).filter((e) => {
                  if (state.relCrate !== "all" && e.crate !== state.relCrate) return false;
                  if (state.relCategory !== "all" && e.category !== state.relCategory) return false;
                  return true;
                });
                const catOrder = ["breaking", "added", "changed", "fixed", "tech"];

                return `
                  <article class="release-card ${rel.status === "dev" ? "is-dev" : ""}">
                    <div class="release-top">
                      <div>
                        <div class="release-version-row">
                          <span class="release-version-tag">v${escapeHtml(rel.version)}</span>
                          ${rel.codename ? `<span class="release-codename">${escapeHtml(rel.codename)}</span>` : ""}
                          <span class="pill ${st.pill}">${st.label}</span>
                          ${ms ? `<span class="pill pill-muted">${escapeHtml(ms.code)}</span>` : ""}
                        </div>
                        <div class="release-meta">
                          <span>📅 ${escapeHtml(rel.date || "Sin fecha")}</span>
                          <span>👤 ${escapeHtml(rel.author || "Equipo Vox")}</span>
                          <span>📝 ${(rel.entries || []).length} cambio(s)</span>
                        </div>
                      </div>
                      <div class="release-actions">
                        ${
                          rel.status !== "released"
                            ? `<button type="button" class="btn btn-teal btn-sm" data-action="publish-release" data-id="${escapeHtml(
                                rel.id
                              )}">✓ Publicar</button>`
                            : ""
                        }
                        <button type="button" class="btn btn-secondary btn-sm" data-action="edit-release" data-id="${escapeHtml(
                          rel.id
                        )}">Editar</button>
                        <button type="button" class="btn btn-secondary btn-sm" data-action="copy-release-md" data-id="${escapeHtml(
                          rel.id
                        )}">MD</button>
                        <button type="button" class="btn btn-secondary btn-sm" data-action="copy-release-discord" data-id="${escapeHtml(
                          rel.id
                        )}">Discord</button>
                        <button type="button" class="btn btn-danger btn-sm" data-action="delete-release" data-id="${escapeHtml(
                          rel.id
                        )}" title="Eliminar versión">✕</button>
                      </div>
                    </div>

                    ${rel.summary ? `<p class="release-summary">${renderInlineMarkdown(rel.summary)}</p>` : ""}

                    ${
                      rel.highlights?.length
                        ? `<div class="highlights-box">
                            <div class="highlights-title">DESTACADOS</div>
                            <ul class="highlights-list">${rel.highlights
                              .map((h) => `<li>${renderInlineMarkdown(h)}</li>`)
                              .join("")}</ul>
                          </div>`
                        : ""
                    }

                    ${catOrder
                      .map((cat) => {
                        const group = entries.filter((e) => e.category === cat);
                        if (!group.length) return "";
                        const metaCat = ENTRY_CATEGORIES[cat];
                        return `
                          <div class="entry-group">
                            <div class="entry-group-title">
                              <span class="pill ${metaCat.pill}">${metaCat.label}</span>
                              <span style="color:var(--text-muted);font-weight:500">(${group.length})</span>
                            </div>
                            <ul class="entry-items">
                              ${group
                                .map(
                                  (e) => `
                                <li class="entry-item">
                                  ${
                                    e.crate
                                      ? `<span class="pill pill-mono pill-muted">${escapeHtml(e.crate)}</span>`
                                      : ""
                                  }
                                  <span class="entry-text">${renderInlineMarkdown(e.text)}</span>
                                  ${
                                    e.ref
                                      ? `<span class="pill pill-mono pill-amber">${escapeHtml(e.ref)}</span>`
                                      : ""
                                  }
                                </li>
                              `
                                )
                                .join("")}
                            </ul>
                          </div>
                        `;
                      })
                      .join("")}
                  </article>
                `;
              })
              .join("")
          : `<div class="empty-state">No hay versiones que coincidan con el filtro actual.</div>`
      }
    </div>
  `;
}

// ============================================================================
// 3. Vista: TABLERO DEV (KANBAN & BUGS)
// ============================================================================

function getFilteredTasks() {
  const q = state.boardSearch.trim().toLowerCase();
  return (state.data.tasks || []).filter((t) => {
    if (state.boardType !== "all" && t.type !== state.boardType) return false;
    if (state.boardPriority !== "all" && t.priority !== state.boardPriority) return false;
    if (state.boardCrate !== "all" && t.crate !== state.boardCrate) return false;
    if (q) {
      const hay = `${t.id} ${t.title} ${t.description} ${t.crate} ${t.assignee} ${t.releaseVersion}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderBoardView() {
  const tasks = getFilteredTasks();
  const milestonesMap = Object.fromEntries((state.data.milestones || []).map((m) => [m.id, m.code]));

  return `
    <div class="toolbar">
      <div class="filter-group">
        <input type="text" class="input" id="boardSearchInput" placeholder="Buscar tarea, ID o bug..." value="${escapeHtml(
          state.boardSearch
        )}" style="min-width:220px" />
        <select class="select" id="boardTypeFilter">
          <option value="all" ${state.boardType === "all" ? "selected" : ""}>Todos los tipos</option>
          ${Object.entries(TASK_TYPES)
            .map(([k, v]) => `<option value="${k}" ${state.boardType === k ? "selected" : ""}>${v.label}</option>`)
            .join("")}
        </select>
        <select class="select" id="boardPriorityFilter">
          <option value="all" ${state.boardPriority === "all" ? "selected" : ""}>Todas las prioridades</option>
          ${Object.entries(TASK_PRIORITIES)
            .map(([k, v]) => `<option value="${k}" ${state.boardPriority === k ? "selected" : ""}>${v.label}</option>`)
            .join("")}
        </select>
        <select class="select" id="boardCrateFilter">
          <option value="all" ${state.boardCrate === "all" ? "selected" : ""}>Todos los crates</option>
          ${CRATE_CHOICES.map((c) => `<option value="${c}" ${state.boardCrate === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>

      <div class="filter-group">
        <div class="seg-group">
          <button type="button" class="seg-btn ${state.boardView === "kanban" ? "active" : ""}" data-board-mode="kanban">Kanban</button>
          <button type="button" class="seg-btn ${state.boardView === "list" ? "active" : ""}" data-board-mode="list">Lista</button>
        </div>
        <button type="button" class="btn btn-primary btn-sm" data-action="new-task">+ Nueva Tarea / Bug</button>
      </div>
    </div>

    ${
      state.boardView === "kanban"
        ? `
      <div class="kanban-grid">
        ${TASK_COLUMNS.map((col, colIdx) => {
          const colTasks = tasks.filter((t) => t.status === col.id);
          return `
            <div class="kanban-col" data-drop-col="${col.id}">
              <div class="kanban-col-head">
                <div class="kanban-col-title">
                  <span class="col-dot" style="background:${col.dot}"></span>
                  <span>${col.label}</span>
                  <span class="nav-badge">${colTasks.length}</span>
                </div>
                <button type="button" class="btn-ghost-xs" data-action="new-task" data-status="${col.id}" title="Añadir en ${col.label}">+</button>
              </div>
              ${
                colTasks.length
                  ? colTasks
                      .map((t) => {
                        const typeMeta = TASK_TYPES[t.type] || TASK_TYPES.feature;
                        const prioMeta = TASK_PRIORITIES[t.priority] || TASK_PRIORITIES.medium;
                        return `
                        <div class="task-card" draggable="true" data-task-id="${escapeHtml(t.id)}">
                          <div class="task-top">
                            <span class="task-id">${escapeHtml(t.id)}</span>
                            <span class="pill ${prioMeta.pill}">${prioMeta.label}</span>
                          </div>
                          <div class="task-title" data-action="edit-task" data-id="${escapeHtml(t.id)}" style="cursor:pointer">${renderInlineMarkdown(
                            t.title
                          )}</div>
                          ${t.description ? `<p class="task-desc-preview">${renderInlineMarkdown(t.description)}</p>` : ""}
                          <div class="task-tags">
                            <span class="pill ${typeMeta.pill}">${typeMeta.label}</span>
                            <span class="pill pill-mono pill-muted">${escapeHtml(t.crate)}</span>
                            ${
                              t.releaseVersion
                                ? `<span class="pill pill-mono pill-amber">v${escapeHtml(t.releaseVersion)}</span>`
                                : ""
                            }
                          </div>
                          <div class="task-foot">
                            <span>${escapeHtml(t.assignee || "Sin asignar")}${
                              milestonesMap[t.milestoneId] ? ` • ${escapeHtml(milestonesMap[t.milestoneId])}` : ""
                            }</span>
                            <div class="task-move-btns">
                              ${
                                colIdx > 0
                                  ? `<button type="button" class="btn-ghost-xs" data-move-task="${escapeHtml(
                                      t.id
                                    )}" data-move-to="${TASK_COLUMNS[colIdx - 1].id}" title="Mover a ${
                                      TASK_COLUMNS[colIdx - 1].label
                                    }">←</button>`
                                  : ""
                              }
                              ${
                                colIdx < TASK_COLUMNS.length - 1
                                  ? `<button type="button" class="btn-ghost-xs" data-move-task="${escapeHtml(
                                      t.id
                                    )}" data-move-to="${TASK_COLUMNS[colIdx + 1].id}" title="Mover a ${
                                      TASK_COLUMNS[colIdx + 1].label
                                    }">→</button>`
                                  : ""
                              }
                            </div>
                          </div>
                        </div>
                      `;
                      })
                      .join("")
                  : `<div class="empty-state" style="padding:20px 10px;font-size:12px">Arrastra aquí una tarjeta o pulsa +</div>`
              }
            </div>
          `;
        }).join("")}
      </div>
    `
        : `
      <div class="card" style="padding:0">
        <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Título</th>
              <th>Estado</th>
              <th>Tipo</th>
              <th>Prioridad</th>
              <th>Crate</th>
              <th>Versión</th>
              <th>Resp.</th>
            </tr>
          </thead>
          <tbody>
            ${
              tasks.length
                ? tasks
                    .map((t) => {
                      const col = TASK_COLUMNS.find((c) => c.id === t.status) || TASK_COLUMNS[0];
                      const typeMeta = TASK_TYPES[t.type] || TASK_TYPES.feature;
                      const prioMeta = TASK_PRIORITIES[t.priority] || TASK_PRIORITIES.medium;
                      return `
                      <tr style="cursor:pointer" data-action="edit-task" data-id="${escapeHtml(t.id)}">
                        <td class="pill-mono col-nowrap" style="color:var(--text-muted)">${escapeHtml(t.id)}</td>
                        <td style="font-weight:600;min-width:220px">${renderInlineMarkdown(t.title)}</td>
                        <td class="col-nowrap"><span class="pill pill-muted">${col.label}</span></td>
                        <td class="col-nowrap"><span class="pill ${typeMeta.pill}">${typeMeta.label}</span></td>
                        <td class="col-nowrap"><span class="pill ${prioMeta.pill}">${prioMeta.label}</span></td>
                        <td class="col-nowrap"><span class="pill pill-mono pill-muted">${escapeHtml(t.crate)}</span></td>
                        <td class="col-nowrap">${
                          t.releaseVersion
                            ? `<span class="pill pill-mono pill-amber">v${escapeHtml(t.releaseVersion)}</span>`
                            : "—"
                        }</td>
                        <td class="col-nowrap" style="color:var(--text-secondary)">${escapeHtml(t.assignee || "—")}</td>
                      </tr>
                    `;
                    })
                    .join("")
                : `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:26px">Sin tareas con este filtro.</td></tr>`
            }
          </tbody>
        </table>
        </div>
      </div>
    `
    }
  `;
}

// ============================================================================
// 4. Vista: ROADMAP & HITOS
// ============================================================================

function renderRoadmapView() {
  const milestones = state.data.milestones || [];
  const totalPct = overallRoadmapProgress();
  const totalDeliv = milestones.reduce((s, m) => s + (m.deliverables?.length || 0), 0);
  const doneDeliv = milestones.reduce((s, m) => s + (m.deliverables || []).filter((d) => d.done).length, 0);

  const msStatusMeta = {
    done: { label: "Completado", pill: "pill-success" },
    in_progress: { label: "En Progreso", pill: "pill-teal" },
    planned: { label: "Planeado", pill: "pill-muted" },
  };

  return `
    <div class="card" style="margin-bottom:16px">
      <div class="card-head" style="margin-bottom:10px">
        <div>
          <div class="card-kicker">AVANCE TOTAL DE VOX ENGINE (HITO 0 → HITO 5)</div>
          <h3 class="card-title">${doneDeliv} de ${totalDeliv} entregables completados (${totalPct}%)</h3>
        </div>
        <button type="button" class="btn btn-primary btn-sm" data-action="new-milestone">+ Nuevo Hito</button>
      </div>
      <div class="progress-track" style="height:10px">
        <div class="progress-fill" style="width:${totalPct}%"></div>
      </div>
    </div>

    <div class="roadmap-grid">
      ${milestones
        .map((m) => {
          const pct = milestoneProgress(m);
          const st = msStatusMeta[m.status] || msStatusMeta.planned;
          const linkedTasks = (state.data.tasks || []).filter((t) => t.milestoneId === m.id);
          const linkedDone = linkedTasks.filter((t) => t.status === "done").length;

          return `
            <article class="milestone-card ${m.status === "in_progress" ? "active" : ""}">
              <div class="card-head" style="margin-bottom:0">
                <div>
                  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                    <span class="pill pill-amber">${escapeHtml(m.code)}</span>
                    <span class="pill ${st.pill}">${st.label}</span>
                    ${
                      m.targetVersion
                        ? `<span class="pill pill-mono pill-muted">meta v${escapeHtml(m.targetVersion)}</span>`
                        : ""
                    }
                  </div>
                  <h3 class="card-title" style="margin-top:6px">${escapeHtml(m.title)}</h3>
                </div>
                <button type="button" class="btn btn-secondary btn-sm" data-action="edit-milestone" data-id="${escapeHtml(
                  m.id
                )}">Editar</button>
              </div>

              <p style="margin:0;font-size:13px;color:var(--text-secondary)">${renderInlineMarkdown(m.description || "")}</p>

              <div>
                <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;color:var(--text-secondary)">
                  <span>Progreso de entregables</span>
                  <span style="font-family:var(--font-mono);color:var(--teal);font-weight:600">${pct}%</span>
                </div>
                <div class="progress-track">
                  <div class="progress-fill ${pct === 100 ? "" : "amber"}" style="width:${pct}%"></div>
                </div>
              </div>

              <div class="deliverable-list">
                ${(m.deliverables || [])
                  .map(
                    (d) => `
                  <label class="deliverable-row ${d.done ? "done" : ""}">
                    <input type="checkbox" ${d.done ? "checked" : ""} data-toggle-deliverable="${escapeHtml(
                      m.id
                    )}" data-deliv-id="${escapeHtml(d.id)}" />
                    <span>${escapeHtml(d.text)}</span>
                    <button type="button" class="deliverable-del" data-del-deliverable="${escapeHtml(
                      m.id
                    )}" data-deliv-id="${escapeHtml(d.id)}" title="Quitar entregable">✕</button>
                  </label>
                `
                  )
                  .join("")}
              </div>

              <form class="inline-add-row" data-add-deliverable-form="${escapeHtml(m.id)}">
                <input type="text" class="input" name="text" placeholder="Añadir entregable a ${escapeHtml(m.code)}..." />
                <button type="submit" class="btn btn-secondary btn-sm">Añadir</button>
              </form>

              <div style="font-size:11.5px;color:var(--text-muted);display:flex;justify-content:space-between">
                <span>Tareas vinculadas: ${linkedDone}/${linkedTasks.length} completadas</span>
              </div>
            </article>
          `;
        })
        .join("")}
    </div>
  `;
}

// ============================================================================
// 5. Vista: DEVLOG, NOTAS TÉCNICAS & ADRs
// ============================================================================

function renderNotesView() {
  const q = state.noteSearch.trim().toLowerCase();
  const notes = [...(state.data.notes || [])]
    .filter((n) => {
      if (state.noteFilter !== "all" && n.category !== state.noteFilter) return false;
      if (q) {
        const hay = `${n.title} ${n.content} ${(n.tags || []).join(" ")} ${n.author}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)));

  let selected = notes.find((n) => n.id === state.selectedNoteId) || notes[0] || null;
  if (selected && selected.id !== state.selectedNoteId) {
    state.selectedNoteId = selected.id;
  }

  return `
    <div class="toolbar">
      <div class="filter-group">
        <input type="text" class="input" id="noteSearchInput" placeholder="Buscar en notas, ADRs o comandos..." value="${escapeHtml(
          state.noteSearch
        )}" style="min-width:250px" />
        <div class="seg-group">
          <button type="button" class="seg-btn ${state.noteFilter === "all" ? "active" : ""}" data-note-cat="all">Todas</button>
          ${Object.entries(NOTE_CATEGORIES)
            .map(
              ([k, v]) =>
                `<button type="button" class="seg-btn ${
                  state.noteFilter === k ? "active" : ""
                }" data-note-cat="${k}">${v.label.split(" ")[0]}</button>`
            )
            .join("")}
        </div>
      </div>
      <button type="button" class="btn btn-primary btn-sm" data-action="new-note">+ Nueva Nota / Devlog</button>
    </div>

    <div class="notes-layout">
      <div class="notes-sidebar">
        ${
          notes.length
            ? notes
                .map((n) => {
                  const cat = NOTE_CATEGORIES[n.category] || NOTE_CATEGORIES.devlog;
                  return `
                  <button type="button" class="note-list-item ${
                    selected && selected.id === n.id ? "active" : ""
                  }" data-select-note="${escapeHtml(n.id)}">
                    <div class="note-list-title">${n.pinned ? "📌 " : ""}${escapeHtml(n.title)}</div>
                    <div class="note-list-meta">
                      <span class="pill ${cat.pill}">${cat.label.split(" ")[0]}</span>
                      <span>${escapeHtml(n.updatedAt || "")}</span>
                      <span>• ${escapeHtml(n.author || "")}</span>
                    </div>
                  </button>
                `;
                })
                .join("")
            : `<div class="empty-state">No hay notas que coincidan.</div>`
        }
      </div>

      <div class="card">
        ${
          selected
            ? state.noteEditing
              ? renderNoteEditorInline(selected)
              : renderNoteReader(selected)
            : `<div class="empty-state">Selecciona una nota o crea una nueva para documentar decisiones, pruebas de rendimiento o comandos.</div>`
        }
      </div>
    </div>
  `;
}

function renderNoteReader(note) {
  const cat = NOTE_CATEGORIES[note.category] || NOTE_CATEGORIES.devlog;
  return `
    <div class="card-head" style="align-items:flex-start;border-bottom:1px solid var(--border-subtle);padding-bottom:14px">
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
          <span class="pill ${cat.pill}">${cat.label}</span>
          ${(note.tags || []).map((t) => `<span class="pill pill-mono pill-muted">#${escapeHtml(t)}</span>`).join("")}
        </div>
        <h2 class="card-title" style="font-size:20px">${escapeHtml(note.title)}</h2>
        <div style="font-size:12px;color:var(--text-muted);margin-top:4px">
          Actualizado: ${escapeHtml(note.updatedAt || "—")} • Autor: ${escapeHtml(note.author || "—")}
        </div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap">
        <button type="button" class="btn btn-secondary btn-sm" data-action="toggle-pin-note" data-id="${escapeHtml(
          note.id
        )}">${note.pinned ? "Desfijar" : "📌 Fijar"}</button>
        <button type="button" class="btn btn-teal btn-sm" data-action="start-edit-note">Editar Markdown</button>
        <button type="button" class="btn btn-danger btn-sm" data-action="delete-note" data-id="${escapeHtml(
          note.id
        )}">Eliminar</button>
      </div>
    </div>
    <div class="md-body">${renderMarkdown(note.content)}</div>
  `;
}

function renderNoteEditorInline(note) {
  return `
    <form id="inlineNoteForm" style="display:flex;flex-direction:column;gap:12px">
      <div class="form-grid">
        <div class="form-field full">
          <label>Título de la nota</label>
          <input type="text" class="input" name="title" required value="${escapeHtml(note.title)}" />
        </div>
        <div class="form-field">
          <label>Categoría</label>
          <select class="select" name="category">
            ${Object.entries(NOTE_CATEGORIES)
              .map(([k, v]) => `<option value="${k}" ${note.category === k ? "selected" : ""}>${v.label}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Etiquetas (separadas por coma)</label>
          <input type="text" class="input" name="tags" value="${escapeHtml((note.tags || []).join(", "))}" />
        </div>
        <div class="form-field full">
          <label>Contenido en Markdown (soporta títulos, listas, checklists \`- [x]\`, tablas y bloques \`\`\`powershell)</label>
          <textarea class="textarea mono" name="content" rows="16">${escapeHtml(note.content)}</textarea>
        </div>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button type="button" class="btn btn-secondary" data-action="cancel-edit-note">Cancelar</button>
        <button type="submit" class="btn btn-primary">Guardar cambios</button>
      </div>
    </form>
  `;
}

// ============================================================================
// 6. Vista: CRATES, GIT & DISCO
// ============================================================================

function renderCratesView() {
  const live = state.repoLive;
  const crateMeta = state.data.crateMeta || {};
  const liveByName = Object.fromEntries((live?.crates || []).map((c) => [c.name, c]));
  const allNames = Array.from(new Set([...(live?.crates || []).map((c) => c.name), ...Object.keys(crateMeta)]));
  const maxLines = Math.max(1, ...(live?.crates || []).map((c) => c.lines));
  const audit = state.diskAudit;

  return `
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Cargo Workspace</div>
        <div class="kpi-value" style="color:var(--teal)">${allNames.length} <span style="font-size:14px;color:var(--text-muted)">miembros</span></div>
        <div class="kpi-sub">Edition ${escapeHtml(live?.edition || "2024")} • v${escapeHtml(live?.workspaceVersion || "0.1.0")}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Líneas Rust + WGSL</div>
        <div class="kpi-value">${live ? formatNumber(live.totals.lines) : "—"}</div>
        <div class="kpi-sub">${live ? `${live.totals.rustFiles} archivos .rs • ${live.totals.shaderFiles} shaders .wgsl` : "Requiere servidor local"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Git Working Tree</div>
        <div class="kpi-value" style="color:${live?.git?.dirtyCount ? "var(--amber)" : "var(--success)"}">${
          live ? live.git.dirtyCount : "—"
        } <span style="font-size:14px;color:var(--text-muted)">cambios</span></div>
        <div class="kpi-sub">Rama: ${escapeHtml(live?.git?.branch || "—")}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Almacenamiento C:\\VoxRust</div>
        <div class="kpi-value" style="color:var(--amber)">${audit ? formatBytes(audit.totalRustBytes) : "Bajo demanda"}</div>
        <div class="kpi-sub">${
          audit
            ? audit.leakCount === 0
              ? "✓ 0 fugas en %USERPROFILE% ni Vox\\target"
              : `⚠ ${audit.leakCount} fuga(s) detectada(s)`
            : "Pulsa Auditar Disco abajo"
        }</div>
      </div>
    </section>

    <div class="card" style="margin-bottom:16px">
      <div class="card-head">
        <div>
          <div class="card-kicker">ARQUITECTURA MODULAR DEL MOTOR</div>
          <h3 class="card-title">Mapa de Crates & Apps</h3>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" data-action="refresh-repo">↻ Re-escanear LOC</button>
      </div>

      <div class="crates-grid">
        ${allNames
          .map((name) => {
            const c = liveByName[name];
            const meta = crateMeta[name] || { status: "active", owner: "Equipo Vox", role: "" };
            const st = CRATE_STATUS[meta.status] || CRATE_STATUS.active;
            const locPct = c ? Math.max(3, Math.round((c.lines / maxLines) * 100)) : 0;
            const openCount = (state.data.tasks || []).filter((t) => t.crate === name && t.status !== "done").length;

            return `
              <div class="crate-card">
                <div class="crate-head">
                  <span class="crate-name">${escapeHtml(name)}</span>
                  <div style="display:flex;gap:5px;align-items:center">
                    ${c?.kind === "app" ? `<span class="pill pill-amber">APP</span>` : ""}
                    <select class="select" style="padding:3px 6px;font-size:11px" data-crate-status="${escapeHtml(name)}">
                      ${Object.entries(CRATE_STATUS)
                        .map(([k, v]) => `<option value="${k}" ${meta.status === k ? "selected" : ""}>${v.label}</option>`)
                        .join("")}
                    </select>
                  </div>
                </div>
                <p style="margin:0;font-size:12.5px;color:var(--text-secondary)">${escapeHtml(meta.role || "Sin descripción")}</p>
                ${
                  c
                    ? `
                  <div class="crate-metrics">
                    <span>${formatNumber(c.lines)} LOC</span>
                    <span>• ${c.rustFiles} .rs</span>
                    ${c.shaderFiles ? `<span>• ${c.shaderFiles} .wgsl</span>` : ""}
                  </div>
                  <div class="progress-track" style="height:5px"><div class="progress-fill ${
                    c.kind === "app" ? "amber" : ""
                  }" style="width:${locPct}%"></div></div>
                  ${
                    c.shaders?.length
                      ? `<div style="display:flex;gap:4px;flex-wrap:wrap">${c.shaders
                          .map((s) => `<span class="pill pill-mono pill-purple">${escapeHtml(s)}</span>`)
                          .join("")}</div>`
                      : ""
                  }
                `
                    : ""
                }
                <div style="display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--text-muted);margin-top:auto;padding-top:6px;border-top:1px solid rgba(54,72,96,0.28)">
                  <span>Owner: <strong style="color:var(--text-secondary)">${escapeHtml(meta.owner || "—")}</strong> • ${openCount} tarea(s)</span>
                  <div style="display:flex;gap:6px">
                    <button type="button" class="btn-link-xs" data-filter-crate-board="${escapeHtml(name)}">Tareas</button>
                    <button type="button" class="btn-link-xs" data-filter-crate-rel="${escapeHtml(name)}">Releases</button>
                  </div>
                </div>
              </div>
            `;
          })
          .join("")}
      </div>
    </div>

    <section class="grid-2">
      <!-- Git Status & Commits -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker">CONTROL DE VERSIONES</div>
            <h3 class="card-title">Working Tree & Commits Recientes</h3>
          </div>
          ${
            live?.git?.dirtyCount
              ? `<span class="pill pill-amber">${live.git.dirtyCount} pendientes</span>`
              : `<span class="pill pill-success">Working tree limpio</span>`
          }
        </div>
        ${
          live?.git?.changes?.length
            ? `
          <div style="margin-bottom:14px">
            <div style="font-size:11px;font-weight:700;color:var(--text-muted);margin-bottom:6px">ARCHIVOS MODIFICADOS / NUEVOS</div>
            <div class="git-list" style="max-height:180px">
              ${live.git.changes
                .map(
                  (ch) => `
                <div class="git-row" style="padding:5px 9px">
                  <span class="pill pill-mono ${ch.code === "??" ? "pill-teal" : "pill-amber"}">${escapeHtml(ch.code)}</span>
                  <span class="pill-mono" style="font-size:12px;color:var(--text-primary);word-break:break-all">${escapeHtml(
                    ch.file
                  )}</span>
                </div>
              `
                )
                .join("")}
            </div>
          </div>
        `
            : ""
        }
        <div style="font-size:11px;font-weight:700;color:var(--text-muted);margin-bottom:6px">ÚLTIMOS COMMITS</div>
        ${
          live?.git?.commits?.length
            ? `<div class="git-list" style="max-height:220px">
                ${live.git.commits
                  .slice(0, 12)
                  .map(
                    (c) => `
                  <div class="git-row">
                    <span class="git-hash">${escapeHtml(c.shortHash)}</span>
                    <div style="flex:1">
                      <div class="git-subject">${escapeHtml(c.subject)}</div>
                      <div class="git-meta">${escapeHtml(c.author)} • ${escapeHtml(c.date)}</div>
                    </div>
                  </div>
                `
                  )
                  .join("")}
              </div>`
            : `<div class="empty-state">Ejecuta Vox-DevHub.bat para leer Git en tiempo real.</div>`
        }
      </div>

      <!-- Auditoría de Disco C:\VoxRust -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-kicker amber">AISLAMIENTO DE DISCO • C:\\VoxRust</div>
            <h3 class="card-title">Auditoría Rust & Verificación de Fugas</h3>
          </div>
          <button type="button" class="btn btn-teal btn-sm" data-action="run-disk-audit" ${
            state.diskAuditing ? "disabled" : ""
          }>${state.diskAuditing ? "Escaneando..." : "🔍 Auditar disco"}</button>
        </div>

        ${
          audit
            ? `
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px">
            <span class="pill pill-amber">Total C:\\VoxRust: ${formatBytes(audit.totalRustBytes)}</span>
            <span class="pill ${audit.leakCount === 0 ? "pill-success" : "pill-danger"}">${
                audit.leakCount === 0 ? "✓ Sin fugas detectadas" : `⚠ ${audit.leakCount} fuga(s)`
              }</span>
          </div>
          <div style="overflow-x:auto">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Componente</th>
                  <th>Estado</th>
                  <th>Tamaño</th>
                </tr>
              </thead>
              <tbody>
                ${audit.entries
                  .map(
                    (e) => `
                  <tr>
                    <td>
                      <div style="font-weight:600;font-size:12.5px">${escapeHtml(e.name)}</div>
                      <div style="font-family:var(--font-mono);font-size:10.5px;color:var(--text-muted)">${escapeHtml(e.path)}</div>
                    </td>
                    <td><span class="pill ${
                      e.category === "Verificación Fugas"
                        ? e.exists && e.files > 0
                          ? "pill-danger"
                          : "pill-success"
                        : e.exists
                        ? "pill-teal"
                        : "pill-muted"
                    }">${
                      e.category === "Verificación Fugas"
                        ? e.exists && e.files > 0
                          ? "Fuga"
                          : "Limpio"
                        : e.exists
                        ? `${formatNumber(e.files)} arch.`
                        : "No existe"
                    }</span></td>
                    <td style="font-family:var(--font-mono);font-size:12px">${formatBytes(e.bytes)}</td>
                  </tr>
                `
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        `
            : `
          <div class="empty-state">
            <p style="margin:0 0 10px">Pulsa <strong>Auditar disco</strong> para medir exactamente cuánto ocupa <code>C:\\VoxRust\\target</code>, <code>cargo</code>, <code>rustup</code>, <code>.vox-data</code> y verificar cero fugas en <code>%USERPROFILE%</code>.</p>
            <button type="button" class="btn btn-secondary btn-sm" data-copy-cmd=".\\scripts\\disk-report.ps1">Copiar .\\scripts\\disk-report.ps1</button>
          </div>
        `
        }
      </div>
    </section>
  `;
}

// ============================================================================
// Modales (Release Editor, Task Editor, Milestone Editor, Export/Config)
// ============================================================================

function openModal({ title, subtitle = "", bodyHtml, footerHtml, onMount }) {
  document.getElementById("modalTitle").textContent = title;
  document.getElementById("modalSubtitle").textContent = subtitle;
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

  const renderEntriesRows = () =>
    draft.entries
      .map(
        (e, idx) => `
      <div class="editor-entry-row" data-entry-idx="${idx}">
        <select class="select" data-entry-field="category">
          ${Object.entries(ENTRY_CATEGORIES)
            .map(([k, v]) => `<option value="${k}" ${e.category === k ? "selected" : ""}>${v.label}</option>`)
            .join("")}
        </select>
        <select class="select" data-entry-field="crate">
          ${CRATE_CHOICES.map((c) => `<option value="${c}" ${e.crate === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
        <input type="text" class="input" data-entry-field="text" placeholder="Descripción clara del cambio..." value="${escapeHtml(
          e.text
        )}" />
        <input type="text" class="input" data-entry-field="ref" placeholder="Commit/PR" value="${escapeHtml(e.ref || "")}" />
        <button type="button" class="btn btn-danger btn-sm" data-remove-entry="${idx}" title="Quitar">✕</button>
      </div>
    `
      )
      .join("");

  const gitCommits = state.repoLive?.git?.commits || [];

  openModal({
    title: existing ? `Editar Versión v${existing.version}` : "Nueva Nota de Versión",
    subtitle: "Cada cambio se guarda en docs/dev-hub.json y se sincroniza con CHANGELOG.md",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Versión (SemVer)</label>
          <input type="text" class="input" id="relFormVersion" value="${escapeHtml(draft.version)}" placeholder="0.2.0" />
        </div>
        <div class="form-field">
          <label>Nombre clave / Codename</label>
          <input type="text" class="input" id="relFormCodename" value="${escapeHtml(draft.codename)}" placeholder="RTGI & 24 Biomes" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="select" id="relFormStatus">
            ${Object.entries(RELEASE_STATUS)
              .map(([k, v]) => `<option value="${k}" ${draft.status === k ? "selected" : ""}>${v.label}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Fecha</label>
          <input type="date" class="input" id="relFormDate" value="${escapeHtml(draft.date)}" />
        </div>
        <div class="form-field">
          <label>Hito asociado</label>
          <select class="select" id="relFormMilestone">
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
          <input type="text" class="input" id="relFormAuthor" value="${escapeHtml(draft.author || state.activeAuthor)}" />
        </div>
        <div class="form-field full">
          <label>Resumen ejecutivo</label>
          <textarea class="textarea" id="relFormSummary" rows="2" placeholder="¿Qué trae esta versión?">${escapeHtml(
            draft.summary
          )}</textarea>
        </div>
        <div class="form-field full">
          <label>Destacados (uno por línea)</label>
          <textarea class="textarea" id="relFormHighlights" rows="3" placeholder="GPU Brickmap + RTGI&#10;24 biomas en 5D">${escapeHtml(
            (draft.highlights || []).join("\n")
          )}</textarea>
        </div>
      </div>

      <div>
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;gap:8px;flex-wrap:wrap">
          <label style="font-size:12px;font-weight:700;color:var(--teal)">LISTA DE CAMBIOS</label>
          <div style="display:flex;gap:6px">
            ${
              gitCommits.length
                ? `<button type="button" class="btn btn-secondary btn-sm" id="btnToggleGitPicker">📥 Importar commits de Git</button>`
                : ""
            }
            <button type="button" class="btn btn-teal btn-sm" id="btnAddEntryRow">+ Añadir cambio</button>
          </div>
        </div>

        <div id="gitPickerBox" class="hidden" style="margin-bottom:10px;padding:10px;border:1px solid var(--border-subtle);border-radius:8px;background:rgba(9,13,20,0.75)">
          <div style="font-size:11px;color:var(--text-muted);margin-bottom:6px">Haz clic en un commit para añadirlo como cambio:</div>
          <div style="display:flex;flex-direction:column;gap:5px;max-height:140px;overflow-y:auto">
            ${gitCommits
              .slice(0, 10)
              .map(
                (c, i) => `
              <button type="button" class="cmd-item" style="padding:6px 8px" data-pick-commit="${i}">
                <span style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"><span class="git-hash">${escapeHtml(c.shortHash)}</span> ${escapeHtml(c.subject)}</span>
                <span style="font-size:11px;color:var(--teal);flex-shrink:0;white-space:nowrap;font-weight:600">+ Añadir</span>
              </button>
            `
              )
              .join("")}
          </div>
        </div>

        <div class="editor-entries-list" id="editorEntriesList">${renderEntriesRows()}</div>
      </div>
    `,
    footerHtml: `
      <label style="display:flex;align-items:center;gap:7px;font-size:12px;color:var(--text-secondary);cursor:pointer">
        <input type="checkbox" id="relSetActive" ${!existing || state.data.meta.activeVersion === draft.version ? "checked" : ""} />
        Marcar como versión activa del proyecto
      </label>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn btn-secondary" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary" id="saveReleaseBtn">${existing ? "Guardar Versión" : "Crear Versión"}</button>
      </div>
    `,
    onMount: () => {
      const container = document.getElementById("editorEntriesList");

      const syncEntriesFromDom = () => {
        const rows = container.querySelectorAll(".editor-entry-row");
        draft.entries = Array.from(rows).map((row, idx) => ({
          id: draft.entries[idx]?.id || uid("e"),
          category: row.querySelector('[data-entry-field="category"]').value,
          crate: row.querySelector('[data-entry-field="crate"]').value,
          text: row.querySelector('[data-entry-field="text"]').value,
          ref: row.querySelector('[data-entry-field="ref"]').value.trim(),
        }));
      };

      const redrawEntries = () => {
        container.innerHTML = renderEntriesRows();
        container.querySelectorAll("[data-remove-entry]").forEach((btn) => {
          btn.addEventListener("click", () => {
            syncEntriesFromDom();
            draft.entries.splice(Number(btn.dataset.removeEntry), 1);
            redrawEntries();
          });
        });
      };

      redrawEntries();

      document.getElementById("btnAddEntryRow").addEventListener("click", () => {
        syncEntriesFromDom();
        draft.entries.push({ id: uid("e"), category: "added", crate: "vox-render", text: "", ref: "" });
        redrawEntries();
      });

      const pickerToggle = document.getElementById("btnToggleGitPicker");
      if (pickerToggle) {
        pickerToggle.addEventListener("click", () => {
          document.getElementById("gitPickerBox").classList.toggle("hidden");
        });
        document.querySelectorAll("[data-pick-commit]").forEach((btn) => {
          btn.addEventListener("click", () => {
            syncEntriesFromDom();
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
            redrawEntries();
            showToast(`Commit ${c.shortHash} añadido a la lista`);
          });
        });
      }

      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      document.getElementById("saveReleaseBtn").addEventListener("click", () => {
        syncEntriesFromDom();
        const version = document.getElementById("relFormVersion").value.trim().replace(/^v/i, "");
        if (!version) {
          showToast("Escribe un número de versión (ej. 0.2.0)", "warn");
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
          const idx = state.data.releases.findIndex((r) => r.id === existing.id);
          if (idx !== -1) state.data.releases[idx] = saved;
        } else {
          state.data.releases.unshift(saved);
        }

        if (document.getElementById("relSetActive").checked) {
          state.data.meta.activeVersion = saved.version;
        }

        closeModal();
        renderAll();
        persistData(`Versión v${saved.version} guardada`);
      });
    },
  });
}

function suggestNextVersion() {
  const first = state.data.releases?.[0]?.version || "0.1.0";
  const m = first.match(/^(\d+)\.(\d+)\.(\d+)/);
  if (!m) return "0.2.0";
  return `${m[1]}.${Number(m[2]) + 1}.0`;
}

function openTaskModal(taskId = null, defaultStatus = "backlog") {
  const existing = taskId ? state.data.tasks.find((t) => t.id === taskId) : null;
  const task = existing
    ? structuredClone(existing)
    : {
        id: nextTaskId(),
        title: "",
        description: "",
        status: defaultStatus,
        type: "feature",
        priority: "medium",
        crate: "vox-render",
        milestoneId: state.data.meta.activeMilestoneId || "hito-2",
        releaseVersion: state.data.meta.activeVersion || "",
        assignee: state.activeAuthor,
        createdAt: todayIso(),
      };

  openModal({
    title: existing ? `Editar ${existing.id}` : `Nueva Tarea / Bug (${task.id})`,
    subtitle: "Vincula tareas con crates, hitos del roadmap y versiones objetivo",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field full">
          <label>Título</label>
          <input type="text" class="input" id="taskTitle" value="${escapeHtml(task.title)}" placeholder="Ej. Optimizar DDA shadow march en cuevas" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="select" id="taskStatus">
            ${TASK_COLUMNS.map((c) => `<option value="${c.id}" ${task.status === c.id ? "selected" : ""}>${c.label}</option>`).join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Tipo</label>
          <select class="select" id="taskType">
            ${Object.entries(TASK_TYPES)
              .map(([k, v]) => `<option value="${k}" ${task.type === k ? "selected" : ""}>${v.label}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Prioridad</label>
          <select class="select" id="taskPriority">
            ${Object.entries(TASK_PRIORITIES)
              .map(([k, v]) => `<option value="${k}" ${task.priority === k ? "selected" : ""}>${v.label}</option>`)
              .join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Crate / Módulo</label>
          <select class="select" id="taskCrate">
            ${CRATE_CHOICES.map((c) => `<option value="${c}" ${task.crate === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </div>
        <div class="form-field">
          <label>Hito</label>
          <select class="select" id="taskMilestone">
            <option value="">Sin hito</option>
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
          <label>Versión objetivo (opcional)</label>
          <input type="text" class="input" id="taskRelease" value="${escapeHtml(task.releaseVersion || "")}" placeholder="0.2.0-dev" />
        </div>
        <div class="form-field full">
          <label>Responsable</label>
          <input type="text" class="input" id="taskAssignee" value="${escapeHtml(task.assignee || state.activeAuthor)}" />
        </div>
        <div class="form-field full">
          <label>Notas técnicas / criterios de aceptación</label>
          <textarea class="textarea" id="taskDesc" rows="4">${escapeHtml(task.description || "")}</textarea>
        </div>
      </div>
    `,
    footerHtml: `
      <div>
        ${
          existing
            ? `<button type="button" class="btn btn-danger btn-sm" id="deleteTaskBtn">Eliminar ${escapeHtml(existing.id)}</button>`
            : ""
        }
      </div>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn btn-secondary" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary" id="saveTaskBtn">${existing ? "Guardar" : "Crear Tarea"}</button>
      </div>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      if (existing) {
        document.getElementById("deleteTaskBtn").addEventListener("click", () => {
          state.data.tasks = state.data.tasks.filter((t) => t.id !== existing.id);
          closeModal();
          renderAll();
          persistData(`Tarea ${existing.id} eliminada`);
        });
      }
      document.getElementById("saveTaskBtn").addEventListener("click", () => {
        const title = document.getElementById("taskTitle").value.trim();
        if (!title) {
          showToast("Escribe un título para la tarea", "warn");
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
          releaseVersion: document.getElementById("taskRelease").value.trim().replace(/^v/i, ""),
          assignee: document.getElementById("taskAssignee").value.trim() || state.activeAuthor,
          description: document.getElementById("taskDesc").value.trim(),
        };
        if (existing) {
          const idx = state.data.tasks.findIndex((t) => t.id === existing.id);
          if (idx !== -1) state.data.tasks[idx] = saved;
        } else {
          state.data.tasks.unshift(saved);
        }
        closeModal();
        renderAll();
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
    title: existing ? `Editar ${existing.code}` : "Nuevo Hito del Roadmap",
    subtitle: "Organiza las metas grandes de Vox",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Código</label>
          <input type="text" class="input" id="msCode" value="${escapeHtml(ms.code)}" placeholder="Hito 6" />
        </div>
        <div class="form-field">
          <label>Versión objetivo</label>
          <input type="text" class="input" id="msVersion" value="${escapeHtml(ms.targetVersion || "")}" placeholder="0.6.0" />
        </div>
        <div class="form-field full">
          <label>Título</label>
          <input type="text" class="input" id="msTitle" value="${escapeHtml(ms.title)}" />
        </div>
        <div class="form-field">
          <label>Estado</label>
          <select class="select" id="msStatus">
            <option value="planned" ${ms.status === "planned" ? "selected" : ""}>Planeado</option>
            <option value="in_progress" ${ms.status === "in_progress" ? "selected" : ""}>En Progreso</option>
            <option value="done" ${ms.status === "done" ? "selected" : ""}>Completado</option>
          </select>
        </div>
        <div class="form-field full">
          <label>Descripción</label>
          <textarea class="textarea" id="msDesc" rows="3">${escapeHtml(ms.description || "")}</textarea>
        </div>
      </div>
    `,
    footerHtml: `
      <div>
        ${
          existing
            ? `<button type="button" class="btn btn-danger btn-sm" id="delMsBtn">Eliminar</button>`
            : ""
        }
      </div>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn btn-secondary" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary" id="saveMsBtn">Guardar Hito</button>
      </div>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      if (existing) {
        document.getElementById("delMsBtn").addEventListener("click", () => {
          state.data.milestones = state.data.milestones.filter((m) => m.id !== existing.id);
          closeModal();
          renderAll();
          persistData(`${existing.code} eliminado`);
        });
      }
      document.getElementById("saveMsBtn").addEventListener("click", () => {
        const title = document.getElementById("msTitle").value.trim();
        if (!title) {
          showToast("El hito necesita un título", "warn");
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
          const idx = state.data.milestones.findIndex((m) => m.id === existing.id);
          if (idx !== -1) state.data.milestones[idx] = saved;
        } else {
          state.data.milestones.push(saved);
        }
        closeModal();
        renderAll();
        persistData(`${saved.code} guardado`);
      });
    },
  });
}

function createNewNote() {
  const note = {
    id: uid("note"),
    title: `Devlog — ${todayIso()}`,
    category: "devlog",
    pinned: false,
    author: state.activeAuthor,
    updatedAt: todayIso(),
    tags: ["vox"],
    content: "## Resumen\n\n- \n\n## Siguientes pasos\n\n- [ ] \n",
  };
  state.data.notes.unshift(note);
  state.view = "notes";
  state.selectedNoteId = note.id;
  state.noteEditing = true;
  renderAll();
  persistData("Nueva nota creada");
}

function openSettingsModal() {
  const { meta } = state.data;
  openModal({
    title: "Configuración del Proyecto & Equipo",
    subtitle: "Personaliza la cabecera de Vox Dev Hub y la lista de desarrolladores",
    bodyHtml: `
      <div class="form-grid">
        <div class="form-field">
          <label>Nombre del Motor / Proyecto</label>
          <input type="text" class="input" id="cfgEngine" value="${escapeHtml(meta.engineLabel || "Vox Engine v2")}" />
        </div>
        <div class="form-field">
          <label>Versión Activa</label>
          <input type="text" class="input" id="cfgVersion" value="${escapeHtml(meta.activeVersion || "0.2.0-dev")}" />
        </div>
        <div class="form-field full">
          <label>Hardware / Target Principal</label>
          <input type="text" class="input" id="cfgHw" value="${escapeHtml(meta.targetHardware || "")}" />
        </div>
        <div class="form-field full">
          <label>Descripción / Tagline</label>
          <input type="text" class="input" id="cfgTagline" value="${escapeHtml(meta.tagline || "")}" />
        </div>
        <div class="form-field full">
          <label>Desarrolladores del equipo (separados por coma)</label>
          <input type="text" class="input" id="cfgAuthors" value="${escapeHtml((meta.authors || []).join(", "))}" />
        </div>
      </div>
    `,
    footerHtml: `
      <span></span>
      <div style="display:flex;gap:8px">
        <button type="button" class="btn btn-secondary" id="modalCancelBtn">Cancelar</button>
        <button type="button" class="btn btn-primary" id="saveCfgBtn">Guardar</button>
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
          targetHardware: document.getElementById("cfgHw").value.trim(),
          tagline: document.getElementById("cfgTagline").value.trim(),
          authors: authors.length ? authors : ["Jair"],
        };
        if (!state.data.meta.authors.includes(state.activeAuthor)) {
          state.activeAuthor = state.data.meta.authors[0];
        }
        closeModal();
        renderAll();
        persistData("Configuración guardada");
      });
    },
  });
}

function openExportModal() {
  openModal({
    title: "Exportar, Importar y Respaldos",
    subtitle: "Tus datos viven en docs/dev-hub.json (listo para Git) y pueden exportarse a Markdown",
    bodyHtml: `
      <div style="display:flex;flex-direction:column;gap:12px">
        <div class="card" style="padding:14px">
          <div style="font-weight:600;margin-bottom:6px">Exportar documentación y respaldo</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button type="button" class="btn btn-primary btn-sm" id="expSyncChangelog">📄 Escribir CHANGELOG.md en repo</button>
            <button type="button" class="btn btn-teal btn-sm" id="expDownloadMd">⬇ Descargar CHANGELOG.md</button>
            <button type="button" class="btn btn-secondary btn-sm" id="expDownloadJson">⬇ Descargar dev-hub.json</button>
          </div>
        </div>

        <div class="card" style="padding:14px">
          <div style="font-weight:600;margin-bottom:6px">Importar respaldo JSON</div>
          <p style="margin:0 0 8px;font-size:12.5px;color:var(--text-secondary)">Carga un archivo <code>dev-hub.json</code> previamente exportado para restaurar versiones, tablero y notas.</p>
          <input type="file" id="impJsonFile" accept="application/json,.json" class="input" style="width:100%" />
        </div>

        <div class="card" style="padding:14px;border-color:rgba(244,92,108,0.4)">
          <div style="font-weight:600;margin-bottom:6px;color:var(--danger)">Restablecer datos iniciales de Vox</div>
          <p style="margin:0 0 8px;font-size:12.5px;color:var(--text-secondary)">Vuelve a cargar la plantilla base con el estado inicial de Vox Engine v2.</p>
          <button type="button" class="btn btn-danger btn-sm" id="expResetSeed">Restablecer plantilla base</button>
        </div>
      </div>
    `,
    footerHtml: `
      <span style="font-size:11.5px;color:var(--text-muted)">Modo actual: ${
        state.serverOnline ? "Git Sync Local (docs/dev-hub.json)" : "Estático (localStorage)"
      }</span>
      <button type="button" class="btn btn-secondary" id="modalCancelBtn">Cerrar</button>
    `,
    onMount: () => {
      document.getElementById("modalCancelBtn").addEventListener("click", closeModal);
      document.getElementById("expSyncChangelog").addEventListener("click", syncChangelogToRepo);
      document.getElementById("expDownloadMd").addEventListener("click", () => {
        downloadFile("CHANGELOG.md", allReleasesToChangelog(state.data.releases), "text/markdown;charset=utf-8");
        showToast("CHANGELOG.md descargado");
      });
      document.getElementById("expDownloadJson").addEventListener("click", () => {
        downloadFile("dev-hub.json", JSON.stringify(state.data, null, 2), "application/json;charset=utf-8");
        showToast("dev-hub.json descargado");
      });
      document.getElementById("impJsonFile").addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        try {
          const parsed = JSON.parse(await file.text());
          if (!parsed || !Array.isArray(parsed.releases)) throw new Error("JSON sin lista de versiones");
          state.data = parsed;
          closeModal();
          renderAll();
          persistData("Datos importados correctamente");
        } catch (err) {
          showToast(`Archivo inválido: ${err.message}`, "error");
        }
      });
      document.getElementById("expResetSeed").addEventListener("click", () => {
        if (!confirm("¿Seguro que deseas restablecer todos los datos al seed inicial?")) return;
        state.data = structuredClone(SEED_DATA);
        closeModal();
        renderAll();
        persistData("Datos restablecidos al estado inicial");
      });
    },
  });
}

// ============================================================================
// Command Palette (Ctrl + K)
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
    { kind: "Acción", label: "+ Nueva Nota de Versión", run: () => openReleaseModal() },
    { kind: "Acción", label: "+ Nueva Tarea o Bug", run: () => openTaskModal() },
    { kind: "Acción", label: "+ Nueva Nota / Devlog", run: () => createNewNote() },
    { kind: "Acción", label: "📄 Sincronizar CHANGELOG.md", run: () => syncChangelogToRepo() },
    ...(state.data.releases || []).map((r) => ({
      kind: "Versión",
      label: `v${r.version} — ${r.codename || "Sin codename"}`,
      run: () => {
        state.view = "releases";
        state.relSearch = r.version;
        renderAll();
      },
    })),
    ...(state.data.tasks || []).map((t) => ({
      kind: t.type === "bug" ? "Bug" : "Tarea",
      label: `${t.id} • ${t.title}`,
      run: () => openTaskModal(t.id),
    })),
    ...(state.data.notes || []).map((n) => ({
      kind: "Nota",
      label: n.title,
      run: () => {
        state.view = "notes";
        state.selectedNoteId = n.id;
        state.noteEditing = false;
        renderAll();
      },
    })),
    ...CRATE_CHOICES.filter((c) => c !== "workspace").map((c) => ({
      kind: "Crate",
      label: c,
      run: () => {
        state.view = "crates";
        renderAll();
      },
    })),
  ].filter((it) => !q || `${it.kind} ${it.label}`.toLowerCase().includes(q));

  const box = document.getElementById("cmdResults");
  box.innerHTML = items.length
    ? items
        .slice(0, 14)
        .map(
          (it, idx) => `
      <button type="button" class="cmd-item" data-cmd-idx="${idx}">
        <span>${escapeHtml(it.label)}</span>
        <span class="pill pill-muted">${escapeHtml(it.kind)}</span>
      </button>
    `
        )
        .join("")
    : `<div class="empty-state" style="padding:18px">Sin resultados para "${escapeHtml(query)}"</div>`;

  box.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      closeCmdPalette();
      items[Number(btn.dataset.cmdIdx)].run();
    });
  });
}

// ============================================================================
// Event Binding
// ============================================================================

function bindViewEvents() {
  const root = document.getElementById("mainContent");

  // Generic data-action buttons
  root.querySelectorAll("[data-action]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const action = el.dataset.action;
      const id = el.dataset.id;

      if (action === "go-view") {
        state.view = el.dataset.target;
        renderAll();
      } else if (action === "new-release") {
        openReleaseModal();
      } else if (action === "edit-release") {
        openReleaseModal(id);
      } else if (action === "delete-release") {
        const rel = state.data.releases.find((r) => r.id === id);
        if (rel && confirm(`¿Eliminar la versión v${rel.version}?`)) {
          state.data.releases = state.data.releases.filter((r) => r.id !== id);
          renderAll();
          persistData(`Versión v${rel.version} eliminada`);
        }
      } else if (action === "publish-release") {
        const rel = state.data.releases.find((r) => r.id === id);
        if (rel) {
          rel.status = "released";
          rel.date = todayIso();
          state.data.meta.activeVersion = rel.version;
          renderAll();
          persistData(`Versión v${rel.version} marcada como Publicada`);
        }
      } else if (action === "copy-release-md") {
        const rel = state.data.releases.find((r) => r.id === id);
        if (rel) copyText(releaseToMarkdown(rel), `Markdown de v${rel.version} copiado`);
      } else if (action === "copy-release-discord") {
        const rel = state.data.releases.find((r) => r.id === id);
        if (rel) copyText(releaseToDiscordPost(rel), `Post de Discord para v${rel.version} copiado`);
      } else if (action === "copy-all-changelog") {
        copyText(allReleasesToChangelog(state.data.releases), "CHANGELOG completo copiado");
      } else if (action === "new-task") {
        openTaskModal(null, el.dataset.status || "backlog");
      } else if (action === "edit-task") {
        openTaskModal(id);
      } else if (action === "new-milestone") {
        openMilestoneModal();
      } else if (action === "edit-milestone") {
        openMilestoneModal(id);
      } else if (action === "new-note") {
        createNewNote();
      } else if (action === "start-edit-note") {
        state.noteEditing = true;
        renderMain();
      } else if (action === "cancel-edit-note") {
        state.noteEditing = false;
        renderMain();
      } else if (action === "toggle-pin-note") {
        const note = state.data.notes.find((n) => n.id === id);
        if (note) {
          note.pinned = !note.pinned;
          renderMain();
          persistData(note.pinned ? "Nota fijada" : "Nota desfijada");
        }
      } else if (action === "delete-note") {
        const note = state.data.notes.find((n) => n.id === id);
        if (note && confirm(`¿Eliminar la nota "${note.title}"?`)) {
          state.data.notes = state.data.notes.filter((n) => n.id !== id);
          state.selectedNoteId = state.data.notes[0]?.id || null;
          state.noteEditing = false;
          renderAll();
          persistData("Nota eliminada");
        }
      } else if (action === "refresh-repo") {
        fetchRepoLive(false);
      } else if (action === "run-disk-audit") {
        runDiskAudit();
      }
    });
  });

  // Releases filters
  const relSearch = document.getElementById("relSearchInput");
  if (relSearch) {
    relSearch.addEventListener("input", (e) => {
      state.relSearch = e.target.value;
      const pos = e.target.selectionStart;
      renderMain();
      const inp = document.getElementById("relSearchInput");
      inp?.focus();
      inp?.setSelectionRange(pos, pos);
    });
    document.getElementById("relStatusFilter")?.addEventListener("change", (e) => {
      state.relStatus = e.target.value;
      renderMain();
    });
    document.getElementById("relCategoryFilter")?.addEventListener("change", (e) => {
      state.relCategory = e.target.value;
      renderMain();
    });
    document.getElementById("relCrateFilter")?.addEventListener("change", (e) => {
      state.relCrate = e.target.value;
      renderMain();
    });
  }

  // Board filters, view toggle & Drag-and-Drop
  const boardSearch = document.getElementById("boardSearchInput");
  if (boardSearch) {
    boardSearch.addEventListener("input", (e) => {
      state.boardSearch = e.target.value;
      const pos = e.target.selectionStart;
      renderMain();
      const inp = document.getElementById("boardSearchInput");
      inp?.focus();
      inp?.setSelectionRange(pos, pos);
    });
    document.getElementById("boardTypeFilter")?.addEventListener("change", (e) => {
      state.boardType = e.target.value;
      renderMain();
    });
    document.getElementById("boardPriorityFilter")?.addEventListener("change", (e) => {
      state.boardPriority = e.target.value;
      renderMain();
    });
    document.getElementById("boardCrateFilter")?.addEventListener("change", (e) => {
      state.boardCrate = e.target.value;
      renderMain();
    });
    root.querySelectorAll("[data-board-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.boardView = btn.dataset.boardMode;
        renderMain();
      });
    });
    root.querySelectorAll("[data-move-task]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        moveTask(btn.dataset.moveTask, btn.dataset.moveTo);
      });
    });
    root.querySelectorAll(".task-card[draggable]").forEach((card) => {
      card.addEventListener("dragstart", () => {
        state.dragTaskId = card.dataset.taskId;
        card.classList.add("dragging");
      });
      card.addEventListener("dragend", () => {
        state.dragTaskId = null;
        card.classList.remove("dragging");
      });
    });
    root.querySelectorAll("[data-drop-col]").forEach((col) => {
      col.addEventListener("dragover", (e) => {
        e.preventDefault();
        col.classList.add("drag-over");
      });
      col.addEventListener("dragleave", () => col.classList.remove("drag-over"));
      col.addEventListener("drop", (e) => {
        e.preventDefault();
        col.classList.remove("drag-over");
        if (state.dragTaskId) moveTask(state.dragTaskId, col.dataset.dropCol);
      });
    });
  }

  // Roadmap checkboxes & inline deliverables
  root.querySelectorAll("[data-toggle-deliverable]").forEach((cb) => {
    cb.addEventListener("change", () => {
      const m = state.data.milestones.find((x) => x.id === cb.dataset.toggleDeliverable);
      const d = m?.deliverables.find((x) => x.id === cb.dataset.delivId);
      if (d) {
        d.done = cb.checked;
        const pct = milestoneProgress(m);
        if (pct === 100) m.status = "done";
        else if (pct > 0 && m.status === "planned") m.status = "in_progress";
        renderAll();
        persistData();
      }
    });
  });

  root.querySelectorAll("[data-del-deliverable]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const m = state.data.milestones.find((x) => x.id === btn.dataset.delDeliverable);
      if (m) {
        m.deliverables = m.deliverables.filter((x) => x.id !== btn.dataset.delivId);
        renderAll();
        persistData("Entregable eliminado");
      }
    });
  });

  root.querySelectorAll("[data-add-deliverable-form]").forEach((form) => {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const input = form.querySelector('input[name="text"]');
      const text = input.value.trim();
      if (!text) return;
      const m = state.data.milestones.find((x) => x.id === form.dataset.addDeliverableForm);
      if (m) {
        m.deliverables.push({ id: uid("d"), text, done: false });
        if (m.status === "done") m.status = "in_progress";
        renderAll();
        persistData("Entregable añadido");
      }
    });
  });

  // Notes events
  const noteSearch = document.getElementById("noteSearchInput");
  if (noteSearch) {
    noteSearch.addEventListener("input", (e) => {
      state.noteSearch = e.target.value;
      const pos = e.target.selectionStart;
      renderMain();
      const inp = document.getElementById("noteSearchInput");
      inp?.focus();
      inp?.setSelectionRange(pos, pos);
    });
  }
  root.querySelectorAll("[data-note-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.noteFilter = btn.dataset.noteCat;
      state.noteEditing = false;
      renderMain();
    });
  });
  root.querySelectorAll("[data-select-note]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedNoteId = btn.dataset.selectNote;
      state.noteEditing = false;
      renderMain();
    });
  });
  const inlineNoteForm = document.getElementById("inlineNoteForm");
  if (inlineNoteForm) {
    inlineNoteForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const note = state.data.notes.find((n) => n.id === state.selectedNoteId);
      if (!note) return;
      const fd = new FormData(inlineNoteForm);
      note.title = String(fd.get("title") || "").trim() || "Sin título";
      note.category = String(fd.get("category") || "devlog");
      note.tags = String(fd.get("tags") || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      note.content = String(fd.get("content") || "");
      note.updatedAt = todayIso();
      note.author = state.activeAuthor;
      state.noteEditing = false;
      renderAll();
      persistData("Nota guardada");
    });
  }

  // Copy buttons in Markdown code blocks & commands
  root.querySelectorAll("[data-copy-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyText(decodeURIComponent(btn.dataset.copyCode), "Código copiado");
    });
  });
  root.querySelectorAll("[data-copy-cmd]").forEach((btn) => {
    btn.addEventListener("click", () => {
      copyText(btn.dataset.copyCmd, "Comando copiado");
    });
  });

  // Crates metadata updates & quick links
  root.querySelectorAll("[data-crate-status]").forEach((sel) => {
    sel.addEventListener("change", () => {
      const name = sel.dataset.crateStatus;
      state.data.crateMeta[name] = {
        ...(state.data.crateMeta[name] || { owner: state.activeAuthor, role: "" }),
        status: sel.value,
      };
      persistData(`Estado de ${name} actualizado`);
    });
  });
  root.querySelectorAll("[data-filter-crate-board]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.boardCrate = btn.dataset.filterCrateBoard;
      state.view = "board";
      renderAll();
    });
  });
  root.querySelectorAll("[data-filter-crate-rel]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.relCrate = btn.dataset.filterCrateRel;
      state.view = "releases";
      renderAll();
    });
  });
}

function moveTask(taskId, targetCol) {
  const t = state.data.tasks.find((x) => x.id === taskId);
  if (!t || t.status === targetCol) return;
  t.status = targetCol;
  renderAll();
  const label = TASK_COLUMNS.find((c) => c.id === targetCol)?.label || targetCol;
  persistData(`${t.id} movida a ${label}`);
}

// ============================================================================
// Global Shell Listeners
// ============================================================================

document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.view = btn.dataset.view;
    state.noteEditing = false;
    document.getElementById("sidebar").classList.remove("open");
    window.scrollTo({ top: 0, behavior: "instant" });
    renderAll();
  });
});

document.getElementById("activeAuthorSelect").addEventListener("change", (e) => {
  state.activeAuthor = e.target.value;
  state.data.meta.defaultAuthor = state.activeAuthor;
  persistData(`Dev activo: ${state.activeAuthor}`);
});

document.getElementById("topNewReleaseBtn").addEventListener("click", () => openReleaseModal());
document.getElementById("topNewTaskBtn").addEventListener("click", () => openTaskModal());
document.getElementById("topSyncChangelogBtn").addEventListener("click", syncChangelogToRepo);
document.getElementById("openSettingsBtn").addEventListener("click", openSettingsModal);
document.getElementById("btnExportModal").addEventListener("click", openExportModal);
document.getElementById("btnRefreshRepo").addEventListener("click", () => fetchRepoLive(false));
document.getElementById("modalCloseBtn").addEventListener("click", closeModal);
document.getElementById("modalBackdrop").addEventListener("click", (e) => {
  if (e.target.id === "modalBackdrop") closeModal();
});

document.getElementById("openCmdBtn").addEventListener("click", openCmdPalette);
document.getElementById("cmdBackdrop").addEventListener("click", (e) => {
  if (e.target.id === "cmdBackdrop") closeCmdPalette();
});
document.getElementById("cmdInput").addEventListener("input", (e) => renderCmdResults(e.target.value));

document.getElementById("openSidebarBtn").addEventListener("click", () => {
  document.getElementById("sidebar").classList.add("open");
});
document.getElementById("closeSidebarBtn").addEventListener("click", () => {
  document.getElementById("sidebar").classList.remove("open");
});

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
