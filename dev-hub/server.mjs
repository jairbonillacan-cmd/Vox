#!/usr/bin/env node
/**
 * Vox Dev Hub — Servidor local cero-dependencias (Node.js puro, 0 node_modules).
 *
 * Funcionalidades:
 * - Sirve la interfaz web de `dev-hub/` en http://127.0.0.1:4321
 * - Persiste cambios directamente en `docs/dev-hub.json` (versionable en Git)
 * - Exporta y sincroniza `CHANGELOG.md` en la raíz del repositorio
 * - Telemetría en vivo del workspace Cargo (14 crates, LOC, shaders WGSL) y Git
 * - Auditoría bajo demanda de almacenamiento aislado `C:\VoxRust\` y `.vox-data`
 */

import http from "node:http";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const DATA_PATH = path.join(REPO_ROOT, "docs", "dev-hub.json");
const CHANGELOG_PATH = path.join(REPO_ROOT, "CHANGELOG.md");
const RUST_ROOT = process.env.VOX_RUST_ROOT || "C:\\VoxRust";

const args = process.argv.slice(2);
const portArgIdx = args.indexOf("--port");
const PORT = Number(
  (portArgIdx !== -1 && args[portArgIdx + 1]) || process.env.VOX_DEVHUB_PORT || 4321
);
const HOST = "127.0.0.1";
const STARTED_AT = Date.now();

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".md": "text/markdown; charset=utf-8",
};

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload, null, 2);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  res.end(body);
}

function readRequestBody(req, maxBytes = 4 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error("Payload too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function runGit(gitArgs) {
  return new Promise((resolve) => {
    execFile(
      "git",
      gitArgs,
      { cwd: REPO_ROOT, windowsHide: true, maxBuffer: 4 * 1024 * 1024 },
      (err, stdout) => {
        if (err) {
          resolve({ ok: false, stdout: "", error: err.message });
        } else {
          resolve({ ok: true, stdout: stdout.replace(/\r\n/g, "\n") });
        }
      }
    );
  });
}

async function parseWorkspaceMembers() {
  try {
    const cargoRaw = await fsp.readFile(path.join(REPO_ROOT, "Cargo.toml"), "utf8");
    const versionMatch = cargoRaw.match(/\[workspace\.package\][\s\S]*?version\s*=\s*"([^"]+)"/);
    const editionMatch = cargoRaw.match(/\[workspace\.package\][\s\S]*?edition\s*=\s*"([^"]+)"/);
    const membersMatch = cargoRaw.match(/members\s*=\s*\[([\s\S]*?)\]/);
    const members = [];
    if (membersMatch) {
      for (const m of membersMatch[1].matchAll(/"([^"]+)"/g)) {
        members.push(m[1]);
      }
    }
    return {
      workspaceVersion: versionMatch ? versionMatch[1] : "0.1.0",
      edition: editionMatch ? editionMatch[1] : "2024",
      members,
    };
  } catch {
    return { workspaceVersion: "0.1.0", edition: "2024", members: [] };
  }
}

async function scanCrateDir(relPath) {
  const fullPath = path.join(REPO_ROOT, relPath);
  const name = path.basename(relPath);
  const kind = relPath.startsWith("apps/") ? "app" : "crate";
  let files = 0;
  let rustFiles = 0;
  let shaderFiles = 0;
  let lines = 0;
  let latestMtimeMs = 0;
  const shaders = [];
  const modules = [];

  async function walk(dir) {
    let entries;
    try {
      entries = await fsp.readdir(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      if (entry.name === "target" || entry.name.startsWith(".")) continue;
      const p = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(p);
      } else if (entry.isFile()) {
        const ext = path.extname(entry.name).toLowerCase();
        if (ext === ".rs" || ext === ".wgsl") {
          files += 1;
          if (ext === ".rs") {
            rustFiles += 1;
            modules.push(entry.name);
          } else {
            shaderFiles += 1;
            shaders.push(entry.name);
          }
          try {
            const [content, stat] = await Promise.all([fsp.readFile(p, "utf8"), fsp.stat(p)]);
            if (stat.mtimeMs > latestMtimeMs) latestMtimeMs = stat.mtimeMs;
            lines += content.length === 0 ? 0 : content.split(/\r?\n/).length;
          } catch {
            // ignore unreadable file
          }
        }
      }
    }
  }

  await walk(fullPath);

  return {
    name,
    path: relPath,
    kind,
    files,
    rustFiles,
    shaderFiles,
    shaders: shaders.sort(),
    modules: modules.sort(),
    lines,
    lastModified: latestMtimeMs ? new Date(latestMtimeMs).toISOString() : null,
  };
}

async function collectRepoLive() {
  const [ws, branchRes, statusRes, logRes] = await Promise.all([
    parseWorkspaceMembers(),
    runGit(["branch", "--show-current"]),
    runGit(["status", "--short"]),
    runGit(["log", "-n", "25", "--pretty=format:%H%x1f%h%x1f%an%x1f%ad%x1f%s", "--date=short"]),
  ]);

  const crates = await Promise.all(ws.members.map((m) => scanCrateDir(m)));
  crates.sort((a, b) => b.lines - a.lines);

  const statusLines = statusRes.ok
    ? statusRes.stdout
        .split("\n")
        .filter((l) => l.trim().length > 0)
        .map((line) => ({
          code: line.slice(0, 2).trim() || "M",
          file: line.slice(3).trim(),
        }))
    : [];

  const commits = logRes.ok
    ? logRes.stdout
        .split("\n")
        .filter(Boolean)
        .map((line) => {
          const [hash, shortHash, author, date, subject] = line.split("\x1f");
          return { hash, shortHash, author, date, subject };
        })
    : [];

  const totals = crates.reduce(
    (acc, c) => {
      acc.crates += 1;
      acc.files += c.files;
      acc.rustFiles += c.rustFiles;
      acc.shaderFiles += c.shaderFiles;
      acc.lines += c.lines;
      return acc;
    },
    { crates: 0, files: 0, rustFiles: 0, shaderFiles: 0, lines: 0 }
  );

  return {
    repoRoot: REPO_ROOT,
    workspaceVersion: ws.workspaceVersion,
    edition: ws.edition,
    totals,
    crates,
    git: {
      available: branchRes.ok || commits.length > 0,
      branch: branchRes.ok ? branchRes.stdout.trim() || "HEAD" : "desconocida",
      dirtyCount: statusLines.length,
      changes: statusLines.slice(0, 80),
      commits,
    },
    scannedAt: new Date().toISOString(),
  };
}

async function measureDir(targetPath, skipNames = new Set()) {
  let exists = false;
  try {
    await fsp.access(targetPath);
    exists = true;
  } catch {
    return { exists: false, bytes: 0, files: 0 };
  }
  if (!exists) return { exists: false, bytes: 0, files: 0 };

  let bytes = 0;
  let files = 0;
  const stack = [targetPath];

  while (stack.length > 0) {
    const current = stack.pop();
    let entries;
    try {
      entries = await fsp.readdir(current, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (skipNames.has(entry.name)) continue;
      const full = path.join(current, entry.name);
      if (entry.isSymbolicLink()) continue;
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.isFile()) {
        files += 1;
        try {
          const st = await fsp.stat(full);
          bytes += st.size;
        } catch {
          // ignore
        }
      }
    }
  }

  return { exists: true, bytes, files };
}

async function collectDiskAudit() {
  const home = os.homedir();
  const localAppData = process.env.LOCALAPPDATA || path.join(home, "AppData", "Local");
  const specs = [
    { name: "Compilaciones (CARGO_TARGET_DIR)", path: path.join(RUST_ROOT, "target"), category: "Rust Aislado" },
    { name: "Caché Crates (CARGO_HOME)", path: path.join(RUST_ROOT, "cargo"), category: "Rust Aislado" },
    { name: "Compilador (RUSTUP_HOME)", path: path.join(RUST_ROOT, "rustup"), category: "Rust Aislado" },
    { name: "Linker/Clang Portable (llvm-mingw)", path: path.join(RUST_ROOT, "llvm-mingw"), category: "Rust Aislado" },
    { name: "Datos juego portable (.vox-data)", path: path.join(REPO_ROOT, ".vox-data"), category: "Proyecto Vox" },
    { name: "Código fuente y assets (Vox)", path: REPO_ROOT, category: "Proyecto Vox", skip: new Set([".git", ".vox-data", "target"]) },
    { name: "Fuga %USERPROFILE%\\.cargo", path: path.join(home, ".cargo"), category: "Verificación Fugas" },
    { name: "Fuga %USERPROFILE%\\.rustup", path: path.join(home, ".rustup"), category: "Verificación Fugas" },
    { name: "Fuga target local (Vox\\target)", path: path.join(REPO_ROOT, "target"), category: "Verificación Fugas" },
    { name: "AMD Vulkan Shader Cache", path: path.join(localAppData, "AMD", "VkCache"), category: "Driver GPU" },
  ];

  const entries = await Promise.all(
    specs.map(async (s) => {
      const stats = await measureDir(s.path, s.skip || new Set());
      return {
        name: s.name,
        path: s.path,
        category: s.category,
        ...stats,
      };
    })
  );

  const totalRustBytes = entries
    .filter((e) => e.category === "Rust Aislado")
    .reduce((sum, e) => sum + e.bytes, 0);
  const leakCount = entries.filter((e) => e.category === "Verificación Fugas" && e.exists && e.files > 0).length;

  return {
    rustRoot: RUST_ROOT,
    totalRustBytes,
    leakCount,
    entries,
    auditedAt: new Date().toISOString(),
  };
}

function renderChangelogMarkdown(data) {
  const categoryLabels = {
    breaking: "⚠️ Breaking / Migración",
    added: "✨ Nuevo",
    changed: "⚡ Mejorado",
    fixed: "🐛 Corregido",
    tech: "🔧 Técnico / Motor",
  };
  const categoryOrder = ["breaking", "added", "changed", "fixed", "tech"];
  const statusLabels = {
    released: "Publicado",
    dev: "En Desarrollo",
    draft: "Borrador",
    planned: "Planeado",
  };

  const lines = [
    "# Changelog — Vox Engine",
    "",
    "Registro oficial de versiones, hitos técnicos y cambios notables de **Vox**.",
    "Generado y sincronizado desde **Vox Dev Hub** (`docs/dev-hub.json`).",
    "",
  ];

  for (const rel of data.releases || []) {
    const badge = statusLabels[rel.status] || rel.status;
    const codename = rel.codename ? ` — ${rel.codename}` : "";
    lines.push(`## [v${rel.version}]${codename} (${rel.date || "Sin fecha"}) — _${badge}_`);
    lines.push("");
    if (rel.summary) {
      lines.push(rel.summary.trim());
      lines.push("");
    }
    if (Array.isArray(rel.highlights) && rel.highlights.length > 0) {
      lines.push("**Destacados:**");
      for (const h of rel.highlights) {
        if (h && h.trim()) lines.push(`- ${h.trim()}`);
      }
      lines.push("");
    }

    for (const cat of categoryOrder) {
      const items = (rel.entries || []).filter((e) => e.category === cat);
      if (items.length === 0) continue;
      lines.push(`### ${categoryLabels[cat]}`);
      for (const item of items) {
        const crateTag = item.crate ? `**\`${item.crate}\`**: ` : "";
        const refTag = item.ref ? ` _(${item.ref})_` : "";
        lines.push(`- ${crateTag}${item.text}${refTag}`);
      }
      lines.push("");
    }
    lines.push("---");
    lines.push("");
  }

  return lines.join("\n").trimEnd() + "\n";
}

async function atomicWriteFile(filePath, content) {
  await fsp.mkdir(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  await fsp.writeFile(tmpPath, content, "utf8");
  try {
    await fsp.rename(tmpPath, filePath);
  } catch {
    // Fallback on Windows if target is briefly locked
    await fsp.writeFile(filePath, content, "utf8");
    await fsp.unlink(tmpPath).catch(() => {});
  }
}

async function handleApi(req, res, pathname) {
  if (req.method === "GET" && pathname === "/api/health") {
    return sendJson(res, 200, {
      ok: true,
      mode: "local-git-sync",
      repoRoot: REPO_ROOT,
      dataFile: path.relative(REPO_ROOT, DATA_PATH).replace(/\\/g, "/"),
      uptimeSec: Math.floor((Date.now() - STARTED_AT) / 1000),
    });
  }

  if (req.method === "GET" && pathname === "/api/data") {
    try {
      const raw = await fsp.readFile(DATA_PATH, "utf8");
      const parsed = JSON.parse(raw);
      return sendJson(res, 200, parsed);
    } catch (err) {
      return sendJson(res, 404, { error: "No se pudo leer docs/dev-hub.json", details: err.message });
    }
  }

  if (req.method === "PUT" && pathname === "/api/data") {
    try {
      const raw = await readRequestBody(req);
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.releases)) {
        return sendJson(res, 400, { error: "Estructura JSON inválida para Vox Dev Hub" });
      }
      parsed.meta = {
        ...(parsed.meta || {}),
        updatedAt: new Date().toISOString(),
      };
      await atomicWriteFile(DATA_PATH, JSON.stringify(parsed, null, 2) + "\n");
      return sendJson(res, 200, {
        ok: true,
        updatedAt: parsed.meta.updatedAt,
        savedTo: "docs/dev-hub.json",
      });
    } catch (err) {
      return sendJson(res, 400, { error: "Error guardando docs/dev-hub.json", details: err.message });
    }
  }

  if (req.method === "POST" && pathname === "/api/export-changelog") {
    try {
      const raw = await readRequestBody(req);
      const payload = raw.trim() ? JSON.parse(raw) : JSON.parse(await fsp.readFile(DATA_PATH, "utf8"));
      const markdown = renderChangelogMarkdown(payload);
      await atomicWriteFile(CHANGELOG_PATH, markdown);
      return sendJson(res, 200, {
        ok: true,
        path: "CHANGELOG.md",
        bytes: Buffer.byteLength(markdown, "utf8"),
      });
    } catch (err) {
      return sendJson(res, 500, { error: "Error generando CHANGELOG.md", details: err.message });
    }
  }

  if (req.method === "GET" && pathname === "/api/repo/live") {
    const live = await collectRepoLive();
    return sendJson(res, 200, live);
  }

  if (req.method === "GET" && pathname === "/api/repo/disk") {
    const audit = await collectDiskAudit();
    return sendJson(res, 200, audit);
  }

  return sendJson(res, 404, { error: "Endpoint no encontrado" });
}

async function handleStatic(req, res, pathname) {
  let rel = pathname === "/" ? "/index.html" : pathname;
  try {
    rel = decodeURIComponent(rel);
  } catch {
    res.writeHead(400);
    res.end("Bad Request");
    return;
  }

  const safePath = path.resolve(__dirname, "." + rel);
  if (!safePath.startsWith(__dirname + path.sep) && safePath !== __dirname) {
    res.writeHead(403);
    res.end("Forbidden");
    return;
  }

  try {
    const st = await fsp.stat(safePath);
    if (!st.isFile()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const ext = path.extname(safePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || "application/octet-stream";
    res.writeHead(200, {
      "Content-Type": contentType,
      "Cache-Control": "no-cache",
    });
    fs.createReadStream(safePath).pipe(res);
  } catch {
    res.writeHead(404);
    res.end("Not Found");
  }
}

const server = http.createServer(async (req, res) => {
  try {
    const urlObj = new URL(req.url || "/", `http://${HOST}:${PORT}`);
    if (urlObj.pathname.startsWith("/api/")) {
      await handleApi(req, res, urlObj.pathname);
    } else if (req.method === "GET" || req.method === "HEAD") {
      await handleStatic(req, res, urlObj.pathname);
    } else {
      res.writeHead(405);
      res.end("Method Not Allowed");
    }
  } catch (err) {
    sendJson(res, 500, { error: "Error interno del servidor", details: err.message });
  }
});

server.on("error", (err) => {
  if (err.code === "EADDRINUSE") {
    console.error(`[Vox Dev Hub] El puerto ${PORT} ya está en uso (http://${HOST}:${PORT}).`);
    process.exit(2);
  }
  console.error("[Vox Dev Hub] Error del servidor:", err);
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  console.log("");
  console.log("  ╔════════════════════════════════════════════════════════════╗");
  console.log(`  ║  VOX DEV HUB activo en:  http://${HOST}:${PORT}           ║`);
  console.log("  ║  Persistencia Git:       docs/dev-hub.json                ║");
  console.log("  ║  Sync Changelog:         CHANGELOG.md                     ║");
  console.log("  ╚════════════════════════════════════════════════════════════╝");
  console.log("  Presiona Ctrl+C para detener el servidor.");
  console.log("");
});
