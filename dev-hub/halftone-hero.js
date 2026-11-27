// Visualización procedural monocroma de un chunk voxel + Monolith Spire
// pasada por el algoritmo halftone escalonado de devand.net (step 8, #ededed sobre #080808)
// con spotlight interactivo al pasar el cursor.

export function initHalftoneHero() {
  const art = document.getElementById("heroArt");
  const baseCanvas = document.getElementById("heroBaseCanvas");
  const plateCanvas = document.getElementById("heroHalftoneCanvas");
  if (!art || !baseCanvas || !plateCanvas) return;

  const baseCtx = baseCanvas.getContext("2d", { willReadFrequently: true });
  const plateCtx = plateCanvas.getContext("2d");
  if (!baseCtx || !plateCtx) return;

  const W = baseCanvas.width;
  const H = baseCanvas.height;
  const step = 8;
  const cols = Math.floor(W / step);
  const rows = Math.floor(H / step);

  const sampleCanvas = document.createElement("canvas");
  sampleCanvas.width = cols;
  sampleCanvas.height = rows;
  const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
  if (!sampleCtx) return;

  // Terreno determinista 13x13 con terraza, acantilado y Monolith Spire ("The Lift")
  const GRID = 13;
  const blocks = [];
  for (let gx = 0; gx < GRID; gx++) {
    for (let gz = 0; gz < GRID; gz++) {
      const dx = gx - 6;
      const dz = gz - 6;
      const dist = Math.hypot(dx, dz);
      let h = Math.round(
        2.4 +
          Math.sin(gx * 0.55) * 1.15 +
          Math.cos(gz * 0.52) * 1.15 +
          Math.max(0, 2.2 - dist * 0.42)
      );
      // Valle diagonal (cañón sutil)
      if (Math.abs(gx - gz - 1) <= 1 && gx > 5) h = Math.max(1, h - 2);
      // Meseta del monolito
      const isSpireBase = gx >= 4 && gx <= 6 && gz >= 4 && gz <= 6;
      if (isSpireBase) h = Math.max(h, 4);
      for (let gy = 0; gy < h; gy++) {
        blocks.push({ x: gx, y: gy, z: gz, kind: "terrain" });
      }
    }
  }

  // Monolith Spire escalonado (silueta icónica de Vox)
  for (let gy = 4; gy <= 11; gy++) {
    blocks.push({ x: 5, y: gy, z: 5, kind: "spire" });
    if (gy <= 8) {
      blocks.push({ x: 4, y: gy, z: 5, kind: "spire" });
      blocks.push({ x: 5, y: gy, z: 4, kind: "spire" });
    }
    if (gy === 11) {
      blocks.push({ x: 5, y: 12, z: 5, kind: "beacon" });
    }
  }

  // Arco natural lateral
  for (let gx = 8; gx <= 10; gx++) {
    blocks.push({ x: gx, y: 5, z: 2, kind: "arch" });
  }
  blocks.push({ x: 8, y: 4, z: 2, kind: "arch" });
  blocks.push({ x: 10, y: 4, z: 2, kind: "arch" });
  blocks.push({ x: 8, y: 3, z: 2, kind: "arch" });
  blocks.push({ x: 10, y: 3, z: 2, kind: "arch" });

  // Nubes voxel flotantes (16x16 macro feel)
  const clouds = [
    { x: 1, y: 12.2, z: 9 },
    { x: 2, y: 12.2, z: 9 },
    { x: 2, y: 12.2, z: 10 },
    { x: 9, y: 11.4, z: 9 },
    { x: 10, y: 11.4, z: 9 },
  ];

  // Orden pintor isométrico (atrás -> adelante, abajo -> arriba)
  blocks.sort((a, b) => a.x + a.z - (b.x + b.z) || a.y - b.y);

  const isoTileW = 24;
  const isoTileH = 12.4;
  const isoBlockH = 15.5;
  const originX = W * 0.5;
  const originY = H * 0.56;

  function project(x, y, z) {
    const cx = x - (GRID - 1) / 2;
    const cz = z - (GRID - 1) / 2;
    return {
      sx: originX + (cx - cz) * isoTileW,
      sy: originY + (cx + cz) * isoTileH - y * isoBlockH,
    };
  }

  function shade(val) {
    const c = Math.max(0, Math.min(255, Math.round(val)));
    return `rgb(${c},${c},${c})`;
  }

  function drawIsoCube(ctx, x, y, z, lightPhase, kind) {
    const p = project(x, y, z);
    const w = isoTileW;
    const h = isoTileH;
    const bh = isoBlockH;

    // Iluminación direccional suave rotando lentamente (monocroma pura)
    const sunBoost = Math.sin(lightPhase) * 26;
    const heightLift = y * 8.5;
    let topL = 172 + heightLift + sunBoost * 0.4;
    let leftL = 104 + heightLift * 0.55 - sunBoost * 0.65;
    let rightL = 54 + heightLift * 0.35 + sunBoost * 0.75;

    if (kind === "spire") {
      topL += 28;
      leftL += 22;
      rightL += 10;
    } else if (kind === "beacon") {
      topL = 252;
      leftL = 235;
      rightL = 215;
    } else if (kind === "cloud") {
      topL = 212;
      leftL = 148;
      rightL = 110;
    }

    // Cara superior
    ctx.beginPath();
    ctx.moveTo(p.sx, p.sy - bh);
    ctx.lineTo(p.sx + w, p.sy + h - bh);
    ctx.lineTo(p.sx, p.sy + h * 2 - bh);
    ctx.lineTo(p.sx - w, p.sy + h - bh);
    ctx.closePath();
    ctx.fillStyle = shade(topL);
    ctx.fill();

    // Cara izquierda
    ctx.beginPath();
    ctx.moveTo(p.sx - w, p.sy + h - bh);
    ctx.lineTo(p.sx, p.sy + h * 2 - bh);
    ctx.lineTo(p.sx, p.sy + h * 2);
    ctx.lineTo(p.sx - w, p.sy + h);
    ctx.closePath();
    ctx.fillStyle = shade(leftL);
    ctx.fill();

    // Cara derecha
    ctx.beginPath();
    ctx.moveTo(p.sx + w, p.sy + h - bh);
    ctx.lineTo(p.sx, p.sy + h * 2 - bh);
    ctx.lineTo(p.sx, p.sy + h * 2);
    ctx.lineTo(p.sx + w, p.sy + h);
    ctx.closePath();
    ctx.fillStyle = shade(rightL);
    ctx.fill();

    // Arista sutil para lectura nítida bajo el spotlight
    ctx.strokeStyle = "rgba(12, 12, 12, 0.42)";
    ctx.lineWidth = 0.85;
    ctx.beginPath();
    ctx.moveTo(p.sx, p.sy - bh);
    ctx.lineTo(p.sx + w, p.sy + h - bh);
    ctx.lineTo(p.sx, p.sy + h * 2 - bh);
    ctx.lineTo(p.sx - w, p.sy + h - bh);
    ctx.closePath();
    ctx.stroke();
  }

  function renderFrame(phase) {
    // 1. Escena base limpia (monocroma con halo radial sutil del beacon)
    baseCtx.fillStyle = "#060606";
    baseCtx.fillRect(0, 0, W, H);

    const beaconPos = project(5, 12, 5);
    const halo = baseCtx.createRadialGradient(
      beaconPos.sx,
      beaconPos.sy - 8,
      6,
      beaconPos.sx,
      beaconPos.sy,
      230
    );
    halo.addColorStop(0, "rgba(255, 255, 255, 0.24)");
    halo.addColorStop(0.45, "rgba(255, 255, 255, 0.06)");
    halo.addColorStop(1, "rgba(0, 0, 0, 0)");
    baseCtx.fillStyle = halo;
    baseCtx.fillRect(0, 0, W, H);

    // Rejilla sutil del plano base
    baseCtx.strokeStyle = "rgba(255, 255, 255, 0.055)";
    baseCtx.lineWidth = 1;
    for (let i = -2; i <= GRID + 2; i += 2) {
      const a = project(i, 0, -2);
      const b = project(i, 0, GRID + 2);
      baseCtx.beginPath();
      baseCtx.moveTo(a.sx, a.sy);
      baseCtx.lineTo(b.sx, b.sy);
      baseCtx.stroke();

      const c = project(-2, 0, i);
      const d = project(GRID + 2, 0, i);
      baseCtx.beginPath();
      baseCtx.moveTo(c.sx, c.sy);
      baseCtx.lineTo(d.sx, d.sy);
      baseCtx.stroke();
    }

    for (const b of blocks) {
      drawIsoCube(baseCtx, b.x, b.y, b.z, phase, b.kind);
    }

    const drift = Math.sin(phase * 0.7) * 0.35;
    for (const cl of clouds) {
      drawIsoCube(baseCtx, cl.x + drift, cl.y, cl.z, phase, "cloud");
    }

    // 2. Placa Halftone exacta (devand.net dot-matrix algorithm)
    sampleCtx.drawImage(baseCanvas, 0, 0, cols, rows);
    const { data } = sampleCtx.getImageData(0, 0, cols, rows);

    plateCtx.fillStyle = "#080808";
    plateCtx.fillRect(0, 0, W, H);
    plateCtx.fillStyle = "#ededed";

    plateCtx.beginPath();
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const off = (row * cols + col) * 4;
        const light = 0.2126 * data[off] + 0.7152 * data[off + 1] + 0.0722 * data[off + 2];
        if (light < 12) continue;
        const radius = Math.pow((light - 12) / 243, 0.65) * step * 0.51;
        const x = (col + (row % 2 ? 0.75 : 0.25)) * step;
        const y = (row + 0.5) * step;
        plateCtx.moveTo(x + radius, y);
        plateCtx.arc(x, y, radius, 0, Math.PI * 2);
      }
    }
    plateCtx.fill();
  }

  // Spotlight interactivo al pasar el puntero
  art.addEventListener("pointermove", (e) => {
    const rect = art.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    art.style.setProperty("--spot-x", `${x}px`);
    art.style.setProperty("--spot-y", `${y}px`);
    art.classList.add("is-hovering");
  });

  art.addEventListener("pointerleave", () => {
    art.classList.remove("is-hovering");
  });

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let phase = 0.55;
  renderFrame(phase);

  if (!reduceMotion) {
    let lastTs = 0;
    const tick = (ts) => {
      if (!document.hidden && ts - lastTs > 90) {
        lastTs = ts;
        phase += 0.032;
        renderFrame(phase);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}
