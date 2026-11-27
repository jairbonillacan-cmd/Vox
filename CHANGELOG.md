# Changelog — Vox

Registro oficial de versiones, hitos técnicos y cambios notables de **Vox**.
Sincronizado desde `docs/dev-hub.json`.

## [v0.2.1-dev] — Launcher Aurora & REA Minecraft (2026-11-27) — _En Desarrollo_

Rediseño completo del **Vox Launcher** tomando la arquitectura de información del **Minecraft Launcher**, investigada con **REA** sobre el artefacto instalado en esta máquina: rail lateral de productos, portada con hero y CTA dominante, novedades, instalaciones por perfil y overlay de arranque. Todo sigue siendo Rust nativo (`eframe 0.31` / `egui` / `wgpu 24`) con arte procedural y cero dependencias web.

**Destacados:**
- Chrome **Aurora**: rail lateral con iconos vectoriales, barra de contexto, avatar voxel procedural y paleta Obsidiana + Teal + Verde pradera.
- **Inicio**: hero animado, dock de juego (mundo + instalación + calidad + JUGAR), accesos rápidos, novedades y mundos recientes.
- **Instalaciones**: perfiles persistentes en `launcher.toml` (canal, preset, mundo, semilla, dimensión y bioma) con crear/editar/duplicar/eliminar/activar.
- **Overlay de lanzamiento** por fases reales (cliente verificado → ajustes persistidos → motor iniciado) y modales de Novedades/edición.
- **Investigación REA** del Minecraft Launcher documentada con evidencia, arquitectura y límites de cobertura.

### Nuevo
- **`vox-launcher`**: Rail lateral estilo Minecraft Launcher (`chrome.rs`) con iconos Home/Mundos/Builds/Ajustes, estado del cliente, perfil local con nombre editable y avatar pixel-art procedural (parpadeo animado). _(WIP)_
- **`vox-launcher`**: Página **Inicio** con hero a sangre + animación de nubes, selector de dimensión, dock de juego con `world_selector_chip`, chip de instalación, selector compacto de calidad y botón `▶ JUGAR`; panel de accesos rápidos, tarjetas de novedades y fila de mundos recientes con "Nuevo mundo". _(WIP)_
- **`vox-launcher`**: Pestaña **Instalaciones** con perfiles `BuildProfile` persistidos en `.vox-data/config/launcher.toml` (id, nombre, canal Estable/Experimental/Snapshot, preset, mundo, semilla, bioma y dimensión), activación, duplicado y borrado con confirmación. _(WIP)_
- **`vox-launcher`**: **Overlay de lanzamiento** con fases reales, barra de progreso animada, spinner, estado de error con sugerencias y autocierre; el botón cambia a "Detener" mientras el cliente vive. _(WIP)_
- **`vox-launcher`**: Modales de Novedades (contenido local v0.2.x) y de edición de instalación, más sección **General** en Ajustes con perfil, instalación activa y "Acerca de". _(WIP)_
- **`docs`**: `docs/research/minecraft-launcher-rea.md` — arquitectura CEF 127 + React embebido en `launcher.dll`, esquema `mojang://`, rutas `/home/*` y `/settings/*`, bridge `window.MCLauncher`, cola `NetQueue`, `Sha1Cacher`, `JavaLaunchConfiguration` y arranque de `javaw.exe`. _(WIP)_
- **`vox-launcher`**: Flags de QA `--demo editor|news|launch|launch-error` y `--size WxH` para capturas reproducibles; `--capture-preview` sigue generando PNG por pestaña. _(WIP)_

### Mejorado
- **`vox-launcher`**: Mundos y Ajustes se reencuadran bajo la barra de contexto global; se elimina la duplicación de títulos y se conserva la tarjeta translúcida de piedra/roble con sus sub-pestañas.
- **`vox-launcher`**: La selección de calidad en Inicio y Ajustes se sincroniza con el preset de la instalación activa; el modo portátil/restablecer también actualiza el perfil.
- **`vox-launcher`**: Preferencias retrocompatibles (`serde(default)`) añadiendo `player_name`, `builds` y `active_build` sin romper `launcher.toml` existentes.

### Técnico / Calidad
- `cargo test -p vox-launcher`: **12 tests** (incluye roundtrip de `LauncherPreferences`/`BuildProfile`, rutas CLI nuevas y captura). `--smoke-test` OK con Vulkan.
- Límites REA documentados: el worker JS agotó 1024 MiB y se reintentó con 4096 MiB; el grafo quedó parcial por presupuesto semántico, por lo que las rutas se corroboraron también contra el texto extraído del artefacto.
- `.re/` fuera de git: webapp extraída (26 MB) y bundles de evidencia REA (16 MB + 77 MB).

---

## [v0.2.0-dev] — RTGI Probes, 24 Biomes & Native Launcher (2026-11-26) — _En Desarrollo_

Avance mayor hacia los Hitos 2–4: iluminación indirecta RTGI basada en Light Probes cacheadas en GPU Brickmap, generación procedural con 24 biomas en espacio climático 5D y 5 estructuras monumentales, físicas nativas con gancho de agarre, persistencia delta LZ4, acústica de cuevas 12-ray DDA, interfaz in-game completa y Vox Launcher nativo en Rust.

**Destacados:**
- GPU Brickmap 48×16×48 + 16,384 Light Probes RTGI (rtgi_probes.wgsl)
- 24 biomas art-directed en espacio climático 5D + 5 estructuras monumentales
- Vox Launcher nativo con auditoría de C:\VoxRust y consola en vivo

### Nuevo
- **`vox-render`**: Sistema de iluminación RTGI con grilla toroidal de 32×16×32 (16,384 probes) y Compute Shader `rtgi_probes.wgsl` con invalidación local `stale` y planificador round-robin por distancia. _(WIP)_
- **`vox-voxel`**: Estructura `GpuBrickmap` (48×16×48 bricks de 8³ = 384×128×384 voxels) con layout congelado byte-a-byte compartido con WGSL y skip O(1) de aire/uniformes. _(WIP)_
- **`vox-worldgen`**: Catálogo completo de 24 biomas en espacio climático 5D (temperatura, humedad, continentalidad, erosión, weirdness), flora dedicada y 5 estructuras monumentales (Monolith Spire, Multi-Arch Aqueduct, Mossy Ruins, Desert Obelisk, Alpine Watchtower). _(WIP)_
- **`vox-physics`**: Raycast 3D DDA exacto, colisiones swept AABB con substepping, step-up automático de 1 bloque, coyote time, jump buffering, flotabilidad en agua y físicas de gancho de agarre (grappling hook). _(WIP)_
- **`vox-storage`**: Persistencia binaria delta en formato `VOXR` v1 con compresión `lz4_flex` por chunk (`chunks/c_x_y_z.voxc`) y metadatos `world.toml`. _(WIP)_
- **`vox-audio`**: Estimador acústico de cuevas y eco dinámico (reverb RT60) mediante 12 rayos DDA distribuidos. _(WIP)_
- **`vox-ui`**: Tema Obsidian Glass + Teal/Amber (`VoxPalette`), HUD con hotbar de 9 espacios, menú modal `ESC` con teletransporte a los 24 biomas e inventario buscable (`E`/`Tab`) con vista previa 3D de los 70 materiales. _(WIP)_
- **`vox-launcher`**: Launcher nativo en `eframe 0.31` con 5 pestañas (Jugar, Ajustes Gráficos, Mundos, Almacenamiento Rust y Consola en vivo), flag `--smoke-test` y acceso directo `Vox-Launcher.bat`. _(WIP)_

---

## [v0.1.1] — Wave 0 Contracts (2026-11-26) — _Publicado_

Congelación de contratos compartidos entre todos los crates del workspace: 24 biomas tipados, catálogo expandido a 64+ / 70 materiales voxel, configuración unificada `GameSettings` y actualización a `egui`/`eframe 0.31`.

**Destacados:**
- Contratos compartidos Wave 0 en vox-core y vox-voxel
- Presets gráficos Low → Extreme (RX 9060 XT) con sanitización segura
- Integración de egui / eframe 0.31 sobre wgpu 24

### Nuevo
- **`vox-core`**: Enum `BiomeId` con 24 biomas únicos, slugs CLI, categorías, descripciones, `GraphicsPreset` (Low a Extreme), `GameSettings` persistente en TOML y `WorldLaunchArgs`. _(1d9999d)_
- **`vox-voxel`**: Expansión del catálogo de materiales `VoxelId` a 70 bloques con propiedades PBR, emisión HDR, opacidad y metadata visual. _(1d9999d)_

### Mejorado
- **`vox-ui`**: Adopción de `egui 0.31`, `egui-wgpu 0.31`, `egui-winit 0.31` y `eframe 0.31` en todo el workspace. _(1d9999d)_

### Técnico / Motor
- **`vox-render`**: Ampliación del atlas procedural de texturas `16×16` para soportar los nuevos materiales y emisivos. _(1d9999d)_

---

## [v0.1.0] — Hito 0–1 Baseline (2026-11-26) — _Publicado_

Línea base funcional del motor Vox en Pure Rust (Edition 2024): entorno aislado en `C:\VoxRust\`, workspace modular de 14 crates, renderizador `wgpu` Vulkan con Binary Greedy Meshing, cielo físico Rayleigh/Mie, nubes macro y agua.

**Destacados:**
- Workspace Cargo de 14 crates compilando en Rust Edition 2024
- Binary Greedy Meshing multihilo sobre chunks 64×64×64
- Entorno aislado C:\VoxRust + scripts de auditoría y limpieza de disco

### Nuevo
- **`vox-render`**: Pipeline inicial `wgpu 24` (Vulkan) con cámara FPS e Isométrica, shaders `voxel.wgsl`, `sky.wgsl` (Rayleigh/Mie), `clouds.wgsl` (16×16) y `water.wgsl`. _(10c7be5)_
- **`vox-voxel`**: Estructura `Chunk64` (64³ voxels) con bricks 8³ y `Binary Greedy Meshing` multihilo. _(10c7be5)_
- **`vox-worldgen`**: Generación procedural base con ruido FBM/Simplex y vista inicial con terreno y relieves. _(10c7be5)_

### Técnico / Motor
- **`workspace`**: Aislamiento total de Rust (`RUSTUP_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`, `llvm-mingw`) en `C:\VoxRust\`, scripts PowerShell (`setup-env.ps1`, `disk-report.ps1`, `clean-rust.ps1`) y documentación arquitectónica. _(10c7be5)_

---
