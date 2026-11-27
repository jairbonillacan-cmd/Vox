# Arquitectura Técnica de **Vox**

Motor y juego de voxels de nueva generación en **Rust**, diseñado para lograr distancias de visión multi-kilómetro, iluminación ray-traced en tiempo real y generación procedural monumental (inspirado en el trabajo técnico de `@jj3maj`), con huella de disco controlada.

---

## 1. Decisiones Arquitectónicas Aprobadas

| Eje | Decisión | Motivo |
| :--- | :--- | :--- |
| **Lenguaje** | Rust (Edition 2024 / 2021 estable) | Máximo rendimiento nativo sin pausas de Garbage Collector |
| **API Gráfica (`vox-render`)** | **`wgpu` (Backend Vulkan nativo)** | 100% Safe Rust, Compute Shaders + Brickmap DDA + `multi_draw_indirect`, iteración rápida |
| **Launcher (`vox-launcher`)** | **Rust nativo (`eframe` / `egui`)** | Cero `node_modules`, ~8 MB ejecutable final, comparte tipos con el motor |
| **Aislamiento Rust** | **`C:\VoxRust\`** | `RUSTUP_HOME`, `CARGO_HOME` y `CARGO_TARGET_DIR` unificados fuera del repo |
| **Escala de Voxels** | Híbrida: Base `1×1×1` + sub-follaje + nubes `16×16` + texturas `16×16` | Máxima eficiencia en memoria/físicas con siluetas orgánicas y bosques frondosos |
| **Iluminación** | **Probe-Based Cached Ray-Traced GI** + Sombras Solares Compute DDA | Rebotes en cuevas y bioluminiscencia en tiempo real sin ruido, con invalidación `stale` y rotación por distancia |
| **Red / Singleplayer** | **Cliente-Servidor Integrado desde el Día 1** | Singleplayer usa canales locales *zero-copy*; multijugador cambia el transporte a QUIC |

---

## 2. Estructura del Cargo Workspace

- **`crates/vox-core`**: Tipos base, matemáticas (`glam`), coordenadas de mundo `i64`, perfiles/métricas y utilidades de concurrencia.
- **`crates/vox-voxel`**: Chunks `64×64×64`, Bricks `8×8×8` con `Occupancy Bitmask` (`[u64; 8]`), compresión por paleta, capa de follaje fino y estructuras LOD.
- **`crates/vox-worldgen`**: Generación procedural determinista (densidad 3D SDF para arcos y cuevas, biomas por temperatura/varianza, bosques orgánicos, ruinas).
- **`crates/vox-render`**: Motor gráfico `wgpu` (Vulkan): G-Buffer, Binary Greedy Meshing, GPU Brickmap, Sombras DDA, Probe RTGI, cielo físico Rayleigh/Mie, nubes `16×16` y agua.
- **`crates/vox-physics`**: Colisiones *swept AABB*, raycasts voxel rápidos, movimiento fluido con momentum y gancho de agarre (*grappling hook*).
- **`crates/vox-ecs`**: Contenedor ECS ligero para entidades, jugador, fauna y partículas.
- **`crates/vox-audio`**: Audio espacial 3D con oclusión y eco dinámico en cuevas.
- **`crates/vox-storage`**: Persistencia binaria por regiones comprimidas de forma asíncrona.
- **`crates/vox-net`**: Protocolo compartido y abstracción de transporte (local *zero-copy* + QUIC futuro).
- **`crates/vox-scripting`**: Definiciones data-driven (bloques, biomas, packs de mods en RON/TOML).
- **`crates/vox-ui`**: HUD pixel-art, hotbar, inventario con búsqueda e iconos 3D, overlay de rendimiento.
- **`apps/vox-client`**: Cliente gráfico (ventana, input, cámara FPS y modo Isométrico).
- **`apps/vox-server`**: Servidor dedicado / integrado *headless* (sin dependencia de GPU).
- **`apps/vox-launcher`**: Launcher independiente con rail estilo Minecraft Launcher, portada con hero y `JUGAR`, instalaciones/perfiles persistidos, novedades, overlay de arranque por fases, mundos, presets de hardware y diagnóstico de `C:\VoxRust\`. Ver [LAUNCHER.md](LAUNCHER.md).

---

## 3. Hoja de Ruta por Hitos

- **Hito 0:** Entorno Rust aislado en `C:\VoxRust\`, scripts de control de disco y Cargo Workspace modular compilando.
- **Hito 1:** Ventana `wgpu` (Vulkan), cámara FPS + Isométrica, chunks `64³`, Binary Greedy Meshing multihilo, texturas `16×16`, cielo Rayleigh/Mie y nubes voxel `16×16`.
- **Hito 2:** GPU Brickmap + Sombras solares DDA + Iluminación indirecta (GI) con Light Probes cacheadas, invalidación `stale` y voxels bioluminiscentes.
- **Hito 3:** Worldgen monumental (bosques con viento en GPU, costas con arcos, cuevas angulosas, ruinas), agua refractiva/reflectiva y Clipmap LOD multi-kilómetro.
- **Hito 4:** Físicas fluidas + gancho de agarre, edición en vivo, inventario pixel-art 3D, eco acústico en cuevas y guardado comprimido.
- **Hito 5:** Launcher completo (`vox-launcher`), multijugador QUIC y sistema de mods.
