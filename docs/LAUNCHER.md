# Vox Launcher · Aurora

Launcher nativo de **Vox** en Rust (`eframe 0.31` / `egui` / `wgpu 24`), rediseñado
tomando la **arquitectura de información del Minecraft Launcher** —investigada con
REA sobre el artefacto instalado— sin copiar su tecnología: aquí no hay CEF, ni
React, ni `launcher.dll`; todo es Rust con arte procedural y tipos compartidos con
el motor.

| Inicio (1080×680) | Inicio compacto (920×600) |
|---|---|
| ![Inicio](assets/launcher/home.jpg) | ![Inicio compacto](assets/launcher/home-920.jpg) |

| Instalaciones | Editor de instalación |
|---|---|
| ![Instalaciones](assets/launcher/builds.jpg) | ![Editor](assets/launcher/editor.jpg) |

| Overlay de lanzamiento | Novedades |
|---|---|
| ![Lanzamiento](assets/launcher/launch.jpg) | ![Novedades](assets/launcher/news.jpg) |

## 1. Qué se tomó del Minecraft Launcher (y qué no)

| Minecraft Launcher (observado con REA) | Vox Launcher (implementado) |
|---|---|
| CEF 127 + SPA React embebida en `launcher.dll` | `eframe`/`egui` + `wgpu`; cero webview, binario único |
| Rail lateral de productos (Java, Bedrock, Dungeons…) | Rail Vox: **Inicio · Mundos · Instalar · Ajustes** |
| Home con hero, botón PLAY dominante y news | **Inicio** con hero voxel animado, dock de juego, accesos, novedades y mundos recientes |
| Rutas `/home/general`, `/games/java/play`, `/games/java/configurations`, `/settings/*` | Pestañas `Home`, `Builds`, `Worlds`, `Settings` y secciones General/Gráficos/Storage/Console |
| `launcher_profiles.json` (instalaciones con versión, icono, tipo) | `BuildProfile` en `.vox-data/config/launcher.toml` (canal, preset, mundo, semilla, dimensión, bioma) |
| Bridge `window.MCLauncher` + `coreEvent.downloads` | Eventos nativos de fase de arranque + consola en vivo |
| `NetQueue`/`Sha1Cacher` + `javaw.exe` | `locate_vox_client` + `CreateProcessW` vía `std::process` + fases verificadas |
| Tema oscuro + verde Minecraft + Noto Sans | Obsidiana cálida + **Teal Vox** + verde pradera + tipografía del sistema |

La investigación completa (rutas, imports PE, ZIP embebido, logs de `NetQueue`,
`JavaLaunchConfiguration`, etc.) está en
[`minecraft-launcher-rea.md`](research/minecraft-launcher-rea.md).

## 2. Arquitectura del launcher

```
apps/vox-launcher/src/
├─ main.rs        Shell, páginas (Inicio/Instalaciones/Mundos/Ajustes),
│                 modales, overlay de lanzamiento, preferencias y CLI.
├─ chrome.rs      Sistema de diseño: rail, iconos vectoriales, avatar voxel,
│                 tarjetas de cristal, chips, barra de progreso, gradientes.
├─ art.rs         Arte procedural 640×380 (pradera, ciudadela, bahía),
│                 emblema de pasto, logotipo VOX, dados, recortes y texturas.
├─ worlds.rs      Escaneo/creación/borrado seguro de mundos + TOML acotado.
├─ process.rs     Localización y validación de `vox-client.exe`, args saneados,
│                 spawn con canal de logs y proceso vivo.
└─ disk_audit.rs  Auditoría de `C:\VoxRust\` y del proyecto en segundo plano.
```

### Modelo de datos

`LauncherPreferences` (`serde(default)`, retrocompatible) en
`.vox-data/config/launcher.toml`:

```toml
profile_name = "Equilibrado (High)"
player_name  = "Aventurero"
world_name   = "vox-world"
seed         = 2026
active_build = "stable"

[[builds]]
id              = "stable"
name            = "Vox Estable"
channel         = "Estable"        # Estable | Experimental | Snapshot
preset          = "High"           # Low | Medium | High | Ultra | Extreme
world_name      = "vox-world"
seed            = 2026
start_dimension = "Overworld"
notes           = "Rama principal · RTGI de 2 rebotes y agua cristalina."
```

Los ajustes gráficos siguen viviendo en `settings.toml` y se sincronizan con el
preset de la instalación activa. La instalación activa se aplica justo antes de
lanzar.

### Flujo de lanzamiento

1. **JUGAR** (Inicio) o **Jugar** (Instalaciones/mundo reciente) → se aplica el
   `BuildProfile`: preset, mundo, semilla, bioma y dimensión.
2. `save_settings_and_prefs()` persiste `settings.toml` + `launcher.toml`.
3. `locate_vox_client()` busca `vox-client.exe` en las rutas permitidas de
   `C:\VoxRust\target\{release,debug}` y valida el binario.
4. `spawn_vox_client()` construye argumentos saneados y abre el cliente con un
   canal de logs (`log_tx`/`log_rx`) y `RunningClient` (PID + mundo).
5. El **overlay** muestra las fases reales: *cliente localizado* → *ajustes
   persistidos* → *motor iniciado*; si falla, muestra el error y una sugerencia.
6. Al arrancar, el dock cambia a **Detener**; al salir el cliente, se reescan los
   mundos y se actualiza el estado.

## 3. Páginas

### Inicio
- Hero a sangre con arte procedural animado (nubes, motas) y scrims para
  legibilidad.
- Selector de dimensión (Overworld/Aetherium/Umbra) con píldoras.
- Dock de juego: chip de mundo, chip de instalación activa, calidad compacta y
  CTA `▶ JUGAR` (botón de pasto con relieve).
- **Accesos rápidos**: Mundos, Instalaciones, Ajustes.
- **Novedades**: tres tarjetas con miniatura recortada del hero; abren un modal
  con el texto completo.
- **Mundos recientes**: hasta tres accesos directos + tarjeta “Nuevo mundo”.

### Instalaciones
- Tarjetas con icono voxel de dimensión, canal, preset, mundo, semilla, bioma y
  notas.
- Acciones: **Jugar**, **Editar**, **Duplicar**, **Eliminar**, **Activar**.
- Editor modal: nombre, canal, calidad, mundo, semilla (+ aleatoria), dimensión,
  bioma (solo Overworld) y notas.
- Estado activo marcado con borde teal y etiqueta `ACTIVA`.

### Mundos
- Se conserva el creador rápido (nombre, semilla + dado, dimensión, bioma) y la
  cuadrícula de mundos guardados con tamaño, semilla, dimensión y borrado seguro.
- Se añadió “Jugar” directo desde la tarjeta del mundo.

### Ajustes
- **General**: nombre de jugador editable, instalación activa y “Acerca de”.
- **Gráficos**: misma vista 1:1 con `settings.toml`/menú ESC; los cambios de
  preset actualizan la instalación activa.
- **Almacenamiento Rust** y **Consola de salida** sin cambios funcionales.

## 4. Cómo ejecutar y verificar

```powershell
# Ejecutar (compila release si hace falta)
.\Vox-Launcher.bat

# Compilar release directamente
cargo build --release -p vox-launcher

# Tests del launcher (12 tests)
cargo test -p vox-launcher

# Smoke test headless (no abre ventana)
cargo run --release -p vox-launcher -- --smoke-test

# Capturas reproducibles (QA)
cargo run --release -p vox-launcher -- --capture-preview .\preview-home.png
cargo run --release -p vox-launcher -- --capture-preview .\preview-builds.png --tab builds
cargo run --release -p vox-launcher -- --capture-preview .\preview-small.png --size 920x600
cargo run --release -p vox-launcher -- --capture-preview .\preview-editor.png --tab builds --demo editor
cargo run --release -p vox-launcher -- --capture-preview .\preview-launch.png --demo launch
cargo run --release -p vox-launcher -- --capture-preview .\preview-news.png --demo news
```

Flags útiles:

| Flag | Efecto |
|---|---|
| `--tab play\|home\|inicio` | Abre Inicio |
| `--tab worlds\|mundos` | Abre Mundos |
| `--tab builds\|instalaciones` | Abre Instalaciones |
| `--tab general\|graphics\|storage\|console` | Abre Ajustes en esa sección |
| `--capture-preview <ruta.png>` | Renderiza y guarda la ventana, luego cierra |
| `--size 920x600` | Fuerza el tamaño de ventana para capturas |
| `--demo editor\|news\|launch\|launch-error` | Abre un modal/overlay para QA visual |
| `--smoke-test` | Verifica entorno y sale sin abrir ventana |

## 5. Límites y siguientes pasos

- No hay autenticación de cuentas ni descarga de contenido remoto: Vox es un
  proyecto local; las “novedades” y canales son contenido local.
- Las instalaciones seleccionan **preset/mundo/semilla/dimensión/bioma**, no
  versiones descargables. El siguiente paso natural es un manifiesto de builds
  (`vox-builds.json`) con descarga, verificación SHA-256 y actualización delta,
  como el `NetQueue`/`Sha1Cacher` del launcher oficial.
- El overlay muestra fases reales, pero no descarga artefactos; si en el futuro
  se añade un manifiesto remoto, cada descarga puede emitir eventos como el
  `coreEvent.downloads` observado en el launcher oficial.
- Los datos de REA viven en `.re/` (ignorado por git); la evidencia portable y los
  límites están en el informe de investigación.
