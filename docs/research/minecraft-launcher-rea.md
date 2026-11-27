# REA · Cómo funciona el Minecraft Launcher (y qué copiar para Vox)

> Investigación hecha con **REA** sobre el artefacto instalado en esta máquina
> (`Microsoft.4297127D64EC6` / Xbox Games) el **2026-11-27**.
> No se ejecutó ni modificó el launcher. Las afirmaciones separan
> **observado** (bytes/artefacto), **derivado** (análisis estático) e
> **inferido**; los límites de cobertura se listan al final.

## 1. Artefactos y evidencia

| Pieza | Ruta / identidad | Evidencia |
|---|---|---|
| Shim GDK | `C:\XboxGames\Minecraft Launcher\Content\Minecraft.exe` (2.94 MB, PE32+) | — |
| Núcleo + UI | `%LOCALAPPDATA%\Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\game\launcher.dll` (27.2 MB, PE32+ x64, SHA-256 `2fed9eaf…bc89`) | `ev_c20b92775e4443e44a8176723b30ec1223fd0842ef6c3a692d0554be65d451b0` (recursos), `ev_ba333e5704def2c614217e17770a53a799d2ae3ed8fb9ec225004974af20cfed` (imports) |
| UI web (CEF) | Recurso `BIN/1` de `launcher.dll`: ZIP de **16 263 415 B** (SHA-256 `5fc47c31…78ee3`), extraído a `.re/minecraft-launcher/webapp/launcher` | incluido en la evidencia de recursos |
| Grafos JS | `--source-path app.89240656.bundle.js` (reintento con 4096 MiB de heap) | `ev_36185ef8c62c1dfb7a4f97662e20ffdc3398995dec5a6ca06d25be0735aaa8c1` (derivado; 7 932 hallazgos, 1 258 módulos) |
| Rutas del router | vista `javascript-routes` del mismo bundle | `ev_ea19ec51543ed6fcf5447f735eb3896e5fa87cdc6953607f675045f174dda843` |
| Grafo parcial previo | `app + 6614` con heap por defecto | `ev_4e882113b455f69e1a98c1e5b1c1231ca7ef8f8bca6829177fcb880481d7e13a` |
| Logs de ejecución | `%APPDATA%\.minecraft\launcher_log.txt`, `launcher_cef_log.txt` | observación de ejecución real (texto del producto) |
| Estado persistido | `launcher_profiles.json`, `launcher_settings.json`, `launcher_ui_state_microsoft_store.json`, `launcher_accounts_microsoft_store.json` | datos del producto en disco |

Datos duros del parseo PE:

- 76 DLLs, 701 imports, 4 delay-imports (`imphash 2be314d4fff22f483d4eec393e3e53ff`).
- `libcef.dll` (CEF 127 / Chromium 127.0.6533.120), `libHttpClient.GDK.dll`,
  `CRYPT32` (DPAPI + cadenas), `SHELL32`, `KERNEL32/CreateProcessW`,
  `api-ms-win-gaming-experience-*` (full-screen gaming), `d3d11/d3d12/vulkan/OpenGL`
  para el compositing de CEF.
- El recurso `BIN/1` (16 MB) es un ZIP completo de la web app; su SHA-256
  coincide byte a byte con la evidencia de recursos (`5fc47c31…`).

## 2. Arquitectura observada

```
Minecraft.exe (shim GDK)
   └─ launcher.dll  (C++ / win32 + CEF host)
        ├─ CEF 127  ── carga https://mojang/launcher/  (esquema custom)
        │     ├─ index.html + base.css
        │     ├─ static/js/app.89240656.bundle.js     (8.8 MB, app React)
        │     ├─ static/js/1301.6a101fe0.bundle.js    (7.6 MB, vendor/UI)
        │     ├─ static/js/6614.891568f3.bundle.js    (81 KB, runtime/API)
        │     └─ static/js/<n>.launcher-language.*.js  (~180 idiomas)
        ├─ LauncherAppRenderer.cpp  ── bridge JS ⇄ C++  (window.MCLauncher)
        ├─ Launcher core C++:
        │     ├─ NetQueue.cpp          (descargas HTTP, reintentos, cola)
        │     ├─ Sha1Cacher.cpp        (caché SHA-1 por archivo)
        │     ├─ JavaLaunchConfiguration.cpp / MinecraftJavaRunningContext.cpp
        │     └─ Process_Windows.cpp   (CreateProcessW de javaw.exe)
        └─ media/*.zip  (hero art, logos, fuentes, carruseles)
```

### 2.1 La UI es una SPA servida por un esquema propio

`index.html` sólo monta `#root` y carga tres bundles + CSS; todo el launcher
vive en React. El host CEF registra un esquema custom (`https://mojang/launcher`)
y sirve los archivos desde el ZIP embebido (ver `cef_register_scheme_handler_factory`
en los imports).

Rutas estáticas recuperadas con REA del router de `app.89240656.bundle.js`
(7 candidatas, evidencia `ev_ea19ec51543ed6fcf5447f735eb3896e5fa87cdc6953607f675045f174dda843`;
son candidatos estáticos, no prueba de accesibilidad):

```
/home/*            /home/general
/news
/settings/*        /settings/general  /settings/accounts  /settings/about
/games/java/{play,configurations,skins,patch_notes,realms}
/games/bedrock/{play,installation,marketplace_pass,creator_tools,realms,patch_notes,faq}
/games/{dungeons,dungeons2,legends}/{play,installation,patch_notes,faq}
```

Esto revela la IA del producto: **una barra lateral de productos** (Java,
Bedrock, Dungeons, Legends), **Play** como portada, **Installations**
(perfiles), **Skins**, **Patch notes**, **Realms** y **Settings** con
subpestañas (general, accounts, about).

### 2.2 El bridge nativo

El renderer habla con C++ por un objeto inyectado:

- `window.MCLauncher` — acciones/eventos del core.
- `window.appData`, `window.internalLauncherActions` — datos y acciones.
- `credits.getCoreCredits()` — lista de licencias del core.
- Log real: `LauncherAppRenderer.cpp(336): MCLauncher.triggerUpdateEvent("coreEvent.downloads")`
  → el core **empuja eventos** de progreso a la UI (no polling puro).

### 2.3 Descarga, caché y arranque de Java

Del log de ejecución (`launcher_log.txt`):

1. `NetQueue: Starting net action https://piston-data.mojang.com/v1/objects/<sha1>/…`
   por cada artefacto (bibliotecas, `javaw.exe`, `jvm.dll`, …).
2. `Sha1Cacher.cpp` registra/valida el SHA-1 de cada archivo antes de darlo por bueno.
3. `JavaLaunchConfiguration.cpp` compone argumentos JVM (`-XX:HeapDumpPath=…`).
4. `MinecraftJavaRunningContext.cpp` + `Process_Windows.cpp` lanzan
   `…\java-runtime-epsilon\…\bin\javaw.exe` con `--gameDir`
   (`%APPDATA%\.minecraft`) y el resto de argumentos del perfil.
5. CEF lanza subprocesos propios (`--type=utility … unzip.mojom.Unzipper`,
   `--type=gpu-process`, `--no-sandbox`).

Estado en disco (modelo de datos del launcher):

- `launcher_profiles.json`: perfiles con `lastVersionId` (`latest-release`,
  `latest-snapshot`, versiones concretas), icono, tipo, `lastUsed`.
- `launcher_settings.json`: canal (`release`), locale, `productLibraryDir`,
  `quickPlayEnabled`, etc.
- `launcher_ui_state_microsoft_store.json`: filtros de noticias, última página,
  preferencias de audio/animación, release notes vistas.
- `launcher_accounts_microsoft_store.json`: cuenta Xbox/Microsoft, perfil Java
  (`minecraftProfile.name`), tokens y entitlements (no reproducible aquí).

### 2.4 Diseño (tokens reales del CSS)

- Superficies: `--mc-core-off-black #171615`, `#262423`, `#3d3938`.
- Verde primario: `#3c8527` / `#52a535` / `#6cc349` (gradiente
  `linear-gradient(180deg,#6cc349,#52a535 50%,#3c8527)`).
- Acentos: marketplace gold (`#ffc42b`), dungeons naranja, legends azul.
- Tipografía: **Noto Sans** para UI; **MinecraftSeven / MinecraftSixteen**
  para títulos y juego.
- Componentes: tarjetas grandes redondeadas, hero con imagen a sangre,
  botón PLAY dominante, “chips” de versión, carrusel de noticias, avatar de
  cuenta arriba a la derecha, barra lateral de productos.

## 3. Qué copiamos para Vox (decisiones, no observaciones)

| Minecraft Launcher | Vox Launcher (implementado en esta iteración) |
|---|---|
| Rail lateral de productos | **Rail Vox** con Inicio · Mundos · Instalaciones · Ajustes + perfil y estado al pie |
| Home = hero + PLAY + noticias | **Inicio**: hero voxel animado, tarjeta de juego (mundo/build/calidad), botón JUGAR, tarjetas de novedades y “Mundos recientes” |
| Installations (perfiles) | **Instalaciones**: perfiles `BuildProfile` persistentes en `launcher.toml` (canal, preset, mundo, semilla, dimensión, bioma) con crear/editar/duplicar/eliminar y “Jugar” |
| Progress overlay del core | **Overlay de lanzamiento** con fases reales (cliente verificado → ajustes guardados → motor iniciado), barra animada y consola en vivo |
| Account chip | **Chip de perfil local** (avatar voxel procedural + nombre editable + build activa) |
| Tema oscuro + verde | **Obsidiana cálida + teal Vox + verde pradera**, conservando el arte voxel existente |
| News/patch notes | **Novedades Vox** locales (v0.2.0: RTGI, 24 biomas, launcher) con detalle en modal |

Se conserva todo lo que ya funcionaba (mundos, auditoría de disco, consola,
ajustes 1:1 con `settings.toml`, captura de preview y smoke test) y se añade
la capa visual/UX que hacía reconocible al launcher de Minecraft.

## 4. Límites de esta investigación

- El primer intento con el heap V8 por defecto (1024 MiB) agotó memoria en
  `app.89240656.bundle.js`. El reintento con `--max-heap-mb 4096` completó el
  análisis: **7 932 hallazgos, 1 258 módulos, 3 354 nodos de vista** y las 7 rutas
  del router (`ev_36185ef8…`, `ev_ea19ec51…`). El grafo sigue siendo **parcial**
  por presupuestos semánticos (`max_semantic_nodes_per_file`,
  `max_semantic_unknowns_per_file`, `alias_selections`), no por un fallo.
- No se interactuó con la UI ni se ejecutó el launcher desde esta sesión; los
  comportamientos de red/arranque se corroboran con el log existente del
  producto, no con una captura nueva.
- Los resultados estáticos no prueban alcanzabilidad en runtime; las rutas son
  candidatos. La lista no incluye rutas dinámicas construidas en runtime.
- No se copiaron binarios de Mojang al repositorio: sólo se analizaron rutas
  locales y se documentaron hechos; `.re/` queda fuera de git.

## 5. Continuidad

- Evidencia portable del primer pase (`app` + `6614`, parcial): 
  `.re/minecraft-launcher/mcl-js-evidence.json` (16 MB).
- Evidencia del bundle principal con heap de 4096 MiB:
  `.re/minecraft-launcher/mcl-js-evidence-app.json` (77 MB, importable con
  `import_evidence_bundle` / `rea evidence-import`).
- Rutas del router: `ev_ea19ec51543ed6fcf5447f735eb3896e5fa87cdc6953607f675045f174dda843`.
- ZIP de la UI: `.re/minecraft-launcher/webapp/launcher` (extraído, fuera de git).
- Para repetir:
  `npx -y rea-agents@6.9.0 analyze-javascript-application
  .re/minecraft-launcher/webapp/launcher
  --source-path static/js/app.89240656.bundle.js --max-heap-mb 4096
  --detail summary --evidence_output <ruta>`.
