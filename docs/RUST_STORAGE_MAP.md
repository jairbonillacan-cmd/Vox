# Mapa de Almacenamiento de Rust y Guía de Limpieza — Proyecto Vox

Este documento mantiene el registro exacto de **todos los directorios y archivos grandes** que genera el desarrollo de **Vox** en Windows 11, para que tengas control total del espacio en disco y puedas borrar todo limpiamente cuando el juego quede listo.

---

## 1. Filosofía de Aislamiento

Todo el ecosistema de Rust vive centralizado en **`C:\VoxRust\`** mediante tres variables de entorno de usuario (y reforzado en `.cargo/config.toml`):

- `RUSTUP_HOME = C:\VoxRust\rustup`
- `CARGO_HOME = C:\VoxRust\cargo`
- `CARGO_TARGET_DIR = C:\VoxRust\target`

De esta forma:
- **Nunca** se crean carpetas ocultas pesadas en `C:\Users\jairb\.cargo` ni `C:\Users\jairb\.rustup`.
- **Nunca** se crea la carpeta gigante `target/` dentro de `Desktop\Proyectos\Vox`.

---

## 2. Inventario Exacto de Carpetas y Peso

| Componente | Ruta Exacta | Peso Típico | ¿Borrable en desarrollo? | Notas |
| :--- | :--- | :--- | :--- | :--- |
| **Compilaciones (`target`)** | `C:\VoxRust\target` | **2 – 15 GB** *(el mayor)* | **Sí, siempre** | Solo son binarios intermedios; se regeneran al compilar |
| **Caché de dependencias (`cargo`)** | `C:\VoxRust\cargo` | **0.5 – 2.5 GB** | Sí (se redescarga al compilar) | Contiene índice crates.io, código fuente de crates y binarios `cargo` |
| **Compilador y toolchains (`rustup`)** | `C:\VoxRust\rustup` | **1.0 – 1.8 GB** | Solo al terminar el proyecto | Instalado con `--profile minimal` (sin docs offline) |
| **Linker y Compilador C/C++ Portable (`llvm-mingw`)** | `C:\VoxRust\llvm-mingw` | **~400 – 700 MB** | Solo al terminar el proyecto | Toolchain LLVM/LLD/Clang portable (UCRT) para `x86_64-pc-windows-gnullvm`: **cero Visual Studio Build Tools** (ahorra ~5 GB y se borra junto con `C:\VoxRust\`) |
| **Datos del juego (modo portable)** | `c:\Users\jairb\Desktop\Proyectos\Vox\.vox-data` | **50 MB – 2 GB** | Sí (borra mundos de prueba) | Mundos guardados, logs, screenshots, configs locales |
| **Caché de shaders AMD (Driver)** | `%LOCALAPPDATA%\AMD\VkCache` y `DxCache` | **10 – 100 MB** | Sí (driver AMD / Liberador) | Generado automáticamente por Vulkan/DX12 en la RX 9060 XT |

---

## 3. Comandos Rápidos de Control y Limpieza

Todos los scripts están en `scripts/` y se ejecutan desde PowerShell en la raíz del proyecto:

### Ver exactamente cuántos MB/GB ocupa cada cosa ahora mismo
```powershell
.\scripts\disk-report.ps1
```

### Limpiar solo `target/` (libera la mayoría de GBs sin tocar el compilador)
```powershell
.\scripts\clean-rust.ps1 -TargetOnly
```

### Limpiar `target/` + caché de crates descargados (mantiene `rustc`/`cargo` instalados)
```powershell
.\scripts\clean-rust.ps1 -Caches
```

### Limpiar mundos/logs de prueba locales (`.vox-data`)
```powershell
.\scripts\clean-rust.ps1 -GameData
```

### Desinstalación TOTAL de Rust cuando el juego ya esté compilado en Release
```powershell
.\scripts\clean-rust.ps1 -FullUninstall
```
Este comando:
1. Borra por completo `C:\VoxRust\` (`target`, `cargo` y `rustup`).
2. Elimina las variables de entorno `RUSTUP_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR` y limpia la entrada de `C:\VoxRust\cargo\bin` del `PATH` del usuario.
3. Verifica que `%USERPROFILE%\.cargo` y `%USERPROFILE%\.rustup` no existan.
4. *(Si se instaló Visual Studio C++ Build Tools)* te recuerda desinstalarlo en 1 clic desde **Configuración de Windows → Aplicaciones instaladas → Visual Studio Build Tools**.

> **Nota sobre los ejecutables finales:** Una vez que compiles la versión final (`cargo build --release`) y copies `vox-client.exe`, `vox-server.exe`, `vox-launcher.exe` y la carpeta `assets/` a tu carpeta de distribución, esos binarios **no necesitan Rust instalado para ejecutarse**.

---

## 4. Optimizaciones Activas para Reducir Peso en `Cargo.toml`

- `rustup --profile minimal`: ahorra ~500 MB al omitir `rust-docs` offline.
- `[profile.dev] debug = "line-tables-only"`: reduce ~60–70% el tamaño de símbolos de depuración conservando *stack traces* completos.
- `[profile.dev.package."*"] opt-level = 2, debug = false`: dependencias como `wgpu`, `egui` y `glam` corren casi a velocidad de producción en *debug* y sin archivos `.pdb` enormes.
