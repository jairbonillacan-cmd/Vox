@echo off
setlocal

REM ============================================================================
REM  Vox Client - Lanzador directo portable (Pure Rust aislado en C:\VoxRust\)
REM  Consejo: usa Vox-Launcher.bat para elegir mundos, biomas y presets graficos.
REM ============================================================================

cd /d "%~dp0"

if not defined VOX_RUST_ROOT set "VOX_RUST_ROOT=C:\VoxRust"
set "RUSTUP_HOME=%VOX_RUST_ROOT%\rustup"
set "CARGO_HOME=%VOX_RUST_ROOT%\cargo"
set "CARGO_TARGET_DIR=%VOX_RUST_ROOT%\target"
set "PATH=%VOX_RUST_ROOT%\llvm-mingw\bin;%VOX_RUST_ROOT%\cargo\bin;%PATH%"

set "RELEASE_EXE=%CARGO_TARGET_DIR%\release\vox-client.exe"
set "DEBUG_EXE=%CARGO_TARGET_DIR%\debug\vox-client.exe"

if exist "%RELEASE_EXE%" (
    "%RELEASE_EXE%" %*
    goto :done
)

if exist "%DEBUG_EXE%" (
    "%DEBUG_EXE%" %*
    goto :done
)

where cargo >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No se encontro cargo en %VOX_RUST_ROOT%\cargo\bin.
    echo [ERROR] Ejecuta scripts\setup-env.ps1 para preparar el entorno Rust aislado.
    set "EXIT_CODE=1"
    goto :handle_exit
)

echo [Vox] Compilando Vox Client ^(release^) en %CARGO_TARGET_DIR%...
cargo run --release -p vox-client -- %*

:done
set "EXIT_CODE=%errorlevel%"

:handle_exit
if "%EXIT_CODE%"=="0" exit /b 0
if "%~1"=="" if not defined CI if not defined VOX_NONINTERACTIVE pause
exit /b %EXIT_CODE%
