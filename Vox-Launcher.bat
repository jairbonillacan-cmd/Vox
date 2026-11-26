@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM  Vox Launcher — Acceso directo portable (Pure Rust aislado en C:\VoxRust\)
REM ============================================================================

cd /d "%~dp0"

set "VOX_RUST_ROOT=C:\VoxRust"
set "RUSTUP_HOME=%VOX_RUST_ROOT%\rustup"
set "CARGO_HOME=%VOX_RUST_ROOT%\cargo"
set "CARGO_TARGET_DIR=%VOX_RUST_ROOT%\target"
set "PATH=%VOX_RUST_ROOT%\llvm-mingw\bin;%VOX_RUST_ROOT%\cargo\bin;%PATH%"

set "RELEASE_EXE=%CARGO_TARGET_DIR%\release\vox-launcher.exe"
set "DEBUG_EXE=%CARGO_TARGET_DIR%\debug\vox-launcher.exe"

if exist "%RELEASE_EXE%" (
    start "" "%RELEASE_EXE%" %*
    exit /b 0
)

if exist "%DEBUG_EXE%" (
    start "" "%DEBUG_EXE%" %*
    exit /b 0
)

echo [Vox] No se encontro vox-launcher.exe compilado. Compilando version release en %CARGO_TARGET_DIR%...
cargo build --release -p vox-launcher
if errorlevel 1 (
    echo.
    echo [ERROR] Fallo la compilacion de vox-launcher. Revisa la salida anterior.
    pause
    exit /b 1
)

if exist "%RELEASE_EXE%" (
    start "" "%RELEASE_EXE%" %*
    exit /b 0
)

echo [ERROR] Compilacion finalizada pero no se encontro %RELEASE_EXE%.
pause
exit /b 1
