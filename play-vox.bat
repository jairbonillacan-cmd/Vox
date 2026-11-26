@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM  Vox Client — Lanzador directo portable (Pure Rust aislado en C:\VoxRust\)
REM  Consejo: usa Vox-Launcher.bat para elegir mundos, biomas y presets graficos.
REM ============================================================================

cd /d "%~dp0"

set "VOX_RUST_ROOT=C:\VoxRust"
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

echo [Vox] Compilando Vox Client en %CARGO_TARGET_DIR%...
cargo run -p vox-client -- %*

:done
if errorlevel 1 pause
exit /b %errorlevel%
