@echo off
setlocal

REM ============================================================================
REM  Vox Launcher - Acceso directo portable (Pure Rust aislado en C:\VoxRust\)
REM ============================================================================

cd /d "%~dp0"

if not defined VOX_RUST_ROOT set "VOX_RUST_ROOT=C:\VoxRust"
set "RUSTUP_HOME=%VOX_RUST_ROOT%\rustup"
set "CARGO_HOME=%VOX_RUST_ROOT%\cargo"
set "CARGO_TARGET_DIR=%VOX_RUST_ROOT%\target"
set "PATH=%VOX_RUST_ROOT%\llvm-mingw\bin;%VOX_RUST_ROOT%\cargo\bin;%PATH%"

set "RELEASE_EXE=%CARGO_TARGET_DIR%\release\vox-launcher.exe"
set "DEBUG_EXE=%CARGO_TARGET_DIR%\debug\vox-launcher.exe"

if exist "%RELEASE_EXE%" goto :run_release
if exist "%DEBUG_EXE%" goto :run_debug

where cargo >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No se encontro cargo en %VOX_RUST_ROOT%\cargo\bin.
    echo [ERROR] Ejecuta scripts\setup-env.ps1 para preparar el entorno Rust aislado.
    goto :fail
)

echo [Vox] No se encontro vox-launcher.exe compilado. Compilando version release en %CARGO_TARGET_DIR%...
cargo build --release -p vox-launcher
if errorlevel 1 (
    echo.
    echo [ERROR] Fallo la compilacion de vox-launcher. Revisa la salida anterior.
    goto :fail
)

if exist "%RELEASE_EXE%" goto :run_release

echo [ERROR] Compilacion finalizada pero no se encontro %RELEASE_EXE%.
goto :fail

:run_release
if "%~1"=="" (
    start "" /D "%~dp0" "%RELEASE_EXE%"
    exit /b 0
)
"%RELEASE_EXE%" %*
exit /b %errorlevel%

:run_debug
if "%~1"=="" (
    start "" /D "%~dp0" "%DEBUG_EXE%"
    exit /b 0
)
"%DEBUG_EXE%" %*
exit /b %errorlevel%

:fail
if "%~1"=="" if not defined CI if not defined VOX_NONINTERACTIVE pause
exit /b 1
