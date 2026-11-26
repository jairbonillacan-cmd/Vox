@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM  Vox Dev Hub — Centro de Desarrollo y Notas de Version (0 node_modules)
REM ============================================================================

cd /d "%~dp0"

set "PORT=4321"
set "URL=http://127.0.0.1:%PORT%"

where node >nul 2>&1
if errorlevel 1 (
    echo [Vox Dev Hub] Node.js no encontrado en PATH.
    echo Abriendo version estatica en el navegador...
    start "" "%~dp0dev-hub\index.html"
    exit /b 0
)

REM Si el servidor ya esta corriendo en el puerto 4321, solo abrir el navegador
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [Vox Dev Hub] Ya esta activo en %URL%. Abriendo navegador...
    start "" "%URL%"
    exit /b 0
)

echo [Vox Dev Hub] Iniciando servidor local en %URL% ...
start "" /b cmd /c "timeout /t 1 /nobreak >nul && start "" "%URL%""
node "%~dp0dev-hub\server.mjs" --port %PORT%
if errorlevel 1 pause
