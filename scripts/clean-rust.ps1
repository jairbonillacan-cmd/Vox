<#
.SYNOPSIS
    Limpia de forma segura los archivos generados por Rust y/o desinstala el entorno aislado.
.EXAMPLE
    .\scripts\clean-rust.ps1 -TargetOnly
    .\scripts\clean-rust.ps1 -Caches
    .\scripts\clean-rust.ps1 -GameData
    .\scripts\clean-rust.ps1 -FullUninstall -Force
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$RustRoot = "C:\VoxRust",
    [switch]$TargetOnly,
    [switch]$Caches,
    [switch]$GameData,
    [switch]$FullUninstall,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

if (-not ($TargetOnly -or $Caches -or $GameData -or $FullUninstall)) {
    Write-Host "Uso: .\scripts\clean-rust.ps1 [-TargetOnly | -Caches | -GameData | -FullUninstall] [-Force]" -ForegroundColor Yellow
    Write-Host "  -TargetOnly    : Borra C:\VoxRust\target (compilaciones; libera la mayoría de GBs)."
    Write-Host "  -Caches        : Borra target + cachés de crates en C:\VoxRust\cargo\registry y git."
    Write-Host "  -GameData      : Borra mundos/logs de prueba en Vox\.vox-data."
    Write-Host "  -FullUninstall : Elimina TODO C:\VoxRust\ y limpia variables de entorno de Rust."
    exit 0
}

function Remove-SafeDir {
    param([string]$Path, [string]$Label)
    if (Test-Path $Path) {
        if ($Force -or $PSCmdlet.ShouldProcess($Path, "Eliminar $Label")) {
            Write-Host "Eliminando $Label ($Path)..." -ForegroundColor Yellow
            Remove-Item -Path $Path -Recurse -Force
            Write-Host "[OK] Eliminado: $Path" -ForegroundColor Green
        }
    } else {
        Write-Host "[INFO] No existe $Label ($Path)." -ForegroundColor DarkGray
    }
}

if ($TargetOnly) {
    Remove-SafeDir -Path (Join-Path $RustRoot "target") -Label "artefactos de compilación (target)"
    Remove-SafeDir -Path (Join-Path $RepoRoot "target") -Label "target local residual"
}

if ($Caches) {
    Remove-SafeDir -Path (Join-Path $RustRoot "target") -Label "artefactos de compilación (target)"
    Remove-SafeDir -Path (Join-Path $RustRoot "cargo\registry\cache") -Label "caché .crate descargados"
    Remove-SafeDir -Path (Join-Path $RustRoot "cargo\registry\src") -Label "código desempaquetado de crates"
    Remove-SafeDir -Path (Join-Path $RustRoot "cargo\git") -Label "caché git de cargo"
}

if ($GameData) {
    Remove-SafeDir -Path (Join-Path $RepoRoot ".vox-data") -Label "datos locales del juego (.vox-data)"
}

if ($FullUninstall) {
    if (-not $Force) {
        $confirm = Read-Host "¿Seguro que quieres eliminar TODO Rust en '$RustRoot' y sus variables de entorno? (escribe SI para continuar)"
        if ($confirm -ne "SI") {
            Write-Host "Operación cancelada." -ForegroundColor Yellow
            exit 0
        }
    }

    Remove-SafeDir -Path $RustRoot -Label "ecosistema completo de Rust"
    Remove-SafeDir -Path (Join-Path $RepoRoot "target") -Label "target local residual"

    foreach ($var in @("RUSTUP_HOME", "CARGO_HOME", "CARGO_TARGET_DIR")) {
        [Environment]::SetEnvironmentVariable($var, $null, "User")
        [Environment]::SetEnvironmentVariable($var, $null, "Process")
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        $prefix = $RustRoot.TrimEnd('\') + '\'
        $cleaned = ($userPath -split ';' | Where-Object {
            $_ -and ($_ -ine $RustRoot) -and (-not $_.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase))
        }) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $cleaned, "User")
    }

    Write-Host ""
    Write-Host "[OK] Rust eliminado por completo y variables de entorno limpias." -ForegroundColor Green
    Write-Host "Recordatorio: Si instalaste Visual Studio C++ Build Tools, puedes desinstalarlo desde" -ForegroundColor Cyan
    Write-Host "  Configuración de Windows -> Aplicaciones instaladas -> Visual Studio Build Tools." -ForegroundColor Cyan
}
