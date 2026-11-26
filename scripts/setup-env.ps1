<#
.SYNOPSIS
    Configura el entorno aislado de Rust para el proyecto Vox en C:\VoxRust\.
.DESCRIPTION
    Establece RUSTUP_HOME, CARGO_HOME y CARGO_TARGET_DIR tanto en el entorno del
    usuario de Windows como en la sesión actual de PowerShell, y añade
    C:\VoxRust\cargo\bin al PATH del usuario. Garantiza que nada se guarde en
    %USERPROFILE%\.cargo ni %USERPROFILE%\.rustup.
#>
[CmdletBinding()]
param(
    [string]$RootDir = "C:\VoxRust",
    [switch]$PersistUserEnv = $true
)

$ErrorActionPreference = "Stop"

$RustupHome = Join-Path $RootDir "rustup"
$CargoHome  = Join-Path $RootDir "cargo"
$TargetDir  = Join-Path $RootDir "target"
$CargoBin   = Join-Path $CargoHome "bin"
$LlvmMinGw  = Join-Path $RootDir "llvm-mingw\bin"

Write-Host "=== Configurando entorno aislado de Rust para Vox ===" -ForegroundColor Cyan
Write-Host "  Raíz única : $RootDir"
Write-Host "  RUSTUP_HOME: $RustupHome"
Write-Host "  CARGO_HOME : $CargoHome"
Write-Host "  TARGET_DIR : $TargetDir"
Write-Host "  LLVM-MINGW : $LlvmMinGw"

foreach ($dir in @($RootDir, $RustupHome, $CargoHome, $TargetDir)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

# Variables en la sesión actual
$env:RUSTUP_HOME      = $RustupHome
$env:CARGO_HOME       = $CargoHome
$env:CARGO_TARGET_DIR = $TargetDir

foreach ($binDir in @($LlvmMinGw, $CargoBin)) {
    if ($env:Path -notlike "*$binDir*") {
        $env:Path = "$binDir;$env:Path"
    }
}

if ($PersistUserEnv) {
    [Environment]::SetEnvironmentVariable("RUSTUP_HOME",      $RustupHome, "User")
    [Environment]::SetEnvironmentVariable("CARGO_HOME",       $CargoHome,  "User")
    [Environment]::SetEnvironmentVariable("CARGO_TARGET_DIR", $TargetDir,  "User")

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $prefix = $RootDir.TrimEnd('\') + '\'
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        # Limpia cualquier entrada vieja dentro de C:\VoxRust\ antes de registrar cargo\bin y llvm-mingw\bin
        $parts = @($userPath -split ';' | Where-Object {
            $_ -and (-not $_.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase))
        })
    }
    $parts = @($CargoBin, $LlvmMinGw) + $parts
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")
    Write-Host "[OK] Variables de entorno de usuario persistidas correctamente." -ForegroundColor Green
}

# Verificación de higiene: asegurar que no hay fugas en %USERPROFILE%
foreach ($legacy in @("$env:USERPROFILE\.cargo", "$env:USERPROFILE\.rustup")) {
    if (Test-Path $legacy) {
        Write-Warning "Se detectó una carpeta heredada en $legacy. Revisa disk-report.ps1."
    } else {
        Write-Host "[OK] Limpio (no existe): $legacy" -ForegroundColor DarkGreen
    }
}
