<#
.SYNOPSIS
    Audita el espacio exacto en disco usado por Rust y el proyecto Vox.
#>
[CmdletBinding()]
param(
    [string]$RustRoot = "C:\VoxRust"
)

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

function Get-DirStats {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return [PSCustomObject]@{ Exists = $false; Bytes = 0; Files = 0 }
    }
    $items = Get-ChildItem -Path $Path -Recurse -File -Force -ErrorAction SilentlyContinue
    $sum = ($items | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { $sum = 0 }
    $count = ($items | Measure-Object).Count
    return [PSCustomObject]@{ Exists = $true; Bytes = [int64]$sum; Files = $count }
}

function Format-Size {
    param([int64]$Bytes)
    if ($Bytes -ge 1GB) { return ("{0:N2} GB" -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ("{0:N1} MB" -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ("{0:N1} KB" -f ($Bytes / 1KB)) }
    return "$Bytes B"
}

$entries = @(
    @{ Name = "Compilaciones (CARGO_TARGET_DIR)"; Path = (Join-Path $RustRoot "target");           Category = "Rust Aislado" },
    @{ Name = "Caché Crates (CARGO_HOME)";        Path = (Join-Path $RustRoot "cargo");            Category = "Rust Aislado" },
    @{ Name = "Compilador (RUSTUP_HOME)";         Path = (Join-Path $RustRoot "rustup");           Category = "Rust Aislado" },
    @{ Name = "Linker/Clang Portable (llvm-mingw)"; Path = (Join-Path $RustRoot "llvm-mingw");     Category = "Rust Aislado" },
    @{ Name = "Fuga heredada (%USERPROFILE%\.cargo)";  Path = "$env:USERPROFILE\.cargo";           Category = "Verificación Fugas" },
    @{ Name = "Fuga heredada (%USERPROFILE%\.rustup)"; Path = "$env:USERPROFILE\.rustup";          Category = "Verificación Fugas" },
    @{ Name = "Fuga target local (Vox\target)";        Path = (Join-Path $RepoRoot "target");      Category = "Verificación Fugas" },
    @{ Name = "Datos juego portable (Vox\.vox-data)";  Path = (Join-Path $RepoRoot ".vox-data");   Category = "Proyecto Vox" },
    @{ Name = "Código fuente y assets (Vox)";          Path = $RepoRoot.Path;                      Category = "Proyecto Vox" },
    @{ Name = "AMD Vulkan Shader Cache";               Path = "$env:LOCALAPPDATA\AMD\VkCache";     Category = "Driver GPU" },
    @{ Name = "AMD DX12 Shader Cache";                 Path = "$env:LOCALAPPDATA\AMD\DxCache";     Category = "Driver GPU" }
)

Write-Host ""
Write-Host "================ REPORTE DE DISCO — PROYECTO VOX ================" -ForegroundColor Cyan

$rows = @()
[int64]$totalRust = 0

foreach ($e in $entries) {
    $st = Get-DirStats -Path $e.Path
    if ($e.Category -eq "Rust Aislado") { $totalRust += $st.Bytes }
    $rows += [PSCustomObject]@{
        Categoria = $e.Category
        Componente = $e.Name
        Estado = if ($st.Exists) { "Presente" } else { "No existe" }
        Archivos = $st.Files
        Tamano = Format-Size $st.Bytes
        Ruta = $e.Path
    }
}

$rows | Format-Table -AutoSize

Write-Host ("Total Rust aislado ({0}): {1}" -f $RustRoot, (Format-Size $totalRust)) -ForegroundColor Yellow

# Comprobar Visual Studio Build Tools si existe
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsPaths = & $vswhere -all -products * -property installationPath
    if ($vsPaths) {
        Write-Host ""
        Write-Host "Visual Studio / Build Tools detectado(s) (se desinstala desde Visual Studio Installer):" -ForegroundColor Magenta
        $vsPaths | ForEach-Object { Write-Host "  - $_" }
    }
} else {
    Write-Host "Visual Studio Build Tools: No instalado." -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "Variables de entorno activas:" -ForegroundColor Cyan
@("RUSTUP_HOME", "CARGO_HOME", "CARGO_TARGET_DIR") | ForEach-Object {
    $u = [Environment]::GetEnvironmentVariable($_, "User")
    $p = [Environment]::GetEnvironmentVariable($_, "Process")
    Write-Host ("  {0,-18} User='{1}' | Sesión='{2}'" -f $_, $u, $p)
}
Write-Host ""
