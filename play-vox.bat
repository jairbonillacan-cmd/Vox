@echo off
cd /d "%~dp0"
if exist "C:\VoxRust\target\debug\vox-client.exe" (
    "C:\VoxRust\target\debug\vox-client.exe" %*
) else (
    echo Compilando Vox Client...
    set "RUSTUP_HOME=C:\VoxRust\rustup"
    set "CARGO_HOME=C:\VoxRust\cargo"
    set "CARGO_TARGET_DIR=C:\VoxRust\target"
    set "PATH=C:\VoxRust\cargo\bin;C:\VoxRust\llvm-mingw\bin;%PATH%"
    cargo run -p vox-client -- %*
)
if errorlevel 1 pause
