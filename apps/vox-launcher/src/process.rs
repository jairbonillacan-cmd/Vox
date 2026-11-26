//! Detección del binario `vox-client.exe` y ejecución asíncrona con captura en vivo de stdout/stderr.

use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::time::Instant;

use vox_core::WorldLaunchArgs;

/// Ubicación resuelta de `vox-client.exe`.
#[derive(Debug, Clone)]
pub struct ClientBinaryLocation {
    pub path: PathBuf,
    pub build_kind: &'static str,
}

/// Nivel de una línea de registro en la consola del Launcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    System,
    Stdout,
    Stderr,
    Error,
}

/// Línea capturada para la pestaña Consola / Logs.
#[derive(Debug, Clone)]
pub struct LogLine {
    pub elapsed_sec: f32,
    pub level: LogLevel,
    pub message: String,
}

/// Proceso activo de `vox-client`.
pub struct RunningClient {
    pub child: Child,
    pub pid: u32,
    pub world_name: String,
    pub started_at: Instant,
}

/// Busca `vox-client.exe` priorizando `release`, luego `debug` en `C:\VoxRust\target`,
/// y por último un ejecutable hermano junto a `vox-launcher.exe`.
pub fn locate_vox_client(rust_root: &Path) -> Option<ClientBinaryLocation> {
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();

    if let Ok(target_env) = std::env::var("CARGO_TARGET_DIR") {
        let env_path = PathBuf::from(target_env);
        candidates.push((env_path.join("release").join("vox-client.exe"), "Release"));
        candidates.push((env_path.join("debug").join("vox-client.exe"), "Debug"));
    }

    let rust_target = rust_root.join("target");
    candidates.push((rust_target.join("release").join("vox-client.exe"), "Release"));
    candidates.push((rust_target.join("debug").join("vox-client.exe"), "Debug"));

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push((dir.join("vox-client.exe"), "Sibling"));
    }

    for (path, build_kind) in candidates {
        if path.is_file() {
            return Some(ClientBinaryLocation { path, build_kind });
        }
    }
    None
}

/// Lanza `vox-client.exe` con los argumentos de `WorldLaunchArgs` y transmite su salida al canal.
pub fn spawn_vox_client(
    binary: &Path,
    working_dir: &Path,
    launch_args: &WorldLaunchArgs,
    log_tx: Sender<LogLine>,
    app_start: Instant,
) -> io::Result<RunningClient> {
    let cli_args = launch_args.to_cli_args();
    let mut child = Command::new(binary)
        .current_dir(working_dir)
        .args(&cli_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let pid = child.id();
    let _ = log_tx.send(LogLine {
        elapsed_sec: app_start.elapsed().as_secs_f32(),
        level: LogLevel::System,
        message: format!(
            "Iniciado {} (PID {pid}) con args: {}",
            binary.display(),
            cli_args.join(" ")
        ),
    });

    if let Some(stdout) = child.stdout.take() {
        let tx = log_tx.clone();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if tx
                    .send(LogLine {
                        elapsed_sec: app_start.elapsed().as_secs_f32(),
                        level: LogLevel::Stdout,
                        message: line,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
    }

    if let Some(stderr) = child.stderr.take() {
        let tx = log_tx;
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if tx
                    .send(LogLine {
                        elapsed_sec: app_start.elapsed().as_secs_f32(),
                        level: LogLevel::Stderr,
                        message: line,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
    }

    Ok(RunningClient {
        child,
        pid,
        world_name: launch_args.world_name.clone(),
        started_at: Instant::now(),
    })
}
