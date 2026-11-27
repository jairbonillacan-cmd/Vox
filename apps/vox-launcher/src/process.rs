//! Detección endurecida del binario `vox-client.exe` y ejecución directa sin shell
//! con captura en vivo de stdout/stderr.

use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::time::Instant;

use vox_core::WorldLaunchArgs;

use crate::worlds::validate_world_name;

const EXPECTED_CLIENT_FILENAME: &str = "vox-client.exe";

/// Formatea una ruta para visualización limpia en UI y consola eliminando el prefijo verbatim
/// de Windows (`\\?\` o `\\?\UNC\`) sin alterar jamás la ruta canónica interna.
pub fn display_clean_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw.into_owned()
    }
}

/// Ubicación resuelta y verificada de `vox-client.exe`.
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

/// Devuelve la lista blanca de directorios permitidos para localizar `vox-client.exe`
/// (`CARGO_TARGET_DIR/{release,debug}`, `<rust_root>/target/{release,debug}` y hermano del launcher).
pub fn allowed_client_dirs(rust_root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(target_env) = std::env::var("CARGO_TARGET_DIR") {
        let env_path = PathBuf::from(target_env);
        dirs.push(env_path.join("release"));
        dirs.push(env_path.join("debug"));
    }
    let rust_target = rust_root.join("target");
    dirs.push(rust_target.join("release"));
    dirs.push(rust_target.join("debug"));
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.to_path_buf());
    }
    dirs
}

/// Verifica y canonicaliza un candidato a `vox-client.exe`:
/// 1. Debe existir y ser un archivo regular (`is_file()`).
/// 2. Su nombre final canonicalizado debe coincidir exactamente con `vox-client.exe` (sin distinguir mayúsculas).
/// 3. Su directorio padre canonicalizado debe pertenecer estrictamente a `allowed_dirs`.
pub fn validate_client_binary_path(
    candidate: &Path,
    allowed_dirs: &[PathBuf],
) -> io::Result<PathBuf> {
    if !candidate.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "El ejecutable vox-client.exe no existe o no es un archivo regular.",
        ));
    }
    let canonical = std::fs::canonicalize(candidate)?;
    if !canonical.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "La ruta canonicalizada no corresponde a un archivo.",
        ));
    }
    let file_name = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Nombre de archivo de ejecutable inválido.",
            )
        })?;
    if !file_name.eq_ignore_ascii_case(EXPECTED_CLIENT_FILENAME) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "Se rechazó ejecutar '{file_name}': solo se permite {EXPECTED_CLIENT_FILENAME}."
            ),
        ));
    }

    let parent = canonical.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "El ejecutable no tiene directorio padre válido.",
        )
    })?;
    let parent_allowed = allowed_dirs.iter().any(|dir| {
        std::fs::canonicalize(dir)
            .map(|allowed| allowed == parent)
            .unwrap_or(false)
    });
    if !parent_allowed {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "vox-client.exe está fuera de los directorios de destino permitidos.",
        ));
    }

    Ok(canonical)
}

/// Valida y construye la lista estrictamente saneada de argumentos CLI para `Command::args`.
pub fn build_sanitized_cli_args(launch_args: &WorldLaunchArgs) -> io::Result<Vec<String>> {
    let world_trimmed = launch_args.world_name.trim();
    if world_trimmed.starts_with('-') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "El nombre del mundo no puede comenzar con '-'.",
        ));
    }
    validate_world_name(world_trimmed)
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;

    let profile = launch_args.profile_name.trim();
    if profile.is_empty()
        || profile.chars().count() > 48
        || profile.starts_with('-')
        || profile.chars().any(char::is_control)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Nombre de perfil gráfico inválido en argumentos de lanzamiento.",
        ));
    }

    let mut sanitized = launch_args.clone();
    sanitized.profile_name = profile.to_string();
    sanitized.world_name = world_trimmed.to_string();

    let cli_args = sanitized.to_cli_args();
    if cli_args
        .iter()
        .any(|arg| arg.is_empty() || arg.chars().any(char::is_control))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Se detectaron caracteres de control no permitidos en argumentos CLI.",
        ));
    }
    // Defensa en profundidad: ningún valor de flag (posiciones impares) puede comenzar con '-'
    for [_, val] in cli_args.as_chunks::<2>().0 {
        if val.starts_with('-') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Se rechazó un valor CLI que inicia con '-'.",
            ));
        }
    }
    Ok(cli_args)
}

/// Busca `vox-client.exe` priorizando `release`, luego `debug` en `C:\VoxRust\target`,
/// y por último un ejecutable hermano junto a `vox-launcher.exe`, validando cada candidato.
pub fn locate_vox_client(rust_root: &Path) -> Option<ClientBinaryLocation> {
    let allowed_dirs = allowed_client_dirs(rust_root);
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();

    if let Ok(target_env) = std::env::var("CARGO_TARGET_DIR") {
        let env_path = PathBuf::from(target_env);
        candidates.push((
            env_path.join("release").join(EXPECTED_CLIENT_FILENAME),
            "Release",
        ));
        candidates.push((
            env_path.join("debug").join(EXPECTED_CLIENT_FILENAME),
            "Debug",
        ));
    }

    let rust_target = rust_root.join("target");
    candidates.push((
        rust_target.join("release").join(EXPECTED_CLIENT_FILENAME),
        "Release",
    ));
    candidates.push((
        rust_target.join("debug").join(EXPECTED_CLIENT_FILENAME),
        "Debug",
    ));

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push((dir.join(EXPECTED_CLIENT_FILENAME), "Sibling"));
    }

    for (path, build_kind) in candidates {
        if let Ok(canonical) = validate_client_binary_path(&path, &allowed_dirs) {
            return Some(ClientBinaryLocation {
                path: canonical,
                build_kind,
            });
        }
    }
    None
}

/// Lanza `vox-client.exe` directamente (sin shell ni `cmd.exe`) tras canonicalizar el binario
/// y sanear todos los argumentos de `WorldLaunchArgs`.
pub fn spawn_vox_client(
    binary: &Path,
    rust_root: &Path,
    working_dir: &Path,
    launch_args: &WorldLaunchArgs,
    log_tx: Sender<LogLine>,
    app_start: Instant,
) -> io::Result<RunningClient> {
    let allowed_dirs = allowed_client_dirs(rust_root);
    let canonical_exe = validate_client_binary_path(binary, &allowed_dirs)?;
    if !working_dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "El directorio de trabajo del proyecto no existe.",
        ));
    }
    let cli_args = build_sanitized_cli_args(launch_args)?;

    // Ejecución directa sin intermediación de shell ni interpolación de comandos
    let mut child = Command::new(&canonical_exe)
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
            display_clean_path(&canonical_exe),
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
