//! Modular WGSL shader composition & live hot-reload built on `naga_oil 0.17` + `naga 24`.
//!
//! Composes all Vox Engine v4 shaders against shared `#define_import_path` modules:
//! - `vox::atmosphere` (`shaders/common/atmosphere.wgsl`)
//! - `vox::brickmap_dda` (`shaders/common/brickmap_dda.wgsl`)
//! - `vox::tonemap` (`shaders/common/tonemap.wgsl`)

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Maximum allowed size of an individual on-disk `.wgsl` file loaded during `F5` hot-reload (2 MiB).
pub const MAX_WGSL_FILE_BYTES: u64 = 2 * 1024 * 1024;

use naga::back::wgsl::{WriterFlags, write_string};
use naga::valid::{Capabilities, ValidationFlags, Validator};
pub use naga_oil::compose::ShaderDefValue;
use naga_oil::compose::{
    ComposableModuleDescriptor, Composer, ComposerError, NagaModuleDescriptor,
};

const EMBED_COMMON_ATMOSPHERE: &str = include_str!("shaders/common/atmosphere.wgsl");
const EMBED_COMMON_BRICKMAP_DDA: &str = include_str!("shaders/common/brickmap_dda.wgsl");
const EMBED_COMMON_TONEMAP: &str = include_str!("shaders/common/tonemap.wgsl");

const EMBED_DEPTH_PREPASS: &str = include_str!("shaders/depth_prepass.wgsl");
const EMBED_SKY: &str = include_str!("shaders/sky.wgsl");
const EMBED_VOXEL: &str = include_str!("shaders/voxel.wgsl");
const EMBED_TRANSLUCENT: &str = include_str!("shaders/translucent.wgsl");
const EMBED_WATER: &str = include_str!("shaders/water.wgsl");
const EMBED_CLOUDS: &str = include_str!("shaders/clouds.wgsl");
const EMBED_RTGI_PROBES: &str = include_str!("shaders/rtgi_probes.wgsl");
const EMBED_VOLUMETRIC: &str = include_str!("shaders/volumetric.wgsl");
const EMBED_MOBS: &str = include_str!("shaders/mobs.wgsl");
const EMBED_PARTICLES: &str = include_str!("shaders/particles.wgsl");
const EMBED_LINES: &str = include_str!("shaders/lines.wgsl");
const EMBED_DEPTH_RESOLVE: &str = include_str!("shaders/depth_resolve.wgsl");
const EMBED_BLOOM: &str = include_str!("shaders/bloom.wgsl");
const EMBED_POST: &str = include_str!("shaders/post.wgsl");

/// Complete set of composed, naga-validated WGSL shader sources for all Vox v4 GPU pipelines.
#[derive(Debug, Clone)]
pub struct ComposedShaderSet {
    pub depth_prepass: String,
    pub sky: String,
    pub voxel: String,
    pub translucent: String,
    pub water: String,
    pub clouds: String,
    pub rtgi_probes: String,
    pub volumetric: String,
    pub mobs: String,
    pub particles: String,
    pub lines: String,
    pub depth_resolve: String,
    pub bloom: String,
    pub post: String,
}

impl ComposedShaderSet {
    /// Total number of composed pipeline shader modules in this set.
    pub const SHADER_COUNT: usize = 14;
}

/// Composes a modular WGSL shader against optional `#define_import_path` library modules and
/// `#ifdef` shader definitions, returning a compiled `naga::Module`.
pub fn compose_naga_module(
    entry_path: &str,
    entry_source: &str,
    modules: &[(&str, &str)],
    shader_defs: &HashMap<String, ShaderDefValue>,
) -> Result<naga::Module, String> {
    let mut composer = Composer::default();
    for &(path, source) in modules {
        composer
            .add_composable_module(ComposableModuleDescriptor {
                source,
                file_path: path,
                shader_defs: shader_defs.clone(),
                ..Default::default()
            })
            .map_err(|err| format_composer_error(path, &err))?;
    }

    composer
        .make_naga_module(NagaModuleDescriptor {
            source: entry_source,
            file_path: entry_path,
            shader_defs: shader_defs.clone(),
            ..Default::default()
        })
        .map_err(|err| format_composer_error(entry_path, &err))
}

/// Composes a modular WGSL shader, validates it with `naga 24`, and emits final WGSL text
/// ready for `wgpu::ShaderSource::Wgsl`.
pub fn compose_wgsl(
    entry_path: &str,
    entry_source: &str,
    modules: &[(&str, &str)],
    shader_defs: &HashMap<String, ShaderDefValue>,
) -> Result<String, String> {
    let naga_module = compose_naga_module(entry_path, entry_source, modules, shader_defs)?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&naga_module)
        .map_err(|err| format!("naga validation error in {entry_path}: {err}"))?;

    write_string(&naga_module, &info, WriterFlags::empty())
        .map_err(|err| format!("wgsl emit error in {entry_path}: {err}"))
}

/// Composes and validates ALL 14 Vox Engine v4 shaders with `naga_oil` + `naga 24`.
///
/// When `load_from_disk` is `true` (used by `F5` live hot-reload), shader files are read from
/// `crates/vox-render/src/shaders/` on disk if present, falling back cleanly to embedded sources.
pub fn compose_all_shaders(load_from_disk: bool) -> Result<ComposedShaderSet, String> {
    let disk_root = if load_from_disk {
        find_shader_disk_root()
    } else {
        None
    };
    compose_all_shaders_from_root(disk_root.as_deref())
}

/// Composes all 14 shaders reading overrides from an explicit `disk_root` directory if supplied.
pub fn compose_all_shaders_from_root(disk_root: Option<&Path>) -> Result<ComposedShaderSet, String> {
    let load = |rel: &str, embedded: &'static str| -> Result<String, String> {
        if let Some(root) = disk_root {
            let candidate = root.join(rel);
            if candidate.is_file() {
                let meta = std::fs::metadata(&candidate)
                    .map_err(|e| format!("failed stat shader {}: {e}", candidate.display()))?;
                if meta.len() > MAX_WGSL_FILE_BYTES {
                    return Err(format!(
                        "shader {} exceeds {} byte limit ({} bytes)",
                        candidate.display(),
                        MAX_WGSL_FILE_BYTES,
                        meta.len()
                    ));
                }
                let file = std::fs::File::open(&candidate)
                    .map_err(|e| format!("failed opening shader {}: {e}", candidate.display()))?;
                let mut bytes = Vec::with_capacity(meta.len().min(MAX_WGSL_FILE_BYTES) as usize);
                file.take(MAX_WGSL_FILE_BYTES + 1)
                    .read_to_end(&mut bytes)
                    .map_err(|e| format!("failed reading shader {}: {e}", candidate.display()))?;
                if bytes.len() as u64 > MAX_WGSL_FILE_BYTES {
                    return Err(format!(
                        "shader {} exceeds {} byte limit",
                        candidate.display(),
                        MAX_WGSL_FILE_BYTES
                    ));
                }
                return String::from_utf8(bytes)
                    .map_err(|e| format!("invalid UTF-8 in shader {}: {e}", candidate.display()));
            }
        }
        Ok(embedded.to_string())
    };

    let atm_src = load("common/atmosphere.wgsl", EMBED_COMMON_ATMOSPHERE)?;
    let dda_src = load("common/brickmap_dda.wgsl", EMBED_COMMON_BRICKMAP_DDA)?;
    let tone_src = load("common/tonemap.wgsl", EMBED_COMMON_TONEMAP)?;

    let empty_defs = HashMap::new();
    let mut group1_defs = HashMap::new();
    group1_defs.insert("BRICKMAP_GROUP_1".to_string(), ShaderDefValue::Bool(true));

    let mut compute_defs = HashMap::new();
    compute_defs.insert("BRICKMAP_COMPUTE".to_string(), ShaderDefValue::Bool(true));

    let mod_atm = [("common/atmosphere.wgsl", atm_src.as_str())];
    let mod_atm_dda = [
        ("common/atmosphere.wgsl", atm_src.as_str()),
        ("common/brickmap_dda.wgsl", dda_src.as_str()),
    ];
    let mod_tone = [("common/tonemap.wgsl", tone_src.as_str())];

    let depth_prepass_src = load("depth_prepass.wgsl", EMBED_DEPTH_PREPASS)?;
    let sky_src = load("sky.wgsl", EMBED_SKY)?;
    let voxel_src = load("voxel.wgsl", EMBED_VOXEL)?;
    let translucent_src = load("translucent.wgsl", EMBED_TRANSLUCENT)?;
    let water_src = load("water.wgsl", EMBED_WATER)?;
    let clouds_src = load("clouds.wgsl", EMBED_CLOUDS)?;
    let rtgi_src = load("rtgi_probes.wgsl", EMBED_RTGI_PROBES)?;
    let volumetric_src = load("volumetric.wgsl", EMBED_VOLUMETRIC)?;
    let mobs_src = load("mobs.wgsl", EMBED_MOBS)?;
    let particles_src = load("particles.wgsl", EMBED_PARTICLES)?;
    let lines_src = load("lines.wgsl", EMBED_LINES)?;
    let depth_resolve_src = load("depth_resolve.wgsl", EMBED_DEPTH_RESOLVE)?;
    let bloom_src = load("bloom.wgsl", EMBED_BLOOM)?;
    let post_src = load("post.wgsl", EMBED_POST)?;

    Ok(ComposedShaderSet {
        depth_prepass: compose_wgsl("depth_prepass.wgsl", &depth_prepass_src, &mod_atm, &empty_defs)?,
        sky: compose_wgsl("sky.wgsl", &sky_src, &mod_atm, &empty_defs)?,
        voxel: compose_wgsl("voxel.wgsl", &voxel_src, &mod_atm_dda, &empty_defs)?,
        translucent: compose_wgsl("translucent.wgsl", &translucent_src, &mod_atm_dda, &empty_defs)?,
        water: compose_wgsl("water.wgsl", &water_src, &mod_atm_dda, &empty_defs)?,
        clouds: compose_wgsl("clouds.wgsl", &clouds_src, &mod_atm, &empty_defs)?,
        rtgi_probes: compose_wgsl("rtgi_probes.wgsl", &rtgi_src, &mod_atm_dda, &compute_defs)?,
        volumetric: compose_wgsl("volumetric.wgsl", &volumetric_src, &mod_atm_dda, &group1_defs)?,
        mobs: compose_wgsl("mobs.wgsl", &mobs_src, &mod_atm_dda, &group1_defs)?,
        particles: compose_wgsl("particles.wgsl", &particles_src, &mod_atm, &empty_defs)?,
        lines: compose_wgsl("lines.wgsl", &lines_src, &mod_atm, &empty_defs)?,
        depth_resolve: compose_wgsl("depth_resolve.wgsl", &depth_resolve_src, &[], &empty_defs)?,
        bloom: compose_wgsl("bloom.wgsl", &bloom_src, &[], &empty_defs)?,
        post: compose_wgsl("post.wgsl", &post_src, &mod_tone, &empty_defs)?,
    })
}

/// Composes only the RTGI compute shader (`rtgi_probes.wgsl`) from embedded sources.
pub fn compose_rtgi_compute_embedded() -> Result<String, String> {
    let mut compute_defs = HashMap::new();
    compute_defs.insert("BRICKMAP_COMPUTE".to_string(), ShaderDefValue::Bool(true));
    compose_wgsl(
        "rtgi_probes.wgsl",
        EMBED_RTGI_PROBES,
        &[
            ("common/atmosphere.wgsl", EMBED_COMMON_ATMOSPHERE),
            ("common/brickmap_dda.wgsl", EMBED_COMMON_BRICKMAP_DDA),
        ],
        &compute_defs,
    )
}

fn find_shader_disk_root() -> Option<PathBuf> {
    let workspace_rel = PathBuf::from("crates/vox-render/src/shaders");
    if workspace_rel.is_dir() {
        return Some(workspace_rel);
    }
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    if manifest_rel.is_dir() {
        return Some(manifest_rel);
    }
    None
}

fn format_composer_error(path: &str, err: &ComposerError) -> String {
    format!("naga_oil compose error in {path}: {err:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_wgsl_resolves_imports_and_shader_defs() {
        let common_src = r#"
#define_import_path vox::common

fn tint_color(c: vec3<f32>) -> vec3<f32> {
    return c * 0.5;
}
"#;
        let entry_src = r#"
#import vox::common::tint_color

@fragment
fn fs_main() -> @location(0) vec4<f32> {
#ifdef BOOST
    let c = tint_color(vec3<f32>(1.0, 0.5, 0.25)) * 2.0;
#else
    let c = tint_color(vec3<f32>(1.0, 0.5, 0.25));
#endif
    return vec4<f32>(c, 1.0);
}
"#;
        let mut defs = HashMap::new();
        defs.insert("BOOST".to_string(), ShaderDefValue::Bool(true));

        let wgsl = compose_wgsl(
            "test_entry.wgsl",
            entry_src,
            &[("common.wgsl", common_src)],
            &defs,
        )
        .expect("compose modular wgsl");
        assert!(wgsl.contains("fs_main"));
        assert!(wgsl.contains("tint_color"));
    }

    #[test]
    fn all_v4_shaders_compose_and_validate_with_naga_oil() {
        let set = compose_all_shaders(false).expect("compose all embedded v4 shaders");
        assert!(set.sky.contains("fs_main"));
        assert!(set.voxel.contains("fs_main"));
        assert!(set.voxel.contains("fs_flora"));
        assert!(set.translucent.contains("fs_main"));
        assert!(set.water.contains("fs_main"));
        assert!(set.water.contains("fs_low"));
        assert!(set.rtgi_probes.contains("cs_update_probes"));
        assert!(set.volumetric.contains("fs_main"));
        assert!(set.mobs.contains("vs_mob"));
        assert!(set.mobs.contains("fs_mob"));
        assert!(set.mobs.contains("vs_viewmodel"));
        assert!(set.mobs.contains("fs_viewmodel"));
        assert!(set.mobs.contains("vs_crack"));
        assert!(set.mobs.contains("fs_crack"));
        assert!(set.particles.contains("vs_main"));
        assert!(set.particles.contains("fs_main"));
        assert!(set.post.contains("fs_main"));
        assert!(set.clouds.contains("fs_main"));
        assert!(set.depth_prepass.contains("vs_main"));
        assert!(set.lines.contains("fs_main"));
        assert!(set.depth_resolve.contains("fs_main"));
        assert!(set.bloom.contains("fs_prefilter"));

        // Also validate hot-reload from disk directory directly
        let disk_set = compose_all_shaders(true).expect("compose all v4 shaders from disk");
        assert!(!disk_set.post.is_empty());
    }

    #[test]
    fn invalid_disk_shader_returns_clean_error_without_panic() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_shader_reload_err_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp shader dir");
        std::fs::write(tmp.join("sky.wgsl"), "@fragment fn broken( { ???").expect("write bad wgsl");

        let res = compose_all_shaders_from_root(Some(&tmp));
        assert!(res.is_err(), "broken WGSL on disk must return Err");
        let err_msg = res.unwrap_err();
        assert!(
            err_msg.contains("sky.wgsl"),
            "error should identify failing shader file, got: {err_msg}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn oversized_disk_shader_is_rejected_cleanly() {
        let tmp = std::env::temp_dir().join(format!(
            "vox_shader_reload_oversize_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp shader dir");
        let huge = vec![b' '; (MAX_WGSL_FILE_BYTES as usize) + 64];
        std::fs::write(tmp.join("sky.wgsl"), &huge).expect("write oversized wgsl");

        let res = compose_all_shaders_from_root(Some(&tmp));
        assert!(res.is_err(), "oversized WGSL on disk must be rejected");
        let err_msg = res.unwrap_err();
        assert!(
            err_msg.contains("byte limit"),
            "error should report byte limit, got: {err_msg}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
