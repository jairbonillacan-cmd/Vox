//! Modular WGSL shader composition built on `naga_oil` + `naga 24`.
//!
//! Enables `#define_import_path`, `#import`, and `#ifdef` across Vox v4 shaders while keeping
//! WGSL source strings directly compatible with `wgpu::ShaderSource::Wgsl`.

use std::collections::HashMap;

use naga::back::wgsl::{WriterFlags, write_string};
use naga::valid::{Capabilities, ValidationFlags, Validator};
pub use naga_oil::compose::ShaderDefValue;
use naga_oil::compose::{
    ComposableModuleDescriptor, Composer, ComposerError, NagaModuleDescriptor,
};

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
}
