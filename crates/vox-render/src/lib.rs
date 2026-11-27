//! Motor gráfico de Vox v2 (Backend Vulkan nativo vía `wgpu 24`).
//!
//! Pipeline sin parpadeos de calidad `@jj3maj`:
//! - Proyección Reversed-Z infinita + Frustum Culling por AABB de chunk.
//! - Atlas PBR `Texture2DArray` 16×16 de 83 capas con 5 niveles de mipmaps en espacio lineal y muestreo `textureSampleGrad`.
//! - Sombras solares Ray-Traced DDA sobre GPU Brickmap + sombras de nubes macro `16×16`.
//! - Iluminación Global en tiempo real mediante World-Space Cached Light Probes RTGI (`rtgi_probes.wgsl`).
//! - HDR `Rgba16Float` + MSAA configurable (`1x / 2x / 4x`) + Agua refractiva Beer-Lambert consciente de profundidad.
//! - Bloom físico de 4 niveles + AgX Filmic Tone Mapping + `egui-wgpu 0.31` + captura PNG.

pub mod camera;
pub mod lighting;
pub mod renderer;
pub mod shaders;
pub mod textures;

use std::fs::File;
use std::io::{self, BufWriter};
use std::path::Path;

pub use egui;
pub use egui_wgpu;
pub use renderer::{VoxRenderer, VoxRenderer as Renderer};
use serde::{Deserialize, Serialize};
use vox_core::{FrameStageTimings, GraphicsPreset};
use vox_voxel::VoxelId;

/// Recomienda un `GraphicsPreset` inicial según la GPU detectada (`wgpu::AdapterInfo`):
/// - GPUs integradas / software / virtuales -> `Low` (máxima fluidez universal en portátiles)
/// - GPUs dedicadas flagship (RTX 4080/4090/5080/5090, RX 7900 XTX/XT) -> `Ultra`
/// - GPUs dedicadas modernas y gama media/alta (incluida RX 9060 XT) -> `High`
pub fn recommended_preset_for_adapter(info: &wgpu::AdapterInfo) -> GraphicsPreset {
    match info.device_type {
        wgpu::DeviceType::IntegratedGpu
        | wgpu::DeviceType::Cpu
        | wgpu::DeviceType::VirtualGpu
        | wgpu::DeviceType::Other => GraphicsPreset::Low,
        wgpu::DeviceType::DiscreteGpu => {
            let upper = info.name.to_ascii_uppercase();
            let is_flagship = upper.contains("RTX 4090")
                || upper.contains("RTX 4080")
                || upper.contains("RTX 5090")
                || upper.contains("RTX 5080")
                || upper.contains("RX 7900");
            if is_flagship {
                GraphicsPreset::Ultra
            } else {
                GraphicsPreset::High
            }
        }
    }
}

/// Modo de cámara soportado por el motor (Primera Persona + Isométrico estilo `@jj3maj`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CameraMode {
    #[default]
    FirstPerson,
    Isometric,
}

/// Configuración del sistema de Light Probes RTGI en espacio de mundo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeGiConfig {
    /// Número de cascadas espaciales de probes alrededor del jugador.
    pub cascades: u32,
    /// Máximo de probes `stale` (por cambios de voxels) recalculadas por frame.
    pub max_stale_updates_per_frame: u32,
    /// Presupuesto de probes actualizadas por rotación (luces dinámicas / ciclo solar).
    pub round_robin_budget_per_frame: u32,
    /// Rayos DDA trazados por actualización de probe.
    pub rays_per_probe: u32,
}

impl Default for ProbeGiConfig {
    fn default() -> Self {
        Self {
            cascades: 3,
            max_stale_updates_per_frame: 128,
            round_robin_budget_per_frame: 64,
            rays_per_probe: 40,
        }
    }
}

/// Configuración principal del pipeline gráfico.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderConfig {
    pub prefer_vulkan_backend: bool,
    pub vsync: bool,
    pub render_scale: f32,
    pub cloud_voxel_scale: u32,
    pub probe_gi: ProbeGiConfig,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            prefer_vulkan_backend: true,
            vsync: false,
            render_scale: 1.0,
            cloud_voxel_scale: 16,
            probe_gi: ProbeGiConfig::default(),
        }
    }
}

/// Estado del bloque sostenido en primera persona (viewmodel en esquina inferior derecha).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewmodelState {
    pub voxel: VoxelId,
    pub swing: f32,
    pub bob_offset: [f32; 2],
    pub visible: bool,
}

impl Default for ViewmodelState {
    fn default() -> Self {
        Self {
            voxel: VoxelId::STONE,
            swing: 0.0,
            bob_offset: [0.0, 0.0],
            visible: false,
        }
    }
}

/// Métricas de rendimiento por frame para el overlay de diagnóstico.
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStats {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub visible_chunks: u32,
    pub drawn_quads: u64,
    pub probes_updated_this_frame: u32,
    pub loaded_chunks: u32,
    pub timings: FrameStageTimings,
}

/// Escribe un buffer RGBA8 (`width × height × 4` bytes) a un archivo PNG.
/// Utilizado por las capturas `F2` y por el modo automatizado `--capture-shots`.
pub fn write_rgba8_png(path: impl AsRef<Path>, width: u32, height: u32, rgba: &[u8]) -> io::Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PNG dimensions overflow"))?;
    if rgba.len() != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("RGBA buffer length {} != expected {}", rgba.len(), expected),
        ));
    }

    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder.write_header().map_err(io::Error::other)?;
    png_writer.write_image_data(rgba).map_err(io::Error::other)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_rgba8_png_creates_valid_png_file() {
        let out = std::env::temp_dir().join(format!("vox_render_test_{}.png", std::process::id()));
        let pixels = [
            255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        write_rgba8_png(&out, 2, 2, &pixels).expect("write test png");
        let bytes = std::fs::read(&out).expect("read test png");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn recommended_preset_matches_gpu_tier() {
        let make = |name: &str, device_type: wgpu::DeviceType| wgpu::AdapterInfo {
            name: name.to_string(),
            vendor: 0,
            device: 0,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert_eq!(
            recommended_preset_for_adapter(&make("Intel(R) Iris(R) Xe Graphics", wgpu::DeviceType::IntegratedGpu)),
            GraphicsPreset::Low
        );
        assert_eq!(
            recommended_preset_for_adapter(&make("Microsoft Basic Render Driver", wgpu::DeviceType::Cpu)),
            GraphicsPreset::Low
        );
        assert_eq!(
            recommended_preset_for_adapter(&make("AMD Radeon RX 9060 XT", wgpu::DeviceType::DiscreteGpu)),
            GraphicsPreset::High
        );
        assert_eq!(
            recommended_preset_for_adapter(&make("NVIDIA GeForce RTX 4090", wgpu::DeviceType::DiscreteGpu)),
            GraphicsPreset::Ultra
        );
    }
}
