//! Motor gráfico de Vox (Backend Vulkan nativo vía `wgpu`).
//! Hito 1: Cielo atmosférico Rayleigh/Mie, Binary Greedy Meshing `64³`,
//! `Texture2DArray` 16×16 pixel-art, agua Fresnel, nubes voxel `16×16` y cámara dual FPS/Isométrica.

pub mod camera;
pub mod renderer;
pub mod textures;

use serde::{Deserialize, Serialize};

/// Modo de cámara soportado por el motor (Primera Persona + Isométrico estilo `@jj3maj`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CameraMode {
    #[default]
    FirstPerson,
    Isometric,
}

/// Configuración del sistema de Light Probes RTGI en espacio de mundo (Hito 2).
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
            rays_per_probe: 64,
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

/// Métricas de rendimiento por frame para el overlay de diagnóstico.
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStats {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub visible_chunks: u32,
    pub drawn_quads: u64,
    pub probes_updated_this_frame: u32,
}
