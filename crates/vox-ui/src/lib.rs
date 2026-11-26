//! Estado de HUD pixel-art (hotbar de 9 espacios, velocidad m/s, buscador de materiales e iconos 3D).

pub use egui;
use serde::{Deserialize, Serialize};
use vox_render::CameraMode;
use vox_voxel::VoxelId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InventorySort {
    #[default]
    NameAZ,
    Category,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HudState {
    pub hotbar: [VoxelId; 9],
    pub selected_slot: usize,
    pub speed_mps: f32,
    pub camera_mode: CameraMode,
    pub inventory_open: bool,
    pub search_query: String,
    pub sort: InventorySort,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            hotbar: [
                VoxelId::STONE,
                VoxelId::GRASS,
                VoxelId::DIRT,
                VoxelId::BIRCH_LOG,
                VoxelId::LEAVES,
                VoxelId::WATER,
                VoxelId::GLOW_MUSHROOM,
                VoxelId::AIR,
                VoxelId::AIR,
            ],
            selected_slot: 0,
            speed_mps: 0.0,
            camera_mode: CameraMode::FirstPerson,
            inventory_open: false,
            search_query: String::new(),
            sort: InventorySort::NameAZ,
        }
    }
}

/// Convierte el albedo de un `VoxelId` a `egui::Color32` para swatches de hotbar e inventario.
#[inline]
pub fn voxel_swatch_color(id: VoxelId) -> egui::Color32 {
    let [r, g, b] = id.visual().albedo_rgb;
    egui::Color32::from_rgb(
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}
