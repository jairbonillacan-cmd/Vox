//! Interfaz gráfica in-game de Vox Engine v2 sobre `egui 0.31`:
//! - Tema dark-glass coherente (`apply_vox_theme`)
//! - HUD jugable (mira central, píldora superior izquierda, hotbar de 9 espacios)
//! - Ventana modal `ESC` de Pausa y Ajustes (4 pestañas + teletransporte a 24 biomas)
//! - Inventario buscable (`E` / `Tab`) con los 70 materiales colocables

pub mod hud;
pub mod inventory;
pub mod settings_menu;
pub mod theme;

pub use egui;
pub use hud::draw_hud;
pub use inventory::{draw_inventory_modal, filtered_materials};
pub use settings_menu::{
    SettingsTab, draw_graphics_settings_editor, draw_settings_modal, parse_seed_or_hash,
};
pub use theme::{VoxPalette, apply_vox_theme};

use serde::{Deserialize, Serialize};
use vox_core::{BiomeId, GameSettings};
use vox_render::CameraMode;
use vox_voxel::VoxelId;

/// Criterio de ordenación del inventario de materiales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InventorySort {
    #[default]
    NameAZ,
    Category,
}

/// Acciones emitidas por la UI in-game hacia `vox-client`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction {
    ResumeGame,
    SettingsChanged,
    TeleportToBiome(BiomeId),
    RegenerateSeed(u64),
    SaveWorld,
    TakeScreenshot,
    ToggleCameraMode,
    ToggleWalkMode,
    QuitToDesktop,
}

/// Telemetría y estado de mundo pasados cada frame desde `vox-client` hacia `draw_game_ui`.
#[derive(Debug, Clone)]
pub struct UiTelemetry {
    pub fps: f32,
    pub frame_time_ms: f32,
    pub frame_history: Vec<f32>,
    pub gpu_name: String,
    pub gpu_backend: String,
    pub loaded_chunks: u32,
    pub visible_chunks: u32,
    pub drawn_quads: u64,
    pub probes_updated: u32,
    pub player_pos: [f32; 3],
    pub speed_mps: f32,
    pub current_biome: BiomeId,
    pub target_voxel: Option<VoxelId>,
    pub walk_mode: bool,
    pub grapple_active: bool,
    pub cave_enclosure: f32,
    pub world_name: String,
    pub world_seed: u64,
}

impl Default for UiTelemetry {
    fn default() -> Self {
        Self {
            fps: 0.0,
            frame_time_ms: 0.0,
            frame_history: Vec::new(),
            gpu_name: "Unknown GPU".to_string(),
            gpu_backend: "Vulkan".to_string(),
            loaded_chunks: 0,
            visible_chunks: 0,
            drawn_quads: 0,
            probes_updated: 0,
            player_pos: [0.0, 0.0, 0.0],
            speed_mps: 0.0,
            current_biome: BiomeId::BirchWhisperForest,
            target_voxel: None,
            walk_mode: true,
            grapple_active: false,
            cave_enclosure: 0.0,
            world_name: "vox-world".to_string(),
            world_seed: 2026,
        }
    }
}

/// Estado persistente del HUD, inventario y menú de pausa in-game.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HudState {
    pub hotbar: [VoxelId; 9],
    pub selected_slot: usize,
    pub speed_mps: f32,
    pub camera_mode: CameraMode,
    pub inventory_open: bool,
    pub pause_open: bool,
    pub settings_tab: SettingsTab,
    pub search_query: String,
    pub sort: InventorySort,
    pub biome_search: String,
    pub biome_category_filter: String,
    pub pending_world_name: String,
    pub pending_seed_text: String,
    #[serde(skip)]
    pub seed_initialized: bool,
    #[serde(skip)]
    pub theme_applied: bool,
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
                VoxelId::LANTERN_WARM,
                VoxelId::RUIN_BRICK,
            ],
            selected_slot: 0,
            speed_mps: 0.0,
            camera_mode: CameraMode::FirstPerson,
            inventory_open: false,
            pause_open: false,
            settings_tab: SettingsTab::Graphics,
            search_query: String::new(),
            sort: InventorySort::NameAZ,
            biome_search: String::new(),
            biome_category_filter: String::new(),
            pending_world_name: "vox-world".to_string(),
            pending_seed_text: "2026".to_string(),
            seed_initialized: false,
            theme_applied: false,
        }
    }
}

impl HudState {
    /// Material actualmente equipado en el espacio activo de la hotbar.
    #[inline]
    pub fn selected_voxel(&self) -> VoxelId {
        self.hotbar[self.selected_slot.min(8)]
    }

    /// Selecciona un espacio de la hotbar (`0..9`).
    #[inline]
    pub fn select_slot(&mut self, slot: usize) {
        self.selected_slot = slot.min(8);
    }

    /// Desplaza el espacio activo de la hotbar de forma cíclica con la rueda del ratón.
    #[inline]
    pub fn scroll_hotbar(&mut self, delta: i32) {
        let next = (self.selected_slot as i32 + delta).rem_euclid(9);
        self.selected_slot = next as usize;
    }

    /// Asigna un material al espacio activo de la hotbar.
    #[inline]
    pub fn assign_active_slot(&mut self, voxel: VoxelId) {
        let idx = self.selected_slot.min(8);
        self.hotbar[idx] = voxel;
    }

    /// Devuelve `true` si algún modal (Pausa o Inventario) bloquea la captura del ratón.
    #[inline]
    pub fn is_modal_open(&self) -> bool {
        self.pause_open || self.inventory_open
    }

    /// Alterna la ventana de pausa (`ESC`), cerrando el inventario si estaba abierto.
    pub fn toggle_pause(&mut self) {
        if self.inventory_open {
            self.inventory_open = false;
            return;
        }
        self.pause_open = !self.pause_open;
    }

    /// Alterna el inventario (`E` / `Tab`).
    pub fn toggle_inventory(&mut self) {
        if self.pause_open {
            self.pause_open = false;
            self.inventory_open = true;
        } else {
            self.inventory_open = !self.inventory_open;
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

/// Punto de entrada único para renderizar toda la UI in-game en cada frame.
pub fn draw_game_ui(
    ctx: &egui::Context,
    hud: &mut HudState,
    settings: &mut GameSettings,
    telemetry: &UiTelemetry,
) -> Vec<UiAction> {
    if !hud.theme_applied {
        apply_vox_theme(ctx);
        hud.theme_applied = true;
    }

    hud.speed_mps = telemetry.speed_mps;
    if !hud.seed_initialized {
        hud.pending_world_name = telemetry.world_name.clone();
        hud.pending_seed_text = telemetry.world_seed.to_string();
        hud.seed_initialized = true;
    }

    let mut actions = Vec::new();

    draw_hud(ctx, hud, settings, telemetry);

    if hud.pause_open {
        draw_settings_modal(ctx, hud, settings, telemetry, &mut actions);
    } else if hud.inventory_open {
        draw_inventory_modal(ctx, hud);
    }

    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_headless_frame(
        hud: &mut HudState,
        settings: &mut GameSettings,
        telemetry: &UiTelemetry,
    ) -> Vec<UiAction> {
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 860.0),
            )),
            ..Default::default()
        };
        let mut actions = Vec::new();
        let _output = ctx.run(raw_input, |ctx| {
            actions = draw_game_ui(ctx, hud, settings, telemetry);
        });
        actions
    }

    #[test]
    fn hud_hotbar_navigation_and_assignment_work() {
        let mut hud = HudState::default();
        assert_eq!(hud.selected_slot, 0);
        assert_eq!(hud.selected_voxel(), VoxelId::STONE);

        hud.scroll_hotbar(-1);
        assert_eq!(hud.selected_slot, 8);
        hud.scroll_hotbar(2);
        assert_eq!(hud.selected_slot, 1);

        hud.assign_active_slot(VoxelId::AMETHYST_CRYSTAL);
        assert_eq!(hud.selected_voxel(), VoxelId::AMETHYST_CRYSTAL);
        assert_eq!(hud.hotbar[1], VoxelId::AMETHYST_CRYSTAL);
    }

    #[test]
    fn filtered_materials_covers_all_70_placeable_blocks() {
        let all_az = filtered_materials("", InventorySort::NameAZ);
        assert_eq!(all_az.len(), 70);
        assert!(all_az.windows(2).all(|w| {
            w[0].visual().display_name <= w[1].visual().display_name
        }));

        let all_cat = filtered_materials("", InventorySort::Category);
        assert_eq!(all_cat.len(), 70);

        let glowing = filtered_materials("emissive", InventorySort::NameAZ);
        assert!(glowing.len() >= 5);
        assert!(glowing.iter().all(|v| v.is_emissive()));
    }

    #[test]
    fn draw_game_ui_renders_hud_inventory_and_all_settings_tabs_without_panic() {
        let mut settings = GameSettings::default();
        settings.gameplay.show_debug_hud = true;
        let telemetry = UiTelemetry {
            fps: 124.5,
            frame_time_ms: 8.03,
            frame_history: vec![7.8, 8.2, 8.0, 9.1, 7.9, 8.4],
            gpu_name: "AMD Radeon RX 9060 XT".to_string(),
            gpu_backend: "Vulkan".to_string(),
            loaded_chunks: 162,
            visible_chunks: 98,
            drawn_quads: 428_512,
            probes_updated: 128,
            player_pos: [12.4, 48.0, -33.2],
            speed_mps: 9.4,
            current_biome: BiomeId::BioluminescentMushroomForest,
            target_voxel: Some(VoxelId::GLOW_MUSHROOM_CYAN),
            walk_mode: true,
            grapple_active: true,
            cave_enclosure: 0.68,
            world_name: "emerald-test".to_string(),
            world_seed: 424242,
        };

        // 1. HUD only
        let mut hud = HudState::default();
        let actions = run_headless_frame(&mut hud, &mut settings, &telemetry);
        assert!(actions.is_empty());
        assert!(hud.theme_applied);
        assert_eq!(hud.pending_world_name, "emerald-test");
        assert_eq!(hud.pending_seed_text, "424242");

        // 2. Inventory modal
        hud.toggle_inventory();
        assert!(hud.inventory_open);
        hud.search_query = "mushroom".to_string();
        let _ = run_headless_frame(&mut hud, &mut settings, &telemetry);

        // 3. ESC Pause modal across all 4 tabs
        hud.inventory_open = false;
        hud.pause_open = true;
        for tab in SettingsTab::ALL {
            hud.settings_tab = tab;
            let _ = run_headless_frame(&mut hud, &mut settings, &telemetry);
        }
    }

    #[test]
    fn parse_seed_accepts_integers_and_strings_deterministically() {
        assert_eq!(parse_seed_or_hash("2026", 1), 2026);
        assert_eq!(parse_seed_or_hash("   ", 99), 99);
        let h1 = parse_seed_or_hash("birch-forest", 1);
        let h2 = parse_seed_or_hash("birch-forest", 1);
        assert_eq!(h1, h2);
        assert_ne!(h1, parse_seed_or_hash("alpine-peaks", 1));
    }

    #[test]
    fn voxel_swatch_color_maps_albedo_accurately() {
        let c = voxel_swatch_color(VoxelId::GLOW_MUSHROOM_CYAN);
        assert!(c.g() > 200 && c.b() > 200);
        let air = voxel_swatch_color(VoxelId::AIR);
        assert_eq!(air, egui::Color32::BLACK);
    }
}
