//! Interfaz gráfica artesanal de Vox Engine v4 sobre `egui 0.31`:
//! - Tema cálido de pasto de pradera (`#54b442 -> #3a8a2e`), musgo, nogal/roble tallado y piedra (`apply_vox_theme`)
//! - Sistema procedural de arte pixel-art e iconos 3D isométricos (`pixel_art`) para los 105 bloques colocables
//! - Widgets táctiles artesanales compartidos con `vox-launcher` (`widgets`, `draw_simple_quality_cards`)
//! - HUD minimalista e inmersivo (mira limpia, píldora discreta de bioma/dimensión/clima, banners de llegada,
//!   toasts de recarga `F5`, barras de perfilado CPU/GPU en `F3` y hotbar compacta `42px` de roble)
//! - Menú de Pausa `ESC` limpio en 2 pasos (`PauseView`: tarjeta `380px` -> Ajustes simples / Mundos y Biomas)
//! - Cofre de Bloques simplificado (`E` / `Tab`) con chips de categoría y los 105 iconos 3D reales

pub mod hud;
pub mod inventory;
pub mod pixel_art;
pub mod settings_menu;
pub mod theme;
pub mod widgets;

pub use egui;
pub use hud::draw_hud;
pub use inventory::{
    INVENTORY_CATEGORY_CHIPS, draw_inventory_modal, filtered_materials, filtered_materials_by_chip,
    material_matches_chip,
};
pub use pixel_art::{
    UiArtCache, build_grass_banner_image, build_grass_crest_image, build_voxel_icon_image,
    grass_banner_texture, grass_crest_texture, paint_voxel_icon, voxel_icon_texture,
};
pub use settings_menu::{
    PauseView, SettingsTab, draw_graphics_settings_editor, draw_quality_pill_bar,
    draw_settings_modal, draw_simple_quality_cards, parse_seed_or_hash, preset_friendly_label,
    simple_quality_label,
};
pub use theme::{
    VoxPalette, apply_vox_theme, dimension_accent_color, dimension_signature_voxel,
    dimension_subtitle_es, weather_accent_color, weather_short_label,
};
pub use widgets::{
    draw_carved_stone_card, draw_grass_crowned_panel, draw_grass_overhang_strip,
    draw_oak_timber_panel, draw_pixel_bevel_box, paint_pixel_sparkle, vox_back_button,
    vox_chip_button, vox_collapsible_header, vox_grass_button, vox_grass_button_sized,
    vox_nature_checkbox, vox_nature_slider, vox_nature_slider_sized, vox_nature_slider_u32,
    vox_section_header, vox_terracotta_button, vox_terracotta_button_sized, vox_wood_button,
    vox_wood_button_sized,
};

use serde::{Deserialize, Serialize};
use vox_core::{
    BiomeId, DimensionId, FrameStageTimings, GameSettings, WeatherKind, WeatherState,
};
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
    SwitchDimension(DimensionId),
    SetWeatherOverride(Option<WeatherKind>),
    ReloadShaders,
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
    pub pause_view: PauseView,
    pub advanced_settings_open: bool,
    pub settings_tab: SettingsTab,
    pub search_query: String,
    pub inventory_category: String,
    pub sort: InventorySort,
    pub biome_search: String,
    pub biome_category_filter: String,
    pub pending_world_name: String,
    pub pending_seed_text: String,
    pub active_dimension: DimensionId,
    pub active_weather: WeatherState,
    pub active_mobs: usize,
    pub stage_timings: FrameStageTimings,
    #[serde(skip)]
    pub portal_charge: f32,
    #[serde(skip)]
    pub toast_message: Option<(String, bool, f32)>,
    #[serde(skip)]
    pub dimension_banner: Option<(DimensionId, f32)>,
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
            pause_view: PauseView::Menu,
            advanced_settings_open: false,
            settings_tab: SettingsTab::Graphics,
            search_query: String::new(),
            inventory_category: String::new(),
            sort: InventorySort::NameAZ,
            biome_search: String::new(),
            biome_category_filter: String::new(),
            pending_world_name: "vox-world".to_string(),
            pending_seed_text: "2026".to_string(),
            active_dimension: DimensionId::Overworld,
            active_weather: WeatherState::default(),
            active_mobs: 0,
            stage_timings: FrameStageTimings::default(),
            portal_charge: 0.0,
            toast_message: None,
            dimension_banner: None,
            seed_initialized: false,
            theme_applied: false,
        }
    }
}

impl HudState {
    /// Muestra una notificación temporal superior (por ejemplo, recarga caliente de shaders `F5`).
    pub fn push_toast(&mut self, msg: impl Into<String>, is_error: bool, secs: f32) {
        let duration = if secs.is_finite() {
            secs.max(0.1)
        } else {
            3.0
        };
        self.toast_message = Some((msg.into(), is_error, duration));
    }

    /// Muestra el estandarte escénico de llegada al entrar en Overworld / Aetherium / Umbra (3.5s).
    pub fn show_dimension_banner(&mut self, dim: DimensionId) {
        self.dimension_banner = Some((dim, 3.5));
    }

    /// Decrementa los temporizadores transitorios del HUD (`toast_message` y `dimension_banner`).
    pub fn tick_timers(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if let Some((_, _, rem)) = &mut self.toast_message {
            *rem -= dt;
            if *rem <= 0.0 {
                self.toast_message = None;
            }
        }
        if let Some((_, rem)) = &mut self.dimension_banner {
            *rem -= dt;
            if *rem <= 0.0 {
                self.dimension_banner = None;
            }
        }
    }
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

    /// Abre una vista concreta de pausa (`Menu`, `Settings` o `Biomes`), útil para UX y capturas QA.
    #[inline]
    pub fn open_pause(&mut self, view: PauseView) {
        self.inventory_open = false;
        self.pause_open = true;
        self.pause_view = view;
    }

    /// Cierra la pausa y reinicia `pause_view` a `PauseView::Menu` para la próxima vez que se pulse `ESC`.
    #[inline]
    pub fn close_pause(&mut self) {
        self.pause_open = false;
        self.pause_view = PauseView::Menu;
    }

    /// Alterna la ventana de pausa (`ESC`) en 2 pasos:
    /// - Si el inventario está abierto -> lo cierra.
    /// - Si pausa está abierta en `Settings`/`Biomes` -> vuelve limpiamente a `PauseView::Menu`.
    /// - Si pausa está en `PauseView::Menu` -> cierra pausa y reanuda el juego.
    /// - Si pausa está cerrada -> abre directamente `PauseView::Menu`.
    pub fn toggle_pause(&mut self) {
        if self.inventory_open {
            self.inventory_open = false;
            return;
        }
        if self.pause_open {
            if self.pause_view != PauseView::Menu {
                self.pause_view = PauseView::Menu;
            } else {
                self.pause_open = false;
            }
        } else {
            self.pause_open = true;
            self.pause_view = PauseView::Menu;
        }
    }

    /// Alterna el inventario (`E` / `Tab`).
    pub fn toggle_inventory(&mut self) {
        if self.pause_open {
            self.pause_open = false;
            self.pause_view = PauseView::Menu;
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
        draw_inventory_modal(ctx, hud, &mut actions);
    }

    actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn run_headless_frame(
        ctx: &egui::Context,
        hud: &mut HudState,
        settings: &mut GameSettings,
        telemetry: &UiTelemetry,
    ) -> Vec<UiAction> {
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
    fn pause_two_step_navigation_resets_to_menu_on_reopen() {
        let mut hud = HudState::default();
        assert!(!hud.pause_open);
        assert_eq!(hud.pause_view, PauseView::Menu);

        // ESC abre PauseView::Menu
        hud.toggle_pause();
        assert!(hud.pause_open);
        assert_eq!(hud.pause_view, PauseView::Menu);

        // Entrar en Ajustes y pulsar ESC vuelve primero al Menú principal
        hud.pause_view = PauseView::Settings;
        hud.toggle_pause();
        assert!(hud.pause_open);
        assert_eq!(hud.pause_view, PauseView::Menu);

        // Segundo ESC reanuda el juego
        hud.toggle_pause();
        assert!(!hud.pause_open);

        // Si estaba en Biomas y se cierra directamente, reabrir vuelve a Menu
        hud.open_pause(PauseView::Biomes);
        assert!(hud.pause_open);
        assert_eq!(hud.pause_view, PauseView::Biomes);
        hud.close_pause();
        assert!(!hud.pause_open);
        assert_eq!(hud.pause_view, PauseView::Menu);
    }

    #[test]
    fn filtered_materials_and_category_chips_cover_all_placeable_blocks() {
        let total = VoxelId::ALL_PLACEABLE.len();
        assert_eq!(total, vox_voxel::MATERIAL_COUNT - 1);

        let all_az = filtered_materials("", InventorySort::NameAZ);
        assert_eq!(all_az.len(), total);
        assert!(all_az.windows(2).all(|w| {
            w[0].visual().display_name <= w[1].visual().display_name
        }));

        let all_cat = filtered_materials("", InventorySort::Category);
        assert_eq!(all_cat.len(), total);

        let glowing = filtered_materials("emissive", InventorySort::NameAZ);
        assert!(glowing.len() >= 5);
        assert!(glowing.iter().all(|v| v.is_emissive()));

        // Verificar que los 5 chips específicos particionan/cubren todos los bloques colocables
        let mut covered = HashSet::new();
        for chip in &INVENTORY_CATEGORY_CHIPS[1..] {
            let found = filtered_materials_by_chip("", chip, InventorySort::NameAZ);
            assert!(!found.is_empty(), "category chip '{chip}' should not be empty");
            for id in found {
                covered.insert(id);
            }
        }
        assert_eq!(
            covered.len(),
            total,
            "quick category chips must cover all {total} placeable blocks"
        );
    }

    #[test]
    fn all_placeable_blocks_generate_distinct_3d_isometric_icons() {
        let total = VoxelId::ALL_PLACEABLE.len();
        assert_eq!(total, vox_voxel::MATERIAL_COUNT - 1);
        let ctx = egui::Context::default();
        let mut unique_tex_ids = HashSet::new();

        for &id in VoxelId::ALL_PLACEABLE {
            let img = build_voxel_icon_image(id);
            assert_eq!(img.size, [pixel_art::VOXEL_ICON_SIZE, pixel_art::VOXEL_ICON_SIZE]);

            let opaque_count = img.pixels.iter().filter(|p| p.a() > 128).count();
            assert!(
                opaque_count > 300,
                "3D icon for {:?} has too few visible pixels ({opaque_count})",
                id
            );

            let unique_colors: HashSet<[u8; 3]> = img
                .pixels
                .iter()
                .filter(|p| p.a() > 200)
                .map(|p| [p.r(), p.g(), p.b()])
                .collect();
            assert!(
                unique_colors.len() >= 6,
                "3D icon for {:?} should have rich multi-face shading (got {} colors)",
                id,
                unique_colors.len()
            );

            let tex_id = voxel_icon_texture(&ctx, id);
            assert!(unique_tex_ids.insert(tex_id), "duplicate TextureId for {:?}", id);
            assert_eq!(voxel_icon_texture(&ctx, id), tex_id);
        }
        assert_eq!(unique_tex_ids.len(), total);
    }

    #[test]
    fn grass_banner_and_grass_crest_generate_crisp_nature_pixel_art() {
        let banner = build_grass_banner_image();
        assert_eq!(
            banner.size,
            [pixel_art::GRASS_BANNER_WIDTH, pixel_art::GRASS_BANNER_HEIGHT]
        );
        let green_px = banner
            .pixels
            .iter()
            .filter(|p| p.a() == 255 && p.g() > p.r() && p.g() > p.b())
            .count();
        assert!(green_px > 400, "grass banner should be richly green ({green_px} px)");
        let transparent_px = banner.pixels.iter().filter(|p| p.a() == 0).count();
        assert!(transparent_px > 100);

        let crest = build_grass_crest_image();
        assert_eq!(
            crest.size,
            [pixel_art::GRASS_CREST_SIZE, pixel_art::GRASS_CREST_SIZE]
        );
        let crest_visible = crest.pixels.iter().filter(|p| p.a() > 200).count();
        assert!(crest_visible > 1_200, "grass crest 64×64 should fill its isometric cube");

        let ctx = egui::Context::default();
        let b1 = grass_banner_texture(&ctx);
        assert_eq!(grass_banner_texture(&ctx), b1);
        let c1 = grass_crest_texture(&ctx);
        assert_eq!(grass_crest_texture(&ctx), c1);
        assert_ne!(b1, c1);
    }

    #[test]
    fn draw_game_ui_renders_hud_inventory_and_all_pause_views_without_panic() {
        let ctx = egui::Context::default();
        let mut settings = GameSettings::default();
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

        // 1. HUD minimalista normal (show_debug_hud == false) y con F3 activo
        let mut hud = HudState::default();
        settings.gameplay.show_debug_hud = false;
        let actions = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);
        assert!(actions.is_empty());
        assert!(hud.theme_applied);
        assert_eq!(hud.pending_world_name, "emerald-test");
        assert_eq!(hud.pending_seed_text, "424242");

        settings.gameplay.show_debug_hud = true;
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);

        // 2. Cofre de Bloques con todos los chips de categoría y búsqueda
        hud.toggle_inventory();
        assert!(hud.inventory_open);
        for chip in INVENTORY_CATEGORY_CHIPS {
            hud.inventory_category = if chip == "Todos" {
                String::new()
            } else {
                chip.to_string()
            };
            let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);
        }
        hud.inventory_category.clear();
        hud.search_query = "mushroom".to_string();
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);

        // 3. Flujo ESC en 2 pasos: Menu -> Settings (colapsado y expandido) -> Biomes
        hud.open_pause(PauseView::Menu);
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);

        hud.open_pause(PauseView::Settings);
        hud.advanced_settings_open = false;
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);
        hud.advanced_settings_open = true;
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);

        hud.open_pause(PauseView::Biomes);
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);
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

    #[test]
    fn cached_ui_art_performs_zero_per_frame_texture_reallocations() {
        let ctx = egui::Context::default();
        let mut settings = GameSettings::default();
        let telemetry = UiTelemetry::default();
        let mut hud = HudState {
            pause_open: true,
            pause_view: PauseView::Settings,
            ..HudState::default()
        };

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 860.0),
            )),
            ..Default::default()
        };

        // Frame 1 carga fuentes + banner + iconos de las 3 tarjetas de calidad
        let out1 = ctx.run(raw_input.clone(), |ctx| {
            let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
        });
        assert!(!out1.textures_delta.set.is_empty());

        // Frame 2 y 3 no deben subir nuevas texturas de arte (caché estática estable)
        let _ = ctx.run(raw_input.clone(), |ctx| {
            let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
        });
        let out3 = ctx.run(raw_input, |ctx| {
            let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
        });
        assert!(
            out3.textures_delta.set.is_empty(),
            "expected zero per-frame texture uploads on steady frame, got {}",
            out3.textures_delta.set.len()
        );
    }

    #[test]
    fn preset_friendly_labels_cover_all_presets() {
        for preset in vox_core::GraphicsPreset::ALL {
            let label = preset_friendly_label(preset);
            assert!(!label.is_empty());
            assert!(!simple_quality_label(preset).is_empty());
        }
    }

    #[test]
    fn esc_graphics_tab_fits_without_vertical_clipping_at_1440x860() {
        let ctx = egui::Context::default();
        apply_vox_theme(&ctx);
        let mut settings = GameSettings::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 860.0),
            )),
            ..Default::default()
        };

        let mut editor_height = 0.0_f32;
        for _ in 0..2 {
            let _ = ctx.run(raw_input.clone(), |ctx| {
                egui::Area::new(egui::Id::new("measure_gfx_editor"))
                    .fixed_pos(egui::Pos2::ZERO)
                    .show(ctx, |ui| {
                        ui.set_width(884.0);
                        let start_y = ui.cursor().min.y;
                        let _ = draw_graphics_settings_editor(ui, &mut settings.graphics);
                        editor_height = ui.cursor().min.y - start_y;
                    });
            });
        }
        assert!(
            editor_height < 595.0,
            "Graphics settings editor height ({editor_height:.1}px) risks clipping inside 1440x860 modal"
        );
    }

    #[test]
    fn simple_quality_cards_fit_cleanly_at_launcher_and_esc_widths() {
        let ctx = egui::Context::default();
        apply_vox_theme(&ctx);
        let mut graphics = vox_core::GraphicsSettings::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 860.0),
            )),
            ..Default::default()
        };

        let mut height = 0.0_f32;
        for _ in 0..2 {
            let _ = ctx.run(raw_input.clone(), |ctx| {
                egui::Area::new(egui::Id::new("measure_quality_cards"))
                    .fixed_pos(egui::Pos2::ZERO)
                    .show(ctx, |ui| {
                        ui.set_width(600.0);
                        let start_y = ui.cursor().min.y;
                        let _ = draw_simple_quality_cards(ui, &mut graphics);
                        height = ui.cursor().min.y - start_y;
                    });
            });
        }
        assert!(
            (70.0..=110.0).contains(&height),
            "Simple quality cards height ({height:.1}px) should be compact and predictable"
        );
    }

    #[test]
    fn simple_settings_collapsed_fits_without_scrollbar_at_1440x860() {
        for (w, h) in [(1280.0_f32, 720.0_f32), (1440.0_f32, 860.0_f32)] {
            let ctx = egui::Context::default();
            let mut settings = GameSettings::default();
            let telemetry = UiTelemetry {
                fps: 210.0,
                frame_time_ms: 4.76,
                ..UiTelemetry::default()
            };
            let mut hud = HudState {
                pause_open: true,
                pause_view: PauseView::Settings,
                advanced_settings_open: false,
                ..HudState::default()
            };

            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w, h),
                )),
                ..Default::default()
            };

            // Ejecutar 2 frames para estabilizar tamaños de Grid y Area
            for _ in 0..2 {
                let _ = ctx.run(raw_input.clone(), |ctx| {
                    let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
                });
            }

            let modal_rect = ctx
                .memory(|mem| mem.area_rect(egui::Id::new("vox_pause_settings_modal")))
                .expect("vox_pause_settings_modal area rect should be recorded");
            assert!(
                modal_rect.height() < 600.0,
                "Collapsed Simple Settings modal height ({:.1}px) should fit cleanly with zero scrollbar at {w}x{h}",
                modal_rect.height()
            );
            assert!(
                modal_rect.top() >= 24.0 && modal_rect.bottom() <= h - 24.0,
                "Collapsed Simple Settings modal ({:?}) should be comfortably centered inside {w}x{h}",
                modal_rect
            );
        }
    }

    #[test]
    fn theme_styles_warm_solid_scrollbar_and_inventory_names_stay_unique() {
        let ctx = egui::Context::default();
        apply_vox_theme(&ctx);
        let style = ctx.style();
        assert!(!style.spacing.scroll.floating);
        assert!(
            !style.spacing.scroll.foreground_color,
            "scrollbar handle must use warm oak bg_fill instead of bright white fg_stroke"
        );
        let handle = style.visuals.widgets.inactive.bg_fill;
        assert!(
            handle.r() > handle.b() && handle.r() < 160,
            "inactive scrollbar handle should be warm oak, got {handle:?}"
        );

        // Verify all 105 placeable blocks produce 105 unique fitted labels at inventory card widths
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1280.0, 720.0),
            )),
            ..Default::default()
        };
        let mut unique_labels = HashSet::new();
        let _ = ctx.run(raw_input, |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("test_inv_label_measure"),
            ));
            let font = egui::FontId::proportional(12.0);
            for &id in VoxelId::ALL_PLACEABLE {
                let name = id.visual().display_name;
                let fitted = inventory::fit_inventory_label(&painter, name, &font, 128.0);
                assert!(
                    unique_labels.insert(fitted.clone()),
                    "collision on inventory label '{fitted}' for {:?} ({name})",
                    id
                );
            }
        });
        assert_eq!(unique_labels.len(), VoxelId::ALL_PLACEABLE.len());
    }

    #[test]
    fn inventory_close_button_emits_resume_game_and_portal_charge_renders() {
        let ctx = egui::Context::default();
        let mut settings = GameSettings::default();
        let telemetry = UiTelemetry::default();
        let mut hud = HudState {
            inventory_open: true,
            ..HudState::default()
        };

        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));
        // Stabilize inventory layout to find the "Cerrar (E)" button in the top-right header
        for _ in 0..2 {
            let _ = ctx.run(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| {
                    let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
                },
            );
        }
        let modal_rect = ctx
            .memory(|mem| mem.area_rect(egui::Id::new("vox_inventory_modal")))
            .expect("vox_inventory_modal rect should exist");
        // Button "Cerrar (E)" sits in the top-right header inside the 20px right / 24px top panel margins
        let click_pos = egui::Pos2::new(modal_rect.max.x - 56.0, modal_rect.min.y + 42.0);

        let press_input = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run(press_input, |ctx| {
            let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
        });

        let release_input = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut emitted = Vec::new();
        let _ = ctx.run(release_input, |ctx| {
            emitted = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
        });
        assert!(!hud.inventory_open, "clicking Cerrar (E) must close inventory");
        assert!(
            emitted.contains(&UiAction::ResumeGame),
            "clicking Cerrar (E) must emit UiAction::ResumeGame to recapture mouse cursor"
        );

        // Verify portal charge HUD renders cleanly when portal_charge > 0.02
        hud.portal_charge = 0.68;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
            },
        );
        let portal_rect = ctx.memory(|mem| mem.area_rect(egui::Id::new("vox_hud_portal_charge")));
        assert!(
            portal_rect.is_some(),
            "portal charge progress HUD should render when portal_charge > 0.02"
        );
    }

    #[test]
    fn hud_timers_banner_toasts_and_v4_overlays_work() {
        let mut hud = HudState::default();
        assert_eq!(hud.active_dimension, DimensionId::Overworld);
        assert_eq!(hud.active_weather.kind, WeatherKind::Clear);
        assert_eq!(hud.active_mobs, 0);
        assert!(hud.toast_message.is_none());
        assert!(hud.dimension_banner.is_none());

        hud.push_toast("Shaders recargados (F5)", false, 2.0);
        hud.show_dimension_banner(DimensionId::Aetherium);
        assert!(hud.toast_message.is_some());
        assert_eq!(hud.dimension_banner, Some((DimensionId::Aetherium, 3.5)));

        // Non-positive or non-finite dt must be ignored safely
        hud.tick_timers(0.0);
        hud.tick_timers(-1.0);
        hud.tick_timers(f32::NAN);
        assert_eq!(hud.dimension_banner, Some((DimensionId::Aetherium, 3.5)));

        // Render with active dimension, weather, mobs, stage timings, banner, toast & F3
        hud.active_dimension = DimensionId::Umbra;
        hud.active_weather = WeatherState {
            kind: WeatherKind::Thunderstorm,
            intensity: 0.85,
            wetness: 0.7,
            lightning_flash: 0.2,
            wind_strength: 1.4,
            fog_density: 0.5,
        };
        hud.active_mobs = 14;
        hud.stage_timings = FrameStageTimings {
            sim_physics_us: 420,
            mobs_ai_us: 310,
            chunk_stream_us: 680,
            brickmap_us: 540,
            gpu_shadow_rtgi_us: 1450,
            gpu_opaque_us: 1120,
            gpu_water_fx_us: 640,
            gpu_post_ui_us: 380,
            gpu_total_us: 3590,
            gpu_timestamps_supported: true,
        };

        let ctx = egui::Context::default();
        let mut settings = GameSettings::default();
        settings.gameplay.show_debug_hud = true;
        let telemetry = UiTelemetry::default();
        let _ = run_headless_frame(&ctx, &mut hud, &mut settings, &telemetry);

        // Advance past toast duration (2.0s) but before banner (3.5s)
        hud.tick_timers(2.1);
        assert!(hud.toast_message.is_none());
        assert!(hud.dimension_banner.is_some());

        // Advance past banner expiration
        hud.tick_timers(1.6);
        assert!(hud.dimension_banner.is_none());
    }

    #[test]
    fn all_105_voxel_icons_are_visually_distinct_from_each_other() {
        let mut seen_hashes = HashSet::new();
        for &id in VoxelId::ALL_PLACEABLE {
            let img = build_voxel_icon_image(id);
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for px in &img.pixels {
                for b in px.to_array() {
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            assert!(
                seen_hashes.insert(hash),
                "voxel {:?} ({}) produced a duplicate 3D icon bitmap",
                id,
                id.visual().display_name
            );
        }
        assert_eq!(seen_hashes.len(), 105);
    }

    #[test]
    fn biomes_explorer_grid_fits_cleanly_at_1280x720_without_right_edge_overflow() {
        let ctx = egui::Context::default();
        let mut settings = GameSettings::default();
        let telemetry = UiTelemetry {
            current_biome: BiomeId::BioluminescentMushroomForest,
            ..UiTelemetry::default()
        };
        let mut hud = HudState {
            pause_open: true,
            pause_view: PauseView::Biomes,
            ..HudState::default()
        };

        for (w, h) in [(1280.0_f32, 720.0_f32), (1440.0_f32, 860.0_f32)] {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w, h),
                )),
                ..Default::default()
            };

            let mut last_shapes = Vec::new();
            for _ in 0..3 {
                let output = ctx.run(raw_input.clone(), |ctx| {
                    let _ = draw_game_ui(ctx, &mut hud, &mut settings, &telemetry);
                });
                last_shapes = output.shapes;
            }

            let modal_rect = ctx
                .memory(|mem| mem.area_rect(egui::Id::new("vox_pause_biomes_modal")))
                .expect("vox_pause_biomes_modal rect should be recorded");

            // Modal outer width = inner_w (<= 780) + panel horizontal margins (40) = <= 820px
            assert!(
                modal_rect.width() <= 832.0,
                "Biomes modal at {w}x{h} expanded beyond target width: {:.1}px",
                modal_rect.width()
            );
            assert!(
                modal_rect.left() >= 24.0 && modal_rect.right() <= w - 24.0,
                "Biomes modal ({modal_rect:?}) should be cleanly centered within {w}x{h}"
            );

            // Verify no painted shape inside the modal extends past its right border
            let max_shape_right = last_shapes
                .iter()
                .filter(|cs| cs.clip_rect.intersects(modal_rect) && cs.clip_rect.width() < w)
                .map(|cs| cs.shape.visual_bounding_rect().max.x.min(cs.clip_rect.max.x))
                .fold(0.0_f32, f32::max);
            assert!(
                max_shape_right <= modal_rect.max.x + 2.0,
                "Biomes modal content overflowed right edge at {w}x{h}: shape_max_x={max_shape_right:.1} > modal_max_x={:.1}",
                modal_rect.max.x
            );
        }
    }
}
