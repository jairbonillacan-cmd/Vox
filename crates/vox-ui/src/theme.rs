//! Tema visual artesanal de juego voxel (*forest meadow grass, moss, warm walnut-oak timber,
//! carved stone & sunlit honey gold*) compartido entre la interfaz in-game (`vox-ui`) y el
//! launcher nativo (`vox-launcher`).

use egui::{
    Color32, CornerRadius, FontFamily, FontId, Margin, Painter, Pos2, Rect, Shadow, Stroke,
    StrokeKind, TextStyle, Vec2, Visuals,
};
use vox_voxel::VoxelId;

/// Paleta orgánica y artesanal de Vox Engine v3 (pasto de pradera `#54b442 -> #3a8a2e`,
/// musgo del bosque, nogal/roble cálido, piedra tallada y crema suave `#f2eadc`).
pub struct VoxPalette;

impl VoxPalette {
    // --- Superficies de nogal oscuro, piedra tallada y tierra cálida ---
    pub const BG_DEEP: Color32 = Color32::from_rgb(23, 19, 14);
    pub const BG_PANEL: Color32 = Color32::from_rgba_premultiplied(37, 30, 23, 246);
    pub const BG_PANEL_SOLID: Color32 = Color32::from_rgb(40, 33, 25);
    pub const BG_CARD: Color32 = Color32::from_rgba_premultiplied(48, 39, 30, 238);
    pub const BG_CARD_HOVER: Color32 = Color32::from_rgba_premultiplied(64, 52, 39, 246);
    pub const BG_INPUT: Color32 = Color32::from_rgb(29, 23, 18);
    /// Velo cálido y respirable de atardecer para modales sobre la escena 3D.
    pub const BACKDROP_DIM: Color32 = Color32::from_rgba_premultiplied(10, 8, 6, 132);

    // --- Biseles 3D de piedra cálida y nogal ---
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(84, 68, 51);
    pub const BORDER_BRIGHT: Color32 = Color32::from_rgb(118, 96, 72);
    pub const BEVEL_LIGHT: Color32 = Color32::from_rgb(116, 94, 70);
    pub const BEVEL_DARK: Color32 = Color32::from_rgb(21, 16, 12);
    pub const OUTLINE_DARK: Color32 = Color32::from_rgb(16, 12, 9);

    // --- Pasto de pradera boscosa (#54b442 -> #3a8a2e) y musgo ---
    pub const GRASS_HIGHLIGHT: Color32 = Color32::from_rgb(138, 220, 98);
    pub const GRASS_BRIGHT: Color32 = Color32::from_rgb(84, 180, 66);
    pub const GRASS_MID: Color32 = Color32::from_rgb(68, 158, 54);
    pub const GRASS_SHADE: Color32 = Color32::from_rgb(58, 138, 46);
    pub const GRASS_DEEP: Color32 = Color32::from_rgb(35, 84, 28);
    pub const MOSS_DARK_BG: Color32 = Color32::from_rgb(33, 56, 28);

    // --- Roble y nogal cálido tallado ---
    pub const OAK_HIGHLIGHT: Color32 = Color32::from_rgb(150, 110, 70);
    pub const OAK_BODY: Color32 = Color32::from_rgb(96, 66, 40);
    pub const OAK_HOVER: Color32 = Color32::from_rgb(116, 81, 49);
    pub const OAK_FRAME: Color32 = Color32::from_rgb(72, 49, 30);
    pub const OAK_DARK: Color32 = Color32::from_rgb(47, 31, 18);

    // --- Terracota cocida (acciones destructivas / salir) ---
    pub const TERRACOTTA_HIGHLIGHT: Color32 = Color32::from_rgb(202, 99, 82);
    pub const TERRACOTTA_BODY: Color32 = Color32::from_rgb(148, 59, 47);
    pub const TERRACOTTA_HOVER: Color32 = Color32::from_rgb(174, 72, 58);
    pub const TERRACOTTA_DEEP: Color32 = Color32::from_rgb(82, 29, 22);

    // --- Acentos principales (compatibilidad de nombres + paleta orgánica de naturaleza) ---
    /// Acento natural principal (verde pradera soleada; mantiene el nombre legado por compatibilidad).
    pub const ACCENT_TEAL: Color32 = Color32::from_rgb(112, 204, 84);
    pub const ACCENT_TEAL_BG: Color32 = Color32::from_rgb(35, 68, 29);
    /// Oro solar / miel cálida para selecciones activas y encabezados.
    pub const ACCENT_AMBER: Color32 = Color32::from_rgb(240, 192, 82);
    pub const ACCENT_AMBER_BG: Color32 = Color32::from_rgb(82, 57, 23);
    pub const GOLD_SUN: Color32 = Color32::from_rgb(240, 192, 82);
    pub const GOLD_BRIGHT: Color32 = Color32::from_rgb(252, 226, 142);

    // --- Tipografía crema pergamino suave (#f2eadc) ---
    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(242, 234, 220);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(198, 184, 160);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(146, 130, 108);

    // --- Semánticos ---
    pub const SUCCESS: Color32 = Color32::from_rgb(112, 206, 84);
    pub const WARNING: Color32 = Color32::from_rgb(240, 188, 76);
    pub const DANGER: Color32 = Color32::from_rgb(224, 98, 84);
    pub const DANGER_BG: Color32 = Color32::from_rgb(92, 35, 28);
}

/// Aplica el tema artesanal de nogal, piedra tallada y pasto de pradera al `egui::Context`.
pub fn apply_vox_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(VoxPalette::TEXT_PRIMARY);
    visuals.panel_fill = VoxPalette::BG_DEEP;
    visuals.window_fill = VoxPalette::BG_PANEL;
    visuals.window_stroke = Stroke::new(1.5_f32, VoxPalette::BORDER_BRIGHT);
    visuals.window_corner_radius = CornerRadius::same(7);
    visuals.window_shadow = Shadow {
        offset: [0, 12],
        blur: 28,
        spread: 0,
        color: Color32::from_black_alpha(150),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 8],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(140),
    };
    visuals.extreme_bg_color = VoxPalette::BG_INPUT;
    visuals.faint_bg_color = Color32::from_rgb(36, 29, 22);
    visuals.code_bg_color = VoxPalette::BG_INPUT;
    visuals.hyperlink_color = VoxPalette::GRASS_HIGHLIGHT;
    visuals.warn_fg_color = VoxPalette::WARNING;
    visuals.error_fg_color = VoxPalette::DANGER;

    visuals.selection.bg_fill = VoxPalette::MOSS_DARK_BG;
    visuals.selection.stroke = Stroke::new(1.5_f32, VoxPalette::GRASS_BRIGHT);
    visuals.slider_trailing_fill = true;

    let rounding = CornerRadius::same(5);
    visuals.widgets.noninteractive.bg_fill = VoxPalette::BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = VoxPalette::BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = rounding;

    visuals.widgets.inactive.bg_fill = VoxPalette::OAK_BODY;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(64, 49, 34);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, VoxPalette::BORDER_BRIGHT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = rounding;

    visuals.widgets.hovered.bg_fill = VoxPalette::OAK_HOVER;
    visuals.widgets.hovered.weak_bg_fill = VoxPalette::OAK_BODY;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.2_f32, VoxPalette::GOLD_SUN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = rounding;

    visuals.widgets.active.bg_fill = VoxPalette::GRASS_BRIGHT;
    visuals.widgets.active.weak_bg_fill = VoxPalette::GRASS_SHADE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.4_f32, VoxPalette::GRASS_HIGHLIGHT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = rounding;

    visuals.widgets.open.bg_fill = VoxPalette::OAK_HOVER;
    visuals.widgets.open.weak_bg_fill = VoxPalette::OAK_BODY;
    visuals.widgets.open.bg_stroke = Stroke::new(1.2_f32, VoxPalette::GRASS_BRIGHT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, VoxPalette::TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = rounding;

    style.visuals = visuals;
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.slider_width = 190.0;
    let mut scroll = egui::style::ScrollStyle::solid();
    scroll.bar_width = 7.0;
    scroll.handle_min_length = 28.0;
    scroll.bar_inner_margin = 5.0;
    scroll.bar_outer_margin = 2.0;
    // Usa `widgets.{inactive,hovered,active}.bg_fill` (roble cálido / bronce / musgo)
    // en lugar de `fg_stroke` blanco crema, sobre el riel `extreme_bg_color` de piedra oscura.
    scroll.foreground_color = false;
    style.spacing.scroll = scroll;

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(20.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(13.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(13.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(11.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.0, FontFamily::Monospace),
    );

    ctx.set_style(style);
}

/// Frame cálido de tarjeta de piedra tallada para agrupar controles.
pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(VoxPalette::BG_CARD)
        .stroke(Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(14, 10))
}

/// Frame principal para modales flotantes de piedra y nogal.
pub fn modal_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(VoxPalette::BG_PANEL)
        .stroke(Stroke::new(1.5_f32, VoxPalette::BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(18, 14))
        .shadow(Shadow {
            offset: [0, 14],
            blur: 30,
            spread: 0,
            color: Color32::from_black_alpha(165),
        })
}

/// Frame ligero de placa cálida para el HUD.
pub fn hud_pill_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_premultiplied(28, 22, 16, 192))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 110, 70, 150)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 6))
}

/// Pinta una insignia artesanal compacta con borde sutil.
pub fn pill_badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.50)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(11.0)
                    .strong()
                    .color(fg),
            );
        });
}

/// Color natural y terroso por categoría de bioma.
pub fn biome_category_color(category: &str) -> Color32 {
    match category {
        "Forest" => Color32::from_rgb(108, 202, 88),
        "Highland" => Color32::from_rgb(186, 152, 230),
        "Arid" => Color32::from_rgb(232, 148, 84),
        "Coastal" => Color32::from_rgb(104, 198, 212),
        "Frozen" => Color32::from_rgb(176, 224, 245),
        "Volcanic" => Color32::from_rgb(236, 114, 82),
        "Mystic" => Color32::from_rgb(132, 214, 178),
        "Monumental" => Color32::from_rgb(234, 196, 112),
        "Subterranean" => Color32::from_rgb(168, 144, 224),
        _ => VoxPalette::GRASS_HIGHLIGHT,
    }
}

/// Color natural por categoría de material voxel.
pub fn material_category_color(category: &str) -> Color32 {
    match category {
        "Stone" => Color32::from_rgb(184, 176, 166),
        "Soil" => Color32::from_rgb(196, 154, 106),
        "Wood" => Color32::from_rgb(218, 166, 108),
        "Foliage" => Color32::from_rgb(118, 210, 102),
        "Flora" => Color32::from_rgb(156, 222, 134),
        "Water" => Color32::from_rgb(102, 196, 214),
        "Emissive" => Color32::from_rgb(252, 214, 106),
        "Ruin" => Color32::from_rgb(218, 198, 146),
        "Metal" => Color32::from_rgb(240, 190, 92),
        "Glass" => Color32::from_rgb(156, 222, 242),
        "Portal" => Color32::from_rgb(206, 148, 248),
        _ => VoxPalette::TEXT_SECONDARY,
    }
}

/// Bloque representativo 3D de cada dimensión jugable.
pub const fn dimension_signature_voxel(dim: vox_core::DimensionId) -> VoxelId {
    match dim {
        vox_core::DimensionId::Overworld => VoxelId::GRASS,
        vox_core::DimensionId::Aetherium => VoxelId::AETHER_GRASS,
        vox_core::DimensionId::Umbra => VoxelId::UMBRA_CRYSTAL,
    }
}

/// Color de acento cálido/atmosférico por dimensión (sin neón SaaS).
pub const fn dimension_accent_color(dim: vox_core::DimensionId) -> Color32 {
    match dim {
        vox_core::DimensionId::Overworld => VoxPalette::GRASS_HIGHLIGHT,
        vox_core::DimensionId::Aetherium => Color32::from_rgb(122, 224, 218),
        vox_core::DimensionId::Umbra => Color32::from_rgb(208, 136, 242),
    }
}

/// Subtítulo poético en español por dimensión para tarjetas y banner de llegada.
pub const fn dimension_subtitle_es(dim: vox_core::DimensionId) -> &'static str {
    match dim {
        vox_core::DimensionId::Overworld => "24 Biomas Monumentales",
        vox_core::DimensionId::Aetherium => "Islas Flotantes",
        vox_core::DimensionId::Umbra => "Abismo Volcánico",
    }
}

/// Nombre compacto en español de cada clima para píldoras del HUD y Ajustes.
pub const fn weather_short_label(kind: vox_core::WeatherKind) -> &'static str {
    match kind {
        vox_core::WeatherKind::Clear => "Sol",
        vox_core::WeatherKind::Overcast => "Nublado",
        vox_core::WeatherKind::Rain => "Lluvia",
        vox_core::WeatherKind::Thunderstorm => "Tormenta",
        vox_core::WeatherKind::Snow => "Nieve",
        vox_core::WeatherKind::Sandstorm => "Arena",
    }
}

/// Color natural de acento para cada estado climático.
pub const fn weather_accent_color(kind: vox_core::WeatherKind) -> Color32 {
    match kind {
        vox_core::WeatherKind::Clear => VoxPalette::GOLD_SUN,
        vox_core::WeatherKind::Overcast => Color32::from_rgb(186, 194, 204),
        vox_core::WeatherKind::Rain => Color32::from_rgb(116, 190, 232),
        vox_core::WeatherKind::Thunderstorm => Color32::from_rgb(246, 208, 104),
        vox_core::WeatherKind::Snow => Color32::from_rgb(206, 234, 252),
        vox_core::WeatherKind::Sandstorm => Color32::from_rgb(234, 170, 98),
    }
}

/// Convierte la emisión HDR de un material emisivo en un color de resplandor UI.
pub fn voxel_emissive_glow(id: VoxelId) -> Option<Color32> {
    if !id.is_emissive() {
        return None;
    }
    let [r, g, b] = id.visual().emissive_rgb;
    let max_c = r.max(g).max(b).max(0.001);
    Some(Color32::from_rgb(
        ((r / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((g / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((b / max_c).clamp(0.0, 1.0) * 255.0).round() as u8,
    ))
}

/// Bloque representativo de cada bioma para lucir iconos 3D isométricos en HUD y tarjetas.
pub const fn biome_signature_voxel(biome: vox_core::BiomeId) -> VoxelId {
    use vox_core::BiomeId;
    match biome {
        BiomeId::BirchWhisperForest => VoxelId::BIRCH_LOG,
        BiomeId::GoldenAutumnWoodland => VoxelId::LEAVES_GOLD,
        BiomeId::AncientRedwoodCanopy => VoxelId::REDWOOD_LOG,
        BiomeId::MistyPineTaiga => VoxelId::GRASS_TAIGA,
        BiomeId::CherryBlossomSanctuary => VoxelId::LEAVES_CHERRY,
        BiomeId::EmeraldBambooValley => VoxelId::BAMBOO_STALK,
        BiomeId::LushMossyJungle => VoxelId::MOSS_STONE,
        BiomeId::LavenderHighlandMeadows => VoxelId::LAVENDER_TUFT,
        BiomeId::SunlitSavannaPlateau => VoxelId::GRASS_SAVANNA,
        BiomeId::StratifiedRedCanyon => VoxelId::TERRACOTTA_RED,
        BiomeId::GoldenSandDunes => VoxelId::SAND,
        BiomeId::CoastalSeaArches => VoxelId::SLATE,
        BiomeId::TurquoiseCoralAtoll => VoxelId::CORAL_PINK,
        BiomeId::AlpineSnowPeaks => VoxelId::SNOW_CAP,
        BiomeId::FrozenIceSpires => VoxelId::GLACIER_ICE,
        BiomeId::VolcanicBasaltCaldera => VoxelId::LAVA_MAGMA,
        BiomeId::ObsidianAshWastes => VoxelId::OBSIDIAN,
        BiomeId::BioluminescentMushroomForest => VoxelId::GLOW_MUSHROOM_CYAN,
        BiomeId::CrystalKarstHighlands => VoxelId::AMETHYST_CRYSTAL,
        BiomeId::SunkenCypressSwamp => VoxelId::LILYPAD,
        BiomeId::ChalkWhiteCliffs => VoxelId::CHALK,
        BiomeId::ShatteredSkyPillars => VoxelId::ANCIENT_PILLAR,
        BiomeId::AncientAqueductValley => VoxelId::RUIN_BRICK,
        BiomeId::BioluminescentAbyssGrotto => VoxelId::GLOW_MUSHROOM_MAGENTA,
    }
}

/// Pinta una vista previa estilizada sin `egui::Context` (compatibilidad); para iconos
/// 3D isométricos pixel-art reales usar `crate::pixel_art::paint_voxel_icon`.
pub fn draw_voxel_block_preview(painter: &Painter, rect: Rect, voxel: VoxelId) {
    if voxel.is_air() {
        painter.rect_stroke(
            rect.shrink(4.0),
            CornerRadius::same(3),
            Stroke::new(1.0_f32, Color32::from_rgba_premultiplied(90, 76, 58, 95)),
            StrokeKind::Inside,
        );
        return;
    }

    let base = crate::voxel_swatch_color(voxel);
    let visual = voxel.visual();

    if let Some(glow) = voxel_emissive_glow(voxel) {
        painter.rect_filled(
            rect.expand(2.5),
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(glow.r(), glow.g(), glow.b(), 58),
        );
    }

    let body_rect = rect.shrink(1.5);
    let alpha = if visual.is_water { 205 } else { 255 };
    let body_color = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha);
    painter.rect_filled(body_rect, CornerRadius::same(3), body_color);

    let top_h = (body_rect.height() * 0.28).max(4.0);
    let top_rect = Rect::from_min_max(
        body_rect.min,
        Pos2::new(body_rect.max.x, body_rect.min.y + top_h),
    );
    let top_color = Color32::from_rgba_unmultiplied(
        base.r().saturating_add(40),
        base.g().saturating_add(40),
        base.b().saturating_add(34),
        alpha,
    );
    painter.rect_filled(top_rect, CornerRadius::same(2), top_color);

    let bot_h = (body_rect.height() * 0.24).max(3.0);
    let bot_rect = Rect::from_min_max(
        Pos2::new(body_rect.min.x, body_rect.max.y - bot_h),
        body_rect.max,
    );
    let bot_color = Color32::from_rgba_unmultiplied(
        (base.r() as f32 * 0.66) as u8,
        (base.g() as f32 * 0.66) as u8,
        (base.b() as f32 * 0.66) as u8,
        alpha,
    );
    painter.rect_filled(bot_rect, CornerRadius::same(2), bot_color);

    painter.rect_stroke(
        body_rect,
        CornerRadius::same(3),
        Stroke::new(1.0_f32, VoxPalette::OUTLINE_DARK),
        StrokeKind::Inside,
    );
}

/// Pinta un velo cálido y calmado para modales sobre la escena 3D.
pub fn draw_modal_backdrop(ctx: &egui::Context, id_salt: &str) {
    let screen = ctx.screen_rect();
    egui::Area::new(egui::Id::new(id_salt))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
            ui.painter()
                .rect_filled(rect, CornerRadius::ZERO, VoxPalette::BACKDROP_DIM);
        });
}
