//! Chrome visual del Vox Launcher — una capa de UI inspirada en la estructura del
//! Minecraft Launcher (rail lateral de productos, superficies oscuras, tarjetas
//! grandes, chips de versión y CTA dominante) pero con identidad Vox:
//! obsidiana cálida, teal y verde pradera.
//!
//! Todo se pinta con `egui::Painter` — sin dependencias extra — y las texturas
//! procedimentales de `art.rs` se reutilizan para mantener el look voxel.

use egui::{
    Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Response, Sense, Shape, Stroke,
    StrokeKind, TextureHandle, Ui, Vec2,
};

/// Paleta del chrome (independiente de la paleta pictórica de `art.rs`).
pub struct VoxPalette;

impl VoxPalette {
    /// Fondo base de la ventana.
    pub const BG: Color32 = Color32::from_rgb(13, 11, 10);
    /// Superficie elevada (paneles).
    pub const ELEV: Color32 = Color32::from_rgb(23, 19, 17);
    /// Rail lateral translúcido.
    pub const RAIL: Color32 = Color32::from_rgba_premultiplied(19, 16, 14, 247);
    /// Tarjeta estándar.
    pub const CARD: Color32 = Color32::from_rgba_premultiplied(29, 24, 21, 240);
    /// Tarjeta resaltada.
    pub const CARD_HI: Color32 = Color32::from_rgba_premultiplied(38, 32, 27, 244);
    /// Cristal del dock de juego.
    pub const GLASS: Color32 = Color32::from_rgba_premultiplied(22, 18, 15, 232);
    /// Borde suave.
    pub const BORDER: Color32 = Color32::from_rgba_premultiplied(35, 30, 24, 60);
    /// Borde activo.
    pub const BORDER_HI: Color32 = Color32::from_rgba_premultiplied(82, 72, 59, 110);

    /// Texto principal.
    pub const TEXT: Color32 = Color32::from_rgb(244, 237, 224);
    /// Texto secundario.
    pub const MUTED: Color32 = Color32::from_rgb(170, 157, 138);
    /// Texto terciario.
    pub const FAINT: Color32 = Color32::from_rgb(124, 113, 99);

    /// Acento primario Vox (agua turquesa / teal).
    pub const TEAL: Color32 = Color32::from_rgb(86, 224, 204);
    /// Teal profundo para fondos activos.
    pub const TEAL_DEEP: Color32 = Color32::from_rgb(24, 96, 88);
    /// Verde pradera (acción principal).
    pub const GRASS: Color32 = Color32::from_rgb(140, 219, 106);
    /// Ámbar (avisos / novedades).
    pub const AMBER: Color32 = Color32::from_rgb(244, 196, 96);
    /// Terracota (detener / error).
    pub const RED: Color32 = Color32::from_rgb(224, 112, 92);
    /// Morado místico (Aetherium/Umbra).
    pub const MYSTIC: Color32 = Color32::from_rgb(168, 142, 236);
}

// ============================================================================
//  Gradientes y superficies
// ============================================================================

/// Relleno con gradiente vertical (mesh de 2 triángulos).
pub fn vertical_gradient(painter: &Painter, rect: Rect, top: Color32, bottom: Color32) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.right_bottom(), bottom);
    mesh.colored_vertex(rect.left_bottom(), bottom);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(Shape::mesh(mesh));
}

/// Relleno con gradiente horizontal.
pub fn horizontal_gradient(painter: &Painter, rect: Rect, left: Color32, right: Color32) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(Shape::mesh(mesh));
}

/// Tarjeta de cristal con borde de un pixel (interior) y sombra superior sutil.
pub fn glass_card(
    painter: &Painter,
    rect: Rect,
    radius: u8,
    fill: Color32,
    border: Color32,
    highlighted: bool,
) {
    let cr = CornerRadius::same(radius);
    painter.rect_filled(
        rect.translate(Vec2::new(0.0, 2.0)),
        cr,
        Color32::from_black_alpha(70),
    );
    painter.rect_filled(rect, cr, fill);
    // Luz superior interna.
    horizontal_gradient(
        painter,
        Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 24.0)),
        Color32::from_rgba_unmultiplied(255, 255, 255, 10),
        Color32::TRANSPARENT,
    );
    painter.rect_stroke(
        rect,
        cr,
        Stroke::new(
            1.0_f32,
            if highlighted {
                border
            } else {
                VoxPalette::BORDER
            },
        ),
        StrokeKind::Inside,
    );
    if highlighted {
        painter.rect_stroke(
            rect.expand(1.0),
            CornerRadius::same(radius.saturating_add(1)),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(86, 224, 204, 36)),
            StrokeKind::Outside,
        );
    }
}

/// Velo oscuro de modal.
pub fn modal_veil(painter: &Painter, rect: Rect) {
    painter.rect_filled(
        rect,
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(6, 5, 4, 196),
    );
}

// ============================================================================
//  Rail lateral (estructura del Minecraft Launcher)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NavIcon {
    Home,
    Worlds,
    Builds,
    Settings,
    Console,
}

pub struct RailItem {
    pub icon: NavIcon,
    pub label: &'static str,
}

pub struct RailState<'a> {
    pub active: usize,
    pub player_name: &'a str,
    pub subtitle: &'a str,
    pub status_text: &'a str,
    pub status_color: Color32,
    pub version_label: &'a str,
    pub emblem: &'a TextureHandle,
    pub playing: bool,
}

/// Pinta el rail completo y devuelve el índice pulsado (si lo hay).
pub fn paint_rail(
    ui: &mut Ui,
    rect: Rect,
    items: &[RailItem],
    state: &RailState<'_>,
) -> Option<usize> {
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::ZERO, VoxPalette::RAIL);
    // Borde derecho y luz superpuesta.
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(rect.max.x - 1.0, rect.min.y), rect.max),
        CornerRadius::ZERO,
        Color32::from_rgb(38, 32, 27),
    );
    vertical_gradient(
        painter,
        Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 180.0)),
        Color32::from_rgba_unmultiplied(86, 224, 204, 10),
        Color32::TRANSPARENT,
    );

    // Emblema y wordmark.
    let emblem_rect = Rect::from_center_size(
        Pos2::new(rect.center().x, rect.min.y + 34.0),
        Vec2::splat(34.0),
    );
    painter.circle_filled(
        emblem_rect.center(),
        22.0,
        Color32::from_rgba_unmultiplied(86, 224, 204, 18),
    );
    painter.image(
        state.emblem.id(),
        emblem_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    painter.text(
        Pos2::new(rect.center().x, rect.min.y + 60.0),
        Align2::CENTER_CENTER,
        "VOX",
        FontId::proportional(11.5),
        VoxPalette::MUTED,
    );

    let mut clicked = None;
    let item_h = 62.0;
    let mut y = rect.min.y + 96.0;
    let inner_w = rect.width() - 18.0;
    for (index, item) in items.iter().enumerate() {
        let item_rect =
            Rect::from_min_size(Pos2::new(rect.min.x + 9.0, y), Vec2::new(inner_w, item_h));
        let resp = ui.interact(
            item_rect,
            ui.id().with(("vox_rail_item", index)),
            Sense::click(),
        );
        let t = ui
            .ctx()
            .animate_bool_with_time(resp.id, resp.hovered(), 0.10);
        let active = state.active == index;

        if active || t > 0.0 {
            let fill = if active {
                Color32::from_rgba_unmultiplied(86, 224, 204, 20)
            } else {
                Color32::from_rgba_unmultiplied(255, 255, 255, (14.0 * t) as u8)
            };
            painter.rect_filled(item_rect, CornerRadius::same(10), fill);
        }
        if active {
            let bar = Rect::from_min_size(
                Pos2::new(item_rect.min.x, item_rect.center().y - 12.0),
                Vec2::new(3.0, 24.0),
            );
            painter.rect_filled(bar, CornerRadius::same(2), VoxPalette::TEAL);
            painter.circle_filled(
                Pos2::new(item_rect.min.x + 1.5, item_rect.center().y),
                10.0,
                Color32::from_rgba_unmultiplied(86, 224, 204, 26),
            );
        }

        let icon_col = if active {
            VoxPalette::TEAL
        } else if resp.hovered() {
            VoxPalette::TEXT
        } else {
            VoxPalette::MUTED
        };
        let icon_center = Pos2::new(item_rect.center().x, item_rect.min.y + 24.0);
        paint_nav_icon(painter, icon_center, 22.0, item.icon, icon_col);
        painter.text(
            Pos2::new(item_rect.center().x, item_rect.max.y - 12.0),
            Align2::CENTER_CENTER,
            item.label,
            FontId::proportional(10.5),
            icon_col,
        );

        if resp.clicked() {
            clicked = Some(index);
        }
        y += item_h + 6.0;
    }

    // Pie: perfil, estado y versión.
    let footer_h = 118.0;
    let footer = Rect::from_min_max(Pos2::new(rect.min.x, rect.max.y - footer_h), rect.max);
    vertical_gradient(
        painter,
        footer,
        Color32::TRANSPARENT,
        Color32::from_rgba_unmultiplied(8, 7, 6, 180),
    );
    painter.line_segment(
        [
            Pos2::new(rect.min.x + 14.0, footer.min.y),
            Pos2::new(rect.max.x - 14.0, footer.min.y),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 128, 104, 40)),
    );

    let face_rect = Rect::from_center_size(
        Pos2::new(rect.center().x, footer.min.y + 27.0),
        Vec2::splat(34.0),
    );
    paint_face(painter, face_rect, ui.ctx().input(|i| i.time) as f32);
    painter.text(
        Pos2::new(rect.center().x, footer.min.y + 51.0),
        Align2::CENTER_CENTER,
        truncate(
            painter,
            state.player_name,
            FontId::proportional(11.0),
            rect.width() - 16.0,
        ),
        FontId::proportional(11.0),
        VoxPalette::TEXT,
    );
    painter.text(
        Pos2::new(rect.center().x, footer.min.y + 65.0),
        Align2::CENTER_CENTER,
        truncate(
            painter,
            state.subtitle,
            FontId::proportional(9.0),
            rect.width() - 12.0,
        ),
        FontId::proportional(9.0),
        VoxPalette::FAINT,
    );

    // Píldora de estado.
    let font = FontId::proportional(9.0);
    let status_text = truncate(
        painter,
        state.status_text,
        font.clone(),
        rect.width() - 42.0,
    );
    let text_w = painter
        .layout_no_wrap(status_text.clone(), font.clone(), VoxPalette::TEXT)
        .size()
        .x;
    let pill_w = (text_w + 28.0).min(rect.width() - 14.0);
    let pill = Rect::from_center_size(
        Pos2::new(rect.center().x, footer.min.y + 87.0),
        Vec2::new(pill_w, 19.0),
    );
    painter.rect_filled(
        pill,
        CornerRadius::same(10),
        Color32::from_rgba_unmultiplied(255, 255, 255, 12),
    );
    painter.circle_filled(
        Pos2::new(pill.min.x + 9.0, pill.center().y),
        3.0,
        state.status_color,
    );
    painter.text(
        Pos2::new(pill.min.x + 15.0, pill.center().y),
        Align2::LEFT_CENTER,
        status_text,
        font,
        VoxPalette::TEXT,
    );
    painter.text(
        Pos2::new(rect.center().x, footer.max.y - 10.0),
        Align2::CENTER_CENTER,
        state.version_label,
        FontId::proportional(8.5),
        Color32::from_rgba_unmultiplied(170, 157, 138, 150),
    );

    if state.playing {
        painter.circle_filled(
            Pos2::new(rect.center().x, rect.min.y + 84.0),
            2.0,
            VoxPalette::GRASS,
        );
    }

    clicked
}

/// Iconos vectoriales nítidos para el rail.
pub fn paint_nav_icon(painter: &Painter, center: Pos2, size: f32, icon: NavIcon, color: Color32) {
    let s = size * 0.5;
    let stroke = Stroke::new(1.7_f32, color);
    match icon {
        NavIcon::Home => {
            let roof = vec![
                Pos2::new(center.x - s * 0.95, center.y - s * 0.05),
                Pos2::new(center.x, center.y - s * 0.95),
                Pos2::new(center.x + s * 0.95, center.y - s * 0.05),
            ];
            painter.add(Shape::line(roof, stroke));
            painter.add(Shape::line(
                vec![
                    Pos2::new(center.x - s * 0.68, center.y - s * 0.02),
                    Pos2::new(center.x - s * 0.68, center.y + s * 0.86),
                    Pos2::new(center.x + s * 0.68, center.y + s * 0.86),
                    Pos2::new(center.x + s * 0.68, center.y - s * 0.02),
                ],
                stroke,
            ));
            painter.line_segment(
                [
                    Pos2::new(center.x - s * 0.16, center.y + s * 0.86),
                    Pos2::new(center.x - s * 0.16, center.y + s * 0.28),
                ],
                Stroke::new(1.5_f32, color),
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + s * 0.16, center.y + s * 0.28),
                    Pos2::new(center.x + s * 0.16, center.y + s * 0.86),
                ],
                Stroke::new(1.5_f32, color),
            );
        }
        NavIcon::Worlds => {
            painter.circle_stroke(center, s * 0.92, stroke);
            painter.add(Shape::line(
                vec![
                    Pos2::new(center.x - s * 0.92, center.y),
                    Pos2::new(center.x + s * 0.92, center.y),
                ],
                Stroke::new(1.2_f32, color),
            ));
            // Meridianos (arcos aproximados con polilíneas).
            for k in [-0.45_f32, 0.45] {
                let mut pts = Vec::new();
                for i in 0..=12 {
                    let t = i as f32 / 12.0;
                    let ang = std::f32::consts::PI * t;
                    pts.push(Pos2::new(
                        center.x + k * s * ang.sin(),
                        center.y - s * ang.cos(),
                    ));
                }
                painter.add(Shape::line(pts, Stroke::new(1.15_f32, color)));
            }
            painter.add(Shape::line(
                vec![
                    Pos2::new(center.x, center.y - s * 0.92),
                    Pos2::new(center.x, center.y + s * 0.92),
                ],
                Stroke::new(1.2_f32, color),
            ));
        }
        NavIcon::Builds => {
            for (i, dy) in [-0.55_f32, 0.0, 0.55].iter().enumerate() {
                let cy = center.y + dy * s;
                let pts = vec![
                    Pos2::new(center.x, cy - s * 0.42),
                    Pos2::new(center.x + s * 0.82, cy),
                    Pos2::new(center.x, cy + s * 0.42),
                    Pos2::new(center.x - s * 0.82, cy),
                ];
                let fill = if i == 2 { color } else { Color32::TRANSPARENT };
                painter.add(Shape::convex_polygon(
                    pts.clone(),
                    fill,
                    Stroke::new(1.5_f32, color),
                ));
            }
        }
        NavIcon::Settings => {
            for (i, dy) in [-0.6_f32, 0.0, 0.6].iter().enumerate() {
                let cy = center.y + dy * s;
                painter.line_segment(
                    [
                        Pos2::new(center.x - s * 0.9, cy),
                        Pos2::new(center.x + s * 0.9, cy),
                    ],
                    Stroke::new(1.5_f32, color),
                );
                let knob_x = match i {
                    0 => center.x - s * 0.35,
                    1 => center.x + s * 0.4,
                    _ => center.x - s * 0.05,
                };
                painter.circle_filled(Pos2::new(knob_x, cy), 2.6, color);
            }
        }
        NavIcon::Console => {
            let r = Rect::from_center_size(center, Vec2::new(s * 1.8, s * 1.45));
            painter.rect_stroke(
                r,
                CornerRadius::same(3),
                Stroke::new(1.5_f32, color),
                StrokeKind::Inside,
            );
            painter.add(Shape::line(
                vec![
                    Pos2::new(r.min.x + 4.0, r.min.y + 5.0),
                    Pos2::new(r.min.x + 9.0, r.center().y),
                    Pos2::new(r.min.x + 4.0, r.max.y - 5.0),
                ],
                Stroke::new(1.5_f32, color),
            ));
            painter.line_segment(
                [
                    Pos2::new(r.center().x + 1.0, r.max.y - 6.0),
                    Pos2::new(r.max.x - 4.0, r.max.y - 6.0),
                ],
                Stroke::new(1.5_f32, color),
            );
        }
    }
}

// ============================================================================
//  Avatar voxel procedural
// ============================================================================

/// Cara voxel 10×10 estilo skin clásico (sin cargar assets).
pub fn paint_face(painter: &Painter, rect: Rect, time: f32) {
    let bg = rect.expand(2.0);
    painter.circle_filled(
        bg.center(),
        bg.width() * 0.56,
        Color32::from_rgb(17, 14, 12),
    );
    painter.circle_stroke(
        bg.center(),
        bg.width() * 0.56,
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(86, 224, 204, 70)),
    );
    let cell = rect.width() / 10.0;
    let origin = rect.min;
    let skin = Color32::from_rgb(198, 154, 114);
    let skin_shadow = Color32::from_rgb(166, 124, 90);
    let hair = Color32::from_rgb(58, 42, 32);
    let hair_hi = Color32::from_rgb(84, 62, 46);
    let eye = Color32::from_rgb(38, 30, 28);
    let eye_glint = Color32::from_rgb(120, 214, 204);
    let blink = (time % 4.6) < 0.13;
    let put = |gx: usize, gy: usize, c: Color32| {
        let cell_rect = Rect::from_min_size(
            origin + Vec2::new(gx as f32 * cell, gy as f32 * cell),
            Vec2::splat(cell + 0.35),
        );
        painter.rect_filled(cell_rect, CornerRadius::ZERO, c);
    };
    // Pelo superior (3 filas) con volumen.
    for gy in 0..3 {
        for gx in 1..9 {
            let c = if gy == 0 || gx == 1 || gx == 8 {
                hair
            } else {
                hair_hi
            };
            put(gx, gy, c);
        }
    }
    // Sienes.
    put(1, 3, hair);
    put(8, 3, hair);
    // Cara.
    for gy in 3..8 {
        for gx in 2..8 {
            put(
                gx,
                gy,
                if gy >= 6 && (gx <= 2 || gx >= 7) {
                    skin_shadow
                } else {
                    skin
                },
            );
        }
    }
    // Ojos.
    if blink {
        put(3, 5, skin_shadow);
        put(4, 5, skin_shadow);
        put(6, 5, skin_shadow);
        put(7, 5, skin_shadow);
    } else {
        put(3, 5, eye);
        put(4, 5, eye_glint);
        put(6, 5, eye);
        put(7, 5, eye);
    }
    // Nariz y boca.
    put(5, 6, skin_shadow);
    put(4, 7, skin_shadow);
    put(5, 7, Color32::from_rgb(150, 92, 76));
    put(6, 7, skin_shadow);
    // Barbilla.
    put(3, 8, skin_shadow);
    put(6, 8, skin_shadow);
}

// ============================================================================
//  Chips, botones y tarjetas
// ============================================================================

/// Chip compacto con estado seleccionable.
pub fn chip(ui: &mut Ui, label: &str, selected: bool, accent: Color32, width: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 27.0), Sense::click());
    let p = ui.painter();
    let hovered = resp.hovered();
    let fill = if selected {
        Color32::from_rgba_unmultiplied(
            accent.r(),
            accent.g(),
            accent.b(),
            if hovered { 44 } else { 32 },
        )
    } else if hovered {
        Color32::from_rgba_unmultiplied(255, 255, 255, 16)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 7)
    };
    p.rect_filled(rect, CornerRadius::same(7), fill);
    if selected {
        p.rect_stroke(
            rect,
            CornerRadius::same(7),
            Stroke::new(
                1.0_f32,
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 170),
            ),
            StrokeKind::Inside,
        );
    }
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(11.5),
        if selected {
            VoxPalette::TEXT
        } else {
            VoxPalette::MUTED
        },
    );
    resp
}

/// Selector de preset compacto para el dock de Inicio.
pub fn compact_preset_picker(
    ui: &mut Ui,
    current: vox_core::GraphicsPreset,
) -> Option<vox_core::GraphicsPreset> {
    use vox_core::GraphicsPreset;
    const OPTIONS: [(GraphicsPreset, &str, f32); 3] = [
        (GraphicsPreset::Low, "Fluido", 74.0),
        (GraphicsPreset::High, "Equilibrado", 102.0),
        (GraphicsPreset::Ultra, "Épico", 70.0),
    ];
    let effective = match current {
        GraphicsPreset::Medium => GraphicsPreset::High,
        GraphicsPreset::Extreme => GraphicsPreset::Ultra,
        other => other,
    };
    let mut picked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (preset, label, width) in OPTIONS {
            let selected = effective == preset;
            let resp = chip(ui, label, selected, VoxPalette::TEAL, width);
            let tip = match preset {
                GraphicsPreset::Low => "Fluido — máximos FPS, sin RTGI ni sombras DDA.",
                GraphicsPreset::High => "Equilibrado — 4x MSAA, sombras DDA y RTGI de 2 rebotes.",
                _ => "Épico — distancia extendida, God-Rays volumétricos y Bloom.",
            };
            if resp.on_hover_text(tip).clicked() {
                picked = Some(preset);
            }
        }
    });
    picked
}

/// Chip de instalación activa (estructura de “versión” del launcher de MC).
pub fn build_chip(
    ui: &mut Ui,
    name: &str,
    channel: &str,
    channel_color: Color32,
    width: f32,
) -> Response {
    let size = Vec2::new(width, 54.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    glass_card(
        p,
        rect,
        8,
        if hovered {
            VoxPalette::CARD_HI
        } else {
            VoxPalette::CARD
        },
        if hovered {
            VoxPalette::BORDER_HI
        } else {
            VoxPalette::BORDER
        },
        false,
    );

    // Caja de icono con cubo isométrico simple.
    let icon_box = Rect::from_center_size(
        Pos2::new(rect.min.x + 25.0, rect.center().y),
        Vec2::splat(32.0),
    );
    p.rect_filled(
        icon_box,
        CornerRadius::same(6),
        Color32::from_rgb(18, 15, 13),
    );
    let c = icon_box.center();
    let s = 8.0;
    p.add(Shape::convex_polygon(
        vec![
            Pos2::new(c.x, c.y - s * 1.1),
            Pos2::new(c.x + s, c.y - s * 0.5),
            Pos2::new(c.x, c.y + s * 0.1),
            Pos2::new(c.x - s, c.y - s * 0.5),
        ],
        Color32::from_rgb(120, 200, 104),
        Stroke::new(1.0_f32, Color32::from_rgb(70, 130, 62)),
    ));
    p.add(Shape::convex_polygon(
        vec![
            Pos2::new(c.x - s, c.y - s * 0.5),
            Pos2::new(c.x, c.y + s * 0.1),
            Pos2::new(c.x, c.y + s * 1.15),
            Pos2::new(c.x - s, c.y + s * 0.55),
        ],
        Color32::from_rgb(74, 128, 62),
        Stroke::new(1.0_f32, Color32::from_rgb(46, 84, 40)),
    ));
    p.add(Shape::convex_polygon(
        vec![
            Pos2::new(c.x + s, c.y - s * 0.5),
            Pos2::new(c.x, c.y + s * 0.1),
            Pos2::new(c.x, c.y + s * 1.15),
            Pos2::new(c.x + s, c.y + s * 0.55),
        ],
        Color32::from_rgb(96, 162, 78),
        Stroke::new(1.0_f32, Color32::from_rgb(56, 98, 48)),
    ));

    let text_x = icon_box.max.x + 9.0;
    let max_w = (rect.max.x - text_x - 18.0).max(40.0);
    p.text(
        Pos2::new(text_x, rect.center().y - 9.0),
        Align2::LEFT_CENTER,
        truncate(p, name, FontId::proportional(13.5), max_w),
        FontId::proportional(13.5),
        VoxPalette::TEXT,
    );
    p.text(
        Pos2::new(text_x, rect.center().y + 9.0),
        Align2::LEFT_CENTER,
        channel,
        FontId::proportional(10.5),
        channel_color,
    );
    // Chevron.
    let ch = Pos2::new(rect.max.x - 12.0, rect.center().y);
    p.line_segment(
        [
            Pos2::new(ch.x - 3.0, ch.y - 4.0),
            Pos2::new(ch.x + 2.0, ch.y),
        ],
        Stroke::new(1.5_f32, VoxPalette::MUTED),
    );
    p.line_segment(
        [
            Pos2::new(ch.x + 2.0, ch.y),
            Pos2::new(ch.x - 3.0, ch.y + 4.0),
        ],
        Stroke::new(1.5_f32, VoxPalette::MUTED),
    );

    resp.on_hover_text("Cambiar instalación activa")
}

/// Datos mínimos de una tarjeta de novedades.
pub struct NewsCard<'a> {
    pub tag: &'a str,
    pub title: &'a str,
    pub excerpt: &'a str,
    pub accent: Color32,
    pub uv: Rect,
}

/// Tarjeta de noticias con miniatura del hero (misma estética que el news feed del launcher oficial).
pub fn news_card(ui: &mut Ui, item: &NewsCard<'_>, hero: &TextureHandle, size: Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hover_t = ui
        .ctx()
        .animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    let lifted = rect.translate(Vec2::new(0.0, -2.0 * hover_t));
    let p = ui.painter();
    glass_card(
        p,
        lifted,
        10,
        if hover_t > 0.5 {
            VoxPalette::CARD_HI
        } else {
            VoxPalette::CARD
        },
        VoxPalette::BORDER_HI,
        false,
    );

    // Miniatura a la izquierda, recortada del hero.
    let thumb = Rect::from_min_size(lifted.min + Vec2::splat(10.0), Vec2::splat(size.y - 20.0));
    p.image(hero.id(), thumb, item.uv, Color32::from_rgb(232, 228, 220));
    p.rect_stroke(
        thumb,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
        StrokeKind::Inside,
    );
    vertical_gradient(
        p,
        Rect::from_min_max(Pos2::new(thumb.min.x, thumb.max.y - 46.0), thumb.max),
        Color32::TRANSPARENT,
        Color32::from_rgba_unmultiplied(10, 8, 7, 190),
    );

    let text_x = thumb.max.x + 10.0;
    let avail_w = (lifted.max.x - text_x - 10.0).max(60.0);
    let compact = size.x < 300.0;
    // Etiqueta de categoría.
    let tag_font = FontId::proportional(9.5);
    let tag_w = p
        .layout_no_wrap(item.tag.to_uppercase(), tag_font.clone(), item.accent)
        .size()
        .x
        + 12.0;
    let tag_rect = Rect::from_min_size(
        Pos2::new(text_x, lifted.min.y + 12.0),
        Vec2::new(tag_w, 17.0),
    );
    p.rect_filled(
        tag_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(item.accent.r(), item.accent.g(), item.accent.b(), 26),
    );
    p.text(
        tag_rect.center(),
        Align2::CENTER_CENTER,
        item.tag.to_uppercase(),
        tag_font,
        item.accent,
    );

    let title_font = FontId::proportional(if compact { 12.5 } else { 14.0 });
    let galley = p.layout(
        item.title.to_string(),
        title_font.clone(),
        VoxPalette::TEXT,
        avail_w,
    );
    let title_pos = Pos2::new(text_x, tag_rect.max.y + 4.0);
    p.galley(title_pos, galley, VoxPalette::TEXT);

    if !compact {
        let ex_font = FontId::proportional(11.0);
        let ex_galley = p.layout(
            item.excerpt.to_string(),
            ex_font,
            VoxPalette::MUTED,
            avail_w,
        );
        p.galley(
            Pos2::new(text_x, title_pos.y + 40.0),
            ex_galley,
            VoxPalette::MUTED,
        );
    }

    p.text(
        Pos2::new(text_x, lifted.max.y - 16.0),
        Align2::LEFT_CENTER,
        "Leer más >",
        FontId::proportional(10.5),
        if resp.hovered() {
            VoxPalette::TEAL
        } else {
            VoxPalette::FAINT
        },
    );
    resp
}

/// Barra de progreso animada (fase de lanzamiento).
pub fn progress_bar(painter: &Painter, rect: Rect, t: f32, accent: Color32) {
    let t = t.clamp(0.0, 1.0);
    painter.rect_filled(
        rect,
        CornerRadius::same((rect.height() * 0.5) as u8),
        Color32::from_rgb(38, 32, 27),
    );
    let fill = Rect::from_min_size(rect.min, Vec2::new(rect.width() * t, rect.height()));
    if fill.width() > 0.5 {
        painter.rect_filled(
            fill,
            CornerRadius::same((rect.height() * 0.5) as u8),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 230),
        );
        if fill.width() > 6.0 {
            painter.circle_filled(
                Pos2::new(fill.max.x - rect.height() * 0.5, rect.center().y),
                rect.height() * 0.28,
                Color32::from_rgb(255, 255, 255),
            );
        }
    }
}

/// Botón principal con relleno de acento (CTA).
pub fn solid_button(ui: &mut Ui, label: &str, width: f32, accent: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 32.0), Sense::click());
    let hovered = resp.hovered();
    let pressed = resp.is_pointer_button_down_on();
    let r = rect.translate(Vec2::new(0.0, if pressed { 1.0 } else { 0.0 }));
    let p = ui.painter();
    let base = if hovered {
        Color32::from_rgb(
            (accent.r() as f32 * 1.08).min(255.0) as u8,
            (accent.g() as f32 * 1.08).min(255.0) as u8,
            (accent.b() as f32 * 1.08).min(255.0) as u8,
        )
    } else {
        accent
    };
    p.rect_filled(
        r,
        CornerRadius::same(8),
        Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 236),
    );
    p.rect_stroke(
        r,
        CornerRadius::same(8),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 40)),
        StrokeKind::Inside,
    );
    let text_col = if accent.r() as u32 + accent.g() as u32 + accent.b() as u32 > 380 {
        Color32::from_rgb(22, 18, 15)
    } else {
        VoxPalette::TEXT
    };
    p.text(
        r.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.5),
        text_col,
    );
    resp
}

/// Botón secundario de cristal.
pub fn ghost_button(ui: &mut Ui, label: &str, width: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    p.rect_filled(
        rect,
        CornerRadius::same(8),
        Color32::from_rgba_unmultiplied(255, 255, 255, if hovered { 22 } else { 9 }),
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(
            1.0_f32,
            if hovered {
                VoxPalette::BORDER_HI
            } else {
                VoxPalette::BORDER
            },
        ),
        StrokeKind::Inside,
    );
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(11.5),
        if hovered {
            VoxPalette::TEXT
        } else {
            VoxPalette::MUTED
        },
    );
    resp
}

/// Texto truncado con elipsis según un ancho máximo.
pub fn truncate(painter: &Painter, text: &str, font: FontId, max_w: f32) -> String {
    if max_w <= 0.0 {
        return String::new();
    }
    let full = painter.layout_no_wrap(text.to_string(), font.clone(), VoxPalette::TEXT);
    if full.size().x <= max_w {
        return text.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut next = out.clone();
        next.push(ch);
        next.push('…');
        let w = painter
            .layout_no_wrap(next.clone(), font.clone(), VoxPalette::TEXT)
            .size()
            .x;
        if w > max_w {
            break;
        }
        out.push(ch);
    }
    out.push_str("..");
    out
}
