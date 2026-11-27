//! Cofre de Bloques simplificado (`E` / `Tab`) con iconos 3D isométricos nítidos,
//! objetivos táctiles amplios, chips rápidos de categoría (`Todos`, `Piedra`, `Madera`,
//! `Flora`, `Luz`, `Cristal`, `Metal`, `Portales`, `Agua`) y búsqueda instantánea para
//! los 105 materiales colocables.

use egui::{Align2, Color32, FontId, Order, Pos2, Rect, Sense, Vec2};
use vox_voxel::VoxelId;

use crate::pixel_art::{grass_crest_texture, paint_voxel_icon};
use crate::theme::{
    VoxPalette, draw_modal_backdrop, material_category_color, pill_badge, voxel_emissive_glow,
};
use crate::widgets::{
    draw_grass_crowned_panel, draw_oak_timber_panel, draw_pixel_bevel_box, paint_pixel_sparkle,
    vox_chip_button, vox_terracotta_button, vox_wood_button,
};
use crate::{HudState, InventorySort, UiAction};

/// Chips rápidos de categoría mostrados en la barra del Cofre de Bloques.
pub const INVENTORY_CATEGORY_CHIPS: [&str; 9] = [
    "Todos",
    "Piedra",
    "Madera",
    "Flora",
    "Luz",
    "Cristal",
    "Metal",
    "Portales",
    "Agua",
];

/// Comprueba si un material pertenece a uno de los 9 chips rápidos de categoría.
pub fn material_matches_chip(voxel: VoxelId, chip: &str) -> bool {
    if chip.is_empty() || chip.eq_ignore_ascii_case("Todos") {
        return true;
    }
    let cat = voxel.visual().category;
    match chip {
        "Piedra" => matches!(cat, "Stone" | "Ruin" | "Soil"),
        "Madera" => cat == "Wood",
        "Flora" => matches!(cat, "Flora" | "Foliage"),
        "Luz" => cat == "Emissive" || (voxel.is_emissive() && cat != "Portal"),
        "Cristal" => cat == "Glass",
        "Metal" => cat == "Metal",
        "Portales" => cat == "Portal",
        "Agua" => cat == "Water" || voxel.is_water(),
        other => cat.eq_ignore_ascii_case(other),
    }
}

/// Nombre amigable en español para la categoría de un bloque.
fn friendly_category_label(category: &str) -> &'static str {
    match category {
        "Stone" => "Piedra",
        "Soil" => "Tierra",
        "Wood" => "Madera",
        "Foliage" => "Follaje",
        "Flora" => "Flora",
        "Water" => "Agua",
        "Emissive" => "Luz",
        "Ruin" => "Ruina",
        "Metal" => "Metal",
        "Glass" => "Cristal",
        "Portal" => "Portales",
        _ => "Bloque",
    }
}

/// Filtra y ordena el catálogo de 105 materiales colocables según búsqueda y criterio.
pub fn filtered_materials(query: &str, sort: InventorySort) -> Vec<VoxelId> {
    filtered_materials_by_chip(query, "", sort)
}

/// Filtra por chip de categoría + búsqueda instantánea (soporta nombres en inglés y categorías en español).
pub fn filtered_materials_by_chip(
    query: &str,
    category_chip: &str,
    sort: InventorySort,
) -> Vec<VoxelId> {
    let q = query.trim().to_ascii_lowercase();
    let mut items: Vec<VoxelId> = VoxelId::ALL_PLACEABLE
        .iter()
        .copied()
        .filter(|&id| {
            if !material_matches_chip(id, category_chip) {
                return false;
            }
            if q.is_empty() {
                return true;
            }
            let vis = id.visual();
            vis.display_name.to_ascii_lowercase().contains(&q)
                || vis.category.to_ascii_lowercase().contains(&q)
                || friendly_category_label(vis.category)
                    .to_ascii_lowercase()
                    .contains(&q)
        })
        .collect();

    match sort {
        InventorySort::NameAZ => {
            items.sort_by(|a, b| a.visual().display_name.cmp(b.visual().display_name));
        }
        InventorySort::Category => {
            items.sort_by(|a, b| {
                let va = a.visual();
                let vb = b.visual();
                va.category
                    .cmp(vb.category)
                    .then_with(|| va.display_name.cmp(vb.display_name))
            });
        }
    }
    items
}

/// Dibuja la ventana modal simplificada del Cofre de Bloques (`E` / `Tab`).
pub fn draw_inventory_modal(
    ctx: &egui::Context,
    hud: &mut HudState,
    actions: &mut Vec<UiAction>,
) {
    draw_modal_backdrop(ctx, "vox_inventory_backdrop");

    let screen = ctx.screen_rect();
    let min_modal_w = (screen.width() - 32.0).clamp(320.0, 680.0);
    let modal_w = (screen.width() - 64.0).clamp(min_modal_w, 860.0);
    let modal_h = (screen.height() - 72.0).clamp(450.0, 640.0);

    egui::Area::new(egui::Id::new("vox_inventory_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_height(modal_h);

                // 1. Cabecera limpia con icono 3D del bloque activo
                ui.horizontal(|ui| {
                    let (emblem_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(36.0), Sense::hover());
                    draw_pixel_bevel_box(
                        ui.painter(),
                        emblem_rect,
                        VoxPalette::BG_INPUT,
                        VoxPalette::BEVEL_DARK,
                        VoxPalette::BEVEL_LIGHT,
                        VoxPalette::OUTLINE_DARK,
                        1.5,
                    );
                    let active_voxel = hud.selected_voxel();
                    if active_voxel.is_air() {
                        let crest = grass_crest_texture(ctx);
                        ui.painter().image(
                            crest,
                            emblem_rect.shrink(2.0),
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    } else {
                        paint_voxel_icon(ctx, ui.painter(), emblem_rect.shrink(3.0), active_voxel);
                    }

                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("Cofre de Bloques")
                            .size(19.0)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );

                    let active_slot_num = hud.selected_slot + 1;
                    let active_name = if active_voxel.is_air() {
                        "Vacío"
                    } else {
                        active_voxel.visual().display_name
                    };
                    pill_badge(
                        ui,
                        &format!("#{active_slot_num} · {active_name}"),
                        VoxPalette::GOLD_BRIGHT,
                        VoxPalette::ACCENT_AMBER_BG,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if vox_wood_button(ui, "Cerrar (E)", false).clicked() {
                            hud.inventory_open = false;
                            actions.push(UiAction::ResumeGame);
                        }
                    });
                });

                ui.add_space(10.0);

                // 2. Búsqueda instantánea + ordenación ligera
                let materials = filtered_materials_by_chip(
                    &hud.search_query,
                    &hud.inventory_category,
                    hud.sort,
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let search_edit = egui::TextEdit::singleline(&mut hud.search_query)
                        .hint_text("Buscar bloque...")
                        .desired_width(240.0);
                    ui.add(search_edit);

                    if !hud.search_query.is_empty() && vox_chip_button(ui, "×", false).clicked() {
                        hud.search_query.clear();
                    }

                    ui.add_space(4.0);
                    if vox_chip_button(ui, "A-Z", hud.sort == InventorySort::NameAZ).clicked() {
                        hud.sort = InventorySort::NameAZ;
                    }
                    if vox_chip_button(ui, "Tipo", hud.sort == InventorySort::Category).clicked() {
                        hud.sort = InventorySort::Category;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{} bloques", materials.len()))
                                .size(12.0)
                                .color(VoxPalette::TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(7.0);

                // 3. Chips rápidos de categoría (Todos, Piedra, Madera, Flora, Luz, Agua)
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                    for chip in INVENTORY_CATEGORY_CHIPS {
                        let active = if chip == "Todos" {
                            hud.inventory_category.is_empty()
                        } else {
                            hud.inventory_category == chip
                        };
                        if vox_chip_button(ui, chip, active).clicked() {
                            hud.inventory_category = if chip == "Todos" {
                                String::new()
                            } else {
                                chip.to_string()
                            };
                        }
                    }
                });

                ui.add_space(10.0);

                // 4. Rejilla espaciosa con objetivos grandes e iconos 3D nítidos
                let grid_height = (ui.available_height() - 74.0).max(160.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_inventory_grid_scroll")
                    .max_height(grid_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if materials.is_empty() {
                            ui.add_space(42.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    egui::RichText::new("Ningún bloque coincide con tu filtro.")
                                        .color(VoxPalette::TEXT_MUTED),
                                );
                            });
                            return;
                        }

                        let spacing = 10.0;
                        let card_h = 68.0;
                        let avail_w = (ui.available_width() - 12.0).max(320.0);
                        let cols = ((avail_w + spacing) / (194.0 + spacing))
                            .floor()
                            .max(2.0) as usize;
                        let card_w = ((avail_w - spacing * (cols.saturating_sub(1) as f32))
                            / cols as f32)
                            .max(168.0);
                        let equipped = hud.selected_voxel();

                        egui::Grid::new("vox_inventory_material_grid")
                            .spacing(Vec2::new(spacing, spacing))
                            .show(ui, |ui| {
                                for (idx, voxel) in materials.iter().copied().enumerate() {
                                    let vis = voxel.visual();
                                    let is_equipped = voxel == equipped;
                                    let (rect, mut resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, card_h),
                                        Sense::click(),
                                    );
                                    resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if resp.clicked() {
                                        hud.assign_active_slot(voxel);
                                    }

                                    let painter = ui.painter();
                                    let (fill, hi, lo, outer) = if is_equipped {
                                        (
                                            Color32::from_rgb(56, 46, 28),
                                            VoxPalette::GRASS_HIGHLIGHT,
                                            VoxPalette::OAK_DARK,
                                            VoxPalette::GOLD_SUN,
                                        )
                                    } else if resp.hovered() {
                                        (
                                            VoxPalette::BG_CARD_HOVER,
                                            VoxPalette::OAK_HIGHLIGHT,
                                            VoxPalette::BEVEL_DARK,
                                            VoxPalette::GOLD_SUN,
                                        )
                                    } else {
                                        (
                                            VoxPalette::BG_CARD,
                                            Color32::from_rgb(84, 68, 51),
                                            VoxPalette::BEVEL_DARK,
                                            VoxPalette::OUTLINE_DARK,
                                        )
                                    };
                                    draw_pixel_bevel_box(painter, rect, fill, hi, lo, outer, 1.5);

                                    // Casilla amplia de nogal para el icono 3D del bloque
                                    let slot_well = Rect::from_min_size(
                                        Pos2::new(rect.min.x + 10.0, rect.center().y - 23.0),
                                        Vec2::splat(46.0),
                                    );
                                    draw_pixel_bevel_box(
                                        painter,
                                        slot_well,
                                        VoxPalette::BG_INPUT,
                                        VoxPalette::BEVEL_DARK,
                                        Color32::from_rgb(76, 62, 48),
                                        VoxPalette::OUTLINE_DARK,
                                        1.0,
                                    );
                                    paint_voxel_icon(
                                        ctx,
                                        painter,
                                        slot_well.shrink(4.0),
                                        voxel,
                                    );

                                    let text_x = slot_well.max.x + 10.0;
                                    let max_text_w = (rect.max.x - text_x - 8.0).max(80.0);
                                    let name_font = FontId::proportional(12.0);
                                    let display_label = fit_inventory_label(
                                        painter,
                                        vis.display_name,
                                        &name_font,
                                        max_text_w,
                                    );
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 15.0),
                                        Align2::LEFT_TOP,
                                        display_label,
                                        name_font,
                                        VoxPalette::TEXT_PRIMARY,
                                    );

                                    let cat_col = material_category_color(vis.category);
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 36.0),
                                        Align2::LEFT_TOP,
                                        friendly_category_label(vis.category),
                                        FontId::proportional(11.0),
                                        cat_col,
                                    );

                                    if let Some(glow) = voxel_emissive_glow(voxel) {
                                        paint_pixel_sparkle(
                                            painter,
                                            Pos2::new(rect.max.x - 12.0, rect.max.y - 12.0),
                                            4.5,
                                            VoxPalette::GOLD_BRIGHT.lerp_to_gamma(glow, 0.40),
                                        );
                                    }

                                    resp.on_hover_text(format!(
                                        "{} · {}\nClick para equipar en Slot #{}",
                                        vis.display_name,
                                        friendly_category_label(vis.category),
                                        hud.selected_slot + 1
                                    ));

                                    if (idx + 1) % cols == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                        ui.add_space(6.0);
                    });

                ui.add_space(8.0);

                // 5. Dock inferior limpio de roble con los 9 espacios de hotbar
                draw_oak_timber_panel(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(
                            egui::RichText::new("Hotbar")
                                .size(12.5)
                                .strong()
                                .color(VoxPalette::TEXT_PRIMARY),
                        );
                        ui.add_space(6.0);
                        for slot_idx in 0..9 {
                            let voxel = hud.hotbar[slot_idx];
                            let selected = hud.selected_slot == slot_idx;
                            let (rect, mut resp) =
                                ui.allocate_exact_size(Vec2::splat(38.0), Sense::click());
                            resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                            if resp.clicked() {
                                hud.selected_slot = slot_idx;
                            }
                            let painter = ui.painter();
                            if selected {
                                draw_pixel_bevel_box(
                                    painter,
                                    rect,
                                    Color32::from_rgb(56, 45, 29),
                                    VoxPalette::GOLD_BRIGHT,
                                    VoxPalette::OAK_DARK,
                                    VoxPalette::GOLD_SUN,
                                    2.0,
                                );
                            } else {
                                draw_pixel_bevel_box(
                                    painter,
                                    rect,
                                    VoxPalette::BG_INPUT,
                                    VoxPalette::BEVEL_DARK,
                                    Color32::from_rgb(76, 62, 48),
                                    VoxPalette::OUTLINE_DARK,
                                    1.0,
                                );
                            }
                            paint_voxel_icon(ctx, painter, rect.shrink(4.0), voxel);
                            painter.text(
                                Pos2::new(rect.min.x + 4.0, rect.min.y + 2.0),
                                Align2::LEFT_TOP,
                                (slot_idx + 1).to_string(),
                                FontId::monospace(9.0),
                                if selected {
                                    VoxPalette::GOLD_BRIGHT
                                } else {
                                    VoxPalette::TEXT_MUTED
                                },
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if vox_terracotta_button(ui, "Vaciar").clicked() {
                                hud.assign_active_slot(VoxelId::AIR);
                            }
                        });
                    });
                });
            });
        });
}

/// Ajusta un nombre de bloque al ancho disponible en píxeles (~20-22 caracteres completos en
/// tarjetas normales) preservando siempre el sufijo distintivo si requiere compactarse.
pub(crate) fn fit_inventory_label(
    painter: &egui::Painter,
    text: &str,
    font: &FontId,
    max_width: f32,
) -> String {
    let fits = |candidate: &str| {
        painter
            .layout_no_wrap(candidate.to_string(), font.clone(), Color32::WHITE)
            .size()
            .x
            <= max_width
    };
    if fits(text) {
        return text.to_string();
    }

    // Compactación inteligente conservando palabras clave diferenciadoras (ej. Cyan/Amber/Violet, Frame/Core)
    let compact = compact_block_label(text);
    if fits(&compact) {
        return compact;
    }

    let chars: Vec<char> = compact.chars().collect();
    let mut best = String::new();
    for len in (4..chars.len()).rev() {
        let candidate = format!("{}…", chars[..len].iter().collect::<String>().trim_end());
        if fits(&candidate) {
            best = candidate;
            break;
        }
    }
    if best.is_empty() {
        truncate_label(&compact, 18)
    } else {
        best
    }
}

/// Abrevia solo prefijos largos repetitivos manteniendo intacto el color/variante distintiva.
pub(crate) fn compact_block_label(text: &str) -> String {
    if let Some(rest) = text.strip_suffix(" Stained Glass") {
        return format!("{rest} Glass");
    }
    if let Some(rest) = text.strip_suffix(" Glow Mushroom") {
        return format!("{rest} Glow Shroom");
    }
    if let Some(rest) = text.strip_prefix("Aether Portal ") {
        return format!("Aether P. {rest}");
    }
    if let Some(rest) = text.strip_prefix("Umbra Portal ") {
        return format!("Umbra P. {rest}");
    }
    text.to_string()
}

fn truncate_label(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}
