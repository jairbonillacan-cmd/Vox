//! Inventario artesanal estilo cofre de taller (`E` / `Tab`) con iconos 3D isométricos
//! reales para los 70 materiales colocables (`VoxelId::ALL_PLACEABLE`).

use egui::{Align2, Color32, FontId, Order, Pos2, Rect, Sense, Vec2};
use vox_voxel::VoxelId;

use crate::pixel_art::{grass_crest_texture, paint_voxel_icon};
use crate::theme::{
    VoxPalette, draw_modal_backdrop, material_category_color, pill_badge, voxel_emissive_glow,
};
use crate::widgets::{
    draw_grass_crowned_panel, draw_oak_timber_panel, draw_pixel_bevel_box, paint_pixel_sparkle,
    vox_terracotta_button, vox_wood_button,
};
use crate::{HudState, InventorySort};

/// Filtra y ordena el catálogo de 70 materiales colocables según búsqueda y criterio.
pub fn filtered_materials(query: &str, sort: InventorySort) -> Vec<VoxelId> {
    let q = query.trim().to_ascii_lowercase();
    let mut items: Vec<VoxelId> = VoxelId::ALL_PLACEABLE
        .iter()
        .copied()
        .filter(|id| {
            if q.is_empty() {
                return true;
            }
            let vis = id.visual();
            vis.display_name.to_ascii_lowercase().contains(&q)
                || vis.category.to_ascii_lowercase().contains(&q)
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

/// Dibuja la ventana modal del cofre de bloques (`E` / `Tab`).
pub fn draw_inventory_modal(ctx: &egui::Context, hud: &mut HudState) {
    draw_modal_backdrop(ctx, "vox_inventory_backdrop");

    let screen = ctx.screen_rect();
    let modal_w = (screen.width() - 64.0).clamp(500.0, 860.0);
    let modal_h = (screen.height() - 72.0).clamp(430.0, 620.0);

    egui::Area::new(egui::Id::new("vox_inventory_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            draw_grass_crowned_panel(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_height(modal_h);

                // Cabecera estilo cofre de bloques
                ui.horizontal(|ui| {
                    let (emblem_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(38.0), Sense::hover());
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

                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("Cofre de Bloques")
                            .size(19.5)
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
                        &format!("Slot #{active_slot_num} · {active_name}"),
                        VoxPalette::GOLD_BRIGHT,
                        VoxPalette::ACCENT_AMBER_BG,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if vox_wood_button(ui, "Cerrar (E)", false).clicked() {
                            hud.inventory_open = false;
                        }
                    });
                });

                ui.add_space(8.0);

                // Barra de búsqueda y botones de ordenación en madera tallada
                let materials = filtered_materials(&hud.search_query, hud.sort);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let search_edit = egui::TextEdit::singleline(&mut hud.search_query)
                        .hint_text("Buscar entre 70 bloques...")
                        .desired_width(270.0);
                    ui.add(search_edit);

                    if !hud.search_query.is_empty() && vox_wood_button(ui, "X", false).clicked() {
                        hud.search_query.clear();
                    }

                    ui.add_space(4.0);
                    if vox_wood_button(ui, "A-Z", hud.sort == InventorySort::NameAZ).clicked() {
                        hud.sort = InventorySort::NameAZ;
                    }
                    if vox_wood_button(ui, "Categoría", hud.sort == InventorySort::Category)
                        .clicked()
                    {
                        hud.sort = InventorySort::Category;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {} bloques",
                                materials.len(),
                                VoxelId::ALL_PLACEABLE.len()
                            ))
                            .size(12.0)
                            .color(VoxPalette::TEXT_SECONDARY),
                        );
                    });
                });

                ui.add_space(8.0);

                // Rejilla desplazable con iconos 3D isométricos reales (cero recorte inferior)
                let grid_height = (ui.available_height() - 72.0).max(160.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_inventory_grid_scroll")
                    .max_height(grid_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if materials.is_empty() {
                            ui.add_space(36.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    egui::RichText::new("Ningún bloque coincide con la búsqueda.")
                                        .color(VoxPalette::TEXT_MUTED),
                                );
                            });
                            return;
                        }

                        let card_w = 152.0;
                        let card_h = 62.0;
                        let cols =
                            ((ui.available_width() / (card_w + 8.0)).floor() as usize).max(2);
                        let equipped = hud.selected_voxel();

                        egui::Grid::new("vox_inventory_material_grid")
                            .spacing(Vec2::new(8.0, 8.0))
                            .show(ui, |ui| {
                                for (idx, voxel) in materials.iter().copied().enumerate() {
                                    let vis = voxel.visual();
                                    let is_equipped = voxel == equipped;
                                    let (rect, resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, card_h),
                                        Sense::click(),
                                    );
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
                                            Color32::from_rgb(82, 68, 52),
                                            VoxPalette::BEVEL_DARK,
                                            VoxPalette::OUTLINE_DARK,
                                        )
                                    };
                                    draw_pixel_bevel_box(painter, rect, fill, hi, lo, outer, 1.5);

                                    // Casilla tallada para el icono 3D del bloque
                                    let slot_well = Rect::from_min_size(
                                        Pos2::new(rect.min.x + 8.0, rect.center().y - 21.0),
                                        Vec2::splat(42.0),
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
                                        slot_well.shrink(3.0),
                                        voxel,
                                    );

                                    // Nombre cálido y categoría
                                    let text_x = slot_well.max.x + 8.0;
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 13.0),
                                        Align2::LEFT_TOP,
                                        truncate_label(vis.display_name, 13),
                                        FontId::proportional(12.0),
                                        VoxPalette::TEXT_PRIMARY,
                                    );

                                    let cat_col = material_category_color(vis.category);
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 32.0),
                                        Align2::LEFT_TOP,
                                        vis.category,
                                        FontId::proportional(10.5),
                                        cat_col,
                                    );

                                    // Destello pixel-art dorado de 4 puntas para bloques emisivos
                                    if let Some(glow) = voxel_emissive_glow(voxel) {
                                        paint_pixel_sparkle(
                                            painter,
                                            Pos2::new(rect.max.x - 11.0, rect.max.y - 11.0),
                                            4.5,
                                            VoxPalette::GOLD_BRIGHT.lerp_to_gamma(glow, 0.40),
                                        );
                                    }

                                    resp.on_hover_text(format!(
                                        "{} ({})\nRugosidad: {:.2} · Click para equipar en Slot #{}",
                                        vis.display_name,
                                        vis.category,
                                        vis.roughness,
                                        hud.selected_slot + 1
                                    ));

                                    if (idx + 1) % cols == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                        ui.add_space(6.0);
                    });

                ui.add_space(6.0);

                // Dock inferior de roble con los 9 espacios de hotbar en iconos 3D reales
                draw_oak_timber_panel(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(
                            egui::RichText::new("Hotbar")
                                .size(12.5)
                                .strong()
                                .color(VoxPalette::TEXT_PRIMARY),
                        );
                        ui.add_space(4.0);
                        for slot_idx in 0..9 {
                            let voxel = hud.hotbar[slot_idx];
                            let selected = hud.selected_slot == slot_idx;
                            let (rect, resp) =
                                ui.allocate_exact_size(Vec2::splat(38.0), Sense::click());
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
                                    VoxPalette::GRASS_MID,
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
                            paint_voxel_icon(ctx, painter, rect.shrink(5.0), voxel);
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

fn truncate_label(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}
