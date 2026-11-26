//! Inventario buscable de los 70 materiales colocables (`VoxelId::ALL_PLACEABLE`)
//! abierto con `E` o `Tab` para asignar bloques directamente a la hotbar.

use egui::{Align2, Color32, CornerRadius, FontId, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use vox_voxel::VoxelId;

use crate::theme::{
    VoxPalette, draw_modal_backdrop, draw_voxel_block_preview, material_category_color,
    modal_frame, pill_badge, voxel_emissive_glow,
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

/// Dibuja la ventana modal del inventario de materiales (`E` / `Tab`).
pub fn draw_inventory_modal(ctx: &egui::Context, hud: &mut HudState) {
    draw_modal_backdrop(ctx, "vox_inventory_backdrop");

    let screen = ctx.screen_rect();
    let modal_w = (screen.width() - 48.0).clamp(420.0, 820.0);
    let modal_h = (screen.height() - 64.0).clamp(360.0, 560.0);

    egui::Area::new(egui::Id::new("vox_inventory_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            modal_frame().show(ui, |ui| {
                ui.set_width(modal_w);
                ui.set_height(modal_h);

                // Cabecera
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("INVENTARIO DE MATERIALES")
                            .size(18.0)
                            .strong()
                            .color(VoxPalette::TEXT_PRIMARY),
                    );
                    let active_slot_num = hud.selected_slot + 1;
                    let active_name = if hud.selected_voxel().is_air() {
                        "Vacío"
                    } else {
                        hud.selected_voxel().visual().display_name
                    };
                    pill_badge(
                        ui,
                        &format!("Slot #{active_slot_num}: {active_name}"),
                        VoxPalette::ACCENT_AMBER,
                        VoxPalette::ACCENT_AMBER_BG,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Cerrar (E)").clicked() {
                            hud.inventory_open = false;
                        }
                    });
                });

                ui.add_space(8.0);

                // Barra de búsqueda y ordenación
                let materials = filtered_materials(&hud.search_query, hud.sort);
                ui.horizontal(|ui| {
                    let search_edit = egui::TextEdit::singleline(&mut hud.search_query)
                        .hint_text("SEARCH MATERIALS")
                        .desired_width(280.0);
                    ui.add(search_edit);

                    if !hud.search_query.is_empty() && ui.small_button("✕").clicked() {
                        hud.search_query.clear();
                    }

                    ui.add_space(6.0);
                    ui.selectable_value(&mut hud.sort, InventorySort::NameAZ, "NAME A-Z");
                    ui.selectable_value(&mut hud.sort, InventorySort::Category, "CATEGORY");

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {} materiales",
                                materials.len(),
                                VoxelId::ALL_PLACEABLE.len()
                            ))
                            .size(12.0)
                            .color(VoxPalette::TEXT_SECONDARY),
                        );
                    });
                });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                // Rejilla desplazable de bloques
                let grid_height = (modal_h - 178.0).max(160.0);
                egui::ScrollArea::vertical()
                    .id_salt("vox_inventory_grid_scroll")
                    .max_height(grid_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if materials.is_empty() {
                            ui.add_space(36.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    egui::RichText::new("Ningún material coincide con la búsqueda.")
                                        .color(VoxPalette::TEXT_MUTED),
                                );
                            });
                            return;
                        }

                        let card_w = 148.0;
                        let card_h = 62.0;
                        let cols = ((ui.available_width() / (card_w + 8.0)).floor() as usize).max(2);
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
                                    let bg = if is_equipped {
                                        Color32::from_rgba_premultiplied(46, 36, 16, 232)
                                    } else if resp.hovered() {
                                        VoxPalette::BG_CARD_HOVER
                                    } else {
                                        VoxPalette::BG_CARD
                                    };
                                    painter.rect_filled(rect, CornerRadius::same(8), bg);

                                    let border = if is_equipped {
                                        Stroke::new(1.6_f32, VoxPalette::ACCENT_AMBER)
                                    } else if resp.hovered() {
                                        Stroke::new(1.2_f32, VoxPalette::ACCENT_TEAL)
                                    } else {
                                        Stroke::new(1.0_f32, VoxPalette::BORDER_SUBTLE)
                                    };
                                    painter.rect_stroke(
                                        rect,
                                        CornerRadius::same(8),
                                        border,
                                        StrokeKind::Inside,
                                    );

                                    // Swatch 3D del bloque
                                    let swatch_rect = Rect::from_min_size(
                                        Pos2::new(rect.min.x + 10.0, rect.center().y - 16.0),
                                        Vec2::splat(32.0),
                                    );
                                    draw_voxel_block_preview(painter, swatch_rect, voxel);

                                    // Nombre y categoría
                                    let text_x = rect.min.x + 50.0;
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 12.0),
                                        Align2::LEFT_TOP,
                                        truncate_label(vis.display_name, 14),
                                        FontId::proportional(12.0),
                                        VoxPalette::TEXT_PRIMARY,
                                    );

                                    let cat_col = material_category_color(vis.category);
                                    painter.text(
                                        Pos2::new(text_x, rect.min.y + 30.0),
                                        Align2::LEFT_TOP,
                                        vis.category,
                                        FontId::proportional(10.5),
                                        cat_col,
                                    );

                                    // Insignia emisiva
                                    if let Some(glow) = voxel_emissive_glow(voxel) {
                                        painter.text(
                                            Pos2::new(rect.max.x - 8.0, rect.max.y - 8.0),
                                            Align2::RIGHT_BOTTOM,
                                            "✦ LUZ",
                                            FontId::proportional(9.5),
                                            glow,
                                        );
                                    }

                                    resp.on_hover_text(format!(
                                        "{} ({})\nRugosidad: {:.2} • Click para equipar en Slot #{}",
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
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                // Selector rápido de slot de hotbar dentro del inventario
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Hotbar:")
                            .size(12.0)
                            .color(VoxPalette::TEXT_SECONDARY),
                    );
                    for slot_idx in 0..9 {
                        let voxel = hud.hotbar[slot_idx];
                        let selected = hud.selected_slot == slot_idx;
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::splat(36.0), Sense::click());
                        if resp.clicked() {
                            hud.selected_slot = slot_idx;
                        }
                        let painter = ui.painter();
                        painter.rect_filled(
                            rect,
                            CornerRadius::same(6),
                            if selected {
                                VoxPalette::ACCENT_AMBER_BG
                            } else {
                                VoxPalette::BG_INPUT
                            },
                        );
                        let sw = Rect::from_center_size(rect.center(), Vec2::splat(22.0));
                        draw_voxel_block_preview(painter, sw, voxel);
                        painter.rect_stroke(
                            rect,
                            CornerRadius::same(6),
                            Stroke::new(
                                if selected { 1.8 } else { 1.0_f32 },
                                if selected {
                                    VoxPalette::ACCENT_AMBER
                                } else {
                                    VoxPalette::BORDER_SUBTLE
                                },
                            ),
                            StrokeKind::Inside,
                        );
                        painter.text(
                            Pos2::new(rect.min.x + 3.0, rect.min.y + 1.0),
                            Align2::LEFT_TOP,
                            (slot_idx + 1).to_string(),
                            FontId::monospace(9.5),
                            if selected {
                                VoxPalette::ACCENT_AMBER
                            } else {
                                VoxPalette::TEXT_MUTED
                            },
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Vaciar slot").clicked() {
                            hud.assign_active_slot(VoxelId::AIR);
                        }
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
