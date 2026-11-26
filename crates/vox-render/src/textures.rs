//! Generador procedural del `Texture2DArray` pixel-art 16×16 (16 capas).
//! Al usar un `Texture2DArray` con `FilterMode::Nearest` + `fract(uv)` en el shader,
//! los quads fusionados por Binary Greedy Meshing se repiten perfectamente sin sangrado de bordes.

use vox_voxel::tile;

pub const TILE_SIZE: u32 = 16;

#[inline]
fn px_hash(x: u32, y: u32, salt: u32) -> u32 {
    let mut h = x.wrapping_mul(374_761_393)
        ^ y.wrapping_mul(668_265_263)
        ^ salt.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[inline]
fn vary(base: [u8; 3], delta: i32) -> [u8; 4] {
    [
        (base[0] as i32 + delta).clamp(0, 255) as u8,
        (base[1] as i32 + delta).clamp(0, 255) as u8,
        (base[2] as i32 + delta).clamp(0, 255) as u8,
        255,
    ]
}

fn fill_layer(layer: u32, out: &mut [u8]) {
    for y in 0..TILE_SIZE {
        for x in 0..TILE_SIZE {
            let h = px_hash(x, y, layer * 97 + 13);
            let jitter = ((h & 31) as i32) - 16;

            let rgba: [u8; 4] = match layer as u16 {
                // 0: STONE — piedra estratificada natural con micro-grietas
                tile::STONE => {
                    let strata = if y.is_multiple_of(5) { -10 } else if y % 5 == 2 { 6 } else { 0 };
                    let crack = if (h & 255) < 14 { -22 } else { 0 };
                    vary([134, 138, 142], jitter / 2 + strata + crack)
                }
                // 1: GRASS_TOP — verde bosque orgánico con matices cálidos y frescos
                tile::GRASS_TOP => {
                    let blade = if (h & 7) == 0 { 14 } else if (h & 7) == 1 { -12 } else { 0 };
                    let warm = if ((x + y * 3) & 7) == 0 { 8 } else { 0 };
                    [
                        (88i32 + jitter / 2 + blade / 2 + warm).clamp(0, 255) as u8,
                        (142i32 + jitter / 2 + blade).clamp(0, 255) as u8,
                        (62i32 + jitter / 3).clamp(0, 255) as u8,
                        255,
                    ]
                }
                // 2: GRASS_SIDE — franja orgánica de pasto colgante sobre tierra
                tile::GRASS_SIDE => {
                    let fringe = 3 + (px_hash(x, 0, 777) % 3);
                    if y < fringe {
                        vary([90, 144, 62], jitter / 2)
                    } else if y == fringe {
                        vary([64, 96, 48], jitter / 3)
                    } else {
                        let pebble = if (h & 63) == 0 { 16 } else { 0 };
                        vary([118, 86, 62], jitter / 2 + pebble)
                    }
                }
                // 3: DIRT — suelo rico de bosque
                tile::DIRT => {
                    let pebble = if (h & 31) == 0 { 18 } else if (h & 31) == 1 { -14 } else { 0 };
                    vary([116, 84, 60], jitter / 2 + pebble)
                }
                // 4: BIRCH_SIDE — icónica corteza blanca de abedul con rayas oscuras horizontales
                tile::BIRCH_SIDE => {
                    let band_h = px_hash(x / 3, y, 404);
                    let is_stripe = (y % 4 == 1 && (band_h & 7) < 3) || ((band_h & 63) == 0);
                    let is_knot = y == 6 && (x == 9 || x == 10);
                    if is_knot {
                        vary([42, 40, 38], jitter / 4)
                    } else if is_stripe {
                        vary([66, 64, 60], jitter / 3)
                    } else {
                        vary([228, 224, 214], jitter / 3)
                    }
                }
                // 5: BIRCH_TOP — anillos concéntricos de tronco
                tile::BIRCH_TOP => {
                    let dx = x as i32 - 8;
                    let dy = y as i32 - 8;
                    let dist = ((dx * dx + dy * dy) as f32).sqrt() as u32;
                    if x == 0 || y == 0 || x == 15 || y == 15 {
                        vary([215, 210, 200], jitter / 3)
                    } else if dist.is_multiple_of(2) {
                        vary([182, 146, 102], jitter / 3)
                    } else {
                        vary([158, 122, 82], jitter / 3)
                    }
                }
                // 6: LEAVES_GREEN — racimos de hojas con profundidad y luces
                tile::LEAVES_GREEN => {
                    let cluster = px_hash(x / 2, y / 2, 606) & 3;
                    match cluster {
                        0 => vary([42, 92, 44], jitter / 2),
                        1 => vary([66, 128, 52], jitter / 2),
                        2 => vary([84, 148, 60], jitter / 2),
                        _ => vary([54, 108, 46], jitter / 2),
                    }
                }
                // 7: LEAVES_GOLD — follaje dorado-ámbar (bosque de otoño estilo `@jj3maj`)
                tile::LEAVES_GOLD => {
                    let cluster = px_hash(x / 2, y / 2, 707) & 3;
                    match cluster {
                        0 => vary([156, 98, 32], jitter / 2),
                        1 => vary([204, 144, 42], jitter / 2),
                        2 => vary([226, 174, 58], jitter / 2),
                        _ => vary([178, 118, 36], jitter / 2),
                    }
                }
                // 8: OAK_SIDE — corteza oscura vertical
                tile::OAK_SIDE => {
                    let groove = if x.is_multiple_of(3) { -16 } else if x % 3 == 1 { 8 } else { 0 };
                    vary([94, 70, 50], jitter / 2 + groove)
                }
                // 9: WATER — base cristalina azul-turquesa
                tile::WATER => {
                    let ripple = if (x + y).is_multiple_of(5) { 12 } else { 0 };
                    [
                        (44i32 + ripple).clamp(0, 255) as u8,
                        (138i32 + jitter / 3 + ripple).clamp(0, 255) as u8,
                        (168i32 + jitter / 3 + ripple).clamp(0, 255) as u8,
                        210,
                    ]
                }
                // 10: GLOW_MUSHROOM — hongo bioluminiscente cian/turquesa brillante
                tile::GLOW_MUSHROOM => {
                    let spot = (h & 15) == 0;
                    if spot {
                        [180, 255, 252, 255]
                    } else {
                        vary([42, 232, 224], jitter / 2)
                    }
                }
                // 11: SAND — arena cálida costera
                tile::SAND => {
                    let grain = if (h & 15) == 0 { 12 } else if (h & 15) == 1 { -10 } else { 0 };
                    vary([214, 196, 148], jitter / 3 + grain)
                }
                // 12: SLATE — pizarra oscura estratificada para acantilados y monolitos
                tile::SLATE => {
                    let band = if y.is_multiple_of(4) { -12 } else { 4 };
                    vary([76, 84, 96], jitter / 2 + band)
                }
                // 13: RUIN_BRICK — bloques de ruina/monolito con juntas de mortero
                tile::RUIN_BRICK => {
                    let row = y / 4;
                    let offset = (row % 2) * 4;
                    let mortar = y.is_multiple_of(4) || (x + offset).is_multiple_of(8);
                    if mortar {
                        vary([134, 134, 128], jitter / 4)
                    } else {
                        vary([186, 184, 174], jitter / 2)
                    }
                }
                // 14: MOSS_STONE — piedra antigua con parches de musgo
                tile::MOSS_STONE => {
                    let moss = (px_hash(x / 2, y / 2, 1414) & 7) < 3;
                    if moss {
                        vary([72, 124, 58], jitter / 2)
                    } else {
                        vary([124, 128, 130], jitter / 2)
                    }
                }
                // 15: WILDFLOWER_BLUE — pasto con flores silvestres azul cielo
                tile::WILDFLOWER_BLUE => {
                    let is_petal = (x == 4 && y == 5)
                        || (x == 5 && y == 4)
                        || (x == 11 && y == 10)
                        || (x == 12 && y == 11)
                        || (x == 7 && y == 12);
                    let is_center = (x == 4 && y == 4) || (x == 11 && y == 11);
                    if is_center {
                        [245, 224, 120, 255]
                    } else if is_petal {
                        [96, 176, 255, 255]
                    } else {
                        vary([86, 140, 62], jitter / 2)
                    }
                }
                // Capas 16..LAYER_COUNT: colores base temporales (worker-render construirá texturas PBR mipmapped en Wave 1)
                tile::GRANITE => vary([164, 128, 118], jitter / 2),
                tile::LIMESTONE => vary([194, 189, 172], jitter / 2),
                tile::CHALK => vary([232, 230, 220], jitter / 3),
                tile::BASALT | tile::BASALT_TOP => vary([58, 60, 66], jitter / 2),
                tile::OBSIDIAN => vary([30, 24, 40], jitter / 3),
                tile::TERRACOTTA_RED => vary([174, 78, 56], jitter / 2),
                tile::TERRACOTTA_ORANGE => vary([198, 112, 62], jitter / 2),
                tile::TERRACOTTA_OCHRE => vary([204, 158, 82], jitter / 2),
                tile::TERRACOTTA_BROWN => vary([120, 80, 56], jitter / 2),
                tile::SANDSTONE => vary([210, 186, 134], jitter / 2),
                tile::RED_SANDSTONE => vary([188, 108, 70], jitter / 2),
                tile::DARK_RUIN_BRICK => vary([90, 92, 98], jitter / 2),
                tile::ANCIENT_PILLAR_SIDE | tile::ANCIENT_PILLAR_TOP => vary([198, 194, 178], jitter / 2),
                tile::GRASS_AUTUMN_TOP | tile::GRASS_AUTUMN_SIDE => vary([168, 128, 56], jitter / 2),
                tile::GRASS_TAIGA_TOP | tile::GRASS_TAIGA_SIDE => vary([66, 108, 76], jitter / 2),
                tile::GRASS_SAVANNA_TOP | tile::GRASS_SAVANNA_SIDE => vary([168, 158, 76], jitter / 2),
                tile::GRASS_LAVENDER_TOP | tile::GRASS_LAVENDER_SIDE => vary([128, 112, 164], jitter / 2),
                tile::GRASS_SWAMP_TOP | tile::GRASS_SWAMP_SIDE => vary([72, 100, 64], jitter / 2),
                tile::PODZOL_TOP | tile::PODZOL_SIDE => vary([108, 74, 46], jitter / 2),
                tile::MUD => vary([70, 56, 46], jitter / 2),
                tile::WHITE_SAND => vary([235, 230, 212], jitter / 3),
                tile::RED_SAND => vary([194, 108, 62], jitter / 2),
                tile::ASH => vary([84, 84, 90], jitter / 2),
                tile::SNOW | tile::SNOW_GRASS_SIDE => vary([240, 245, 252], jitter / 4),
                tile::PACKED_ICE => vary([164, 208, 240], jitter / 3),
                tile::GLACIER_ICE => vary([118, 194, 242], jitter / 3),
                tile::WOOD_TOP_DARK => vary([122, 92, 64], jitter / 3),
                tile::WOOD_TOP_REDWOOD => vary([152, 86, 62], jitter / 3),
                tile::PINE_SIDE => vary([80, 58, 44], jitter / 2),
                tile::REDWOOD_SIDE => vary([118, 56, 38], jitter / 2),
                tile::CHERRY_SIDE => vary([92, 56, 62], jitter / 2),
                tile::ACACIA_SIDE => vary([120, 110, 94], jitter / 2),
                tile::CYPRESS_SIDE => vary([88, 76, 64], jitter / 2),
                tile::BAMBOO_SIDE | tile::BAMBOO_TOP => vary([102, 166, 66], jitter / 2),
                tile::PALM_SIDE => vary([142, 112, 76], jitter / 2),
                tile::LEAVES_OAK => vary([56, 118, 48], jitter / 2),
                tile::LEAVES_CRIMSON => vary([184, 56, 46], jitter / 2),
                tile::LEAVES_PINE => vary([42, 88, 62], jitter / 2),
                tile::LEAVES_REDWOOD => vary([46, 98, 56], jitter / 2),
                tile::LEAVES_CHERRY => vary([240, 174, 198], jitter / 2),
                tile::LEAVES_JUNGLE => vary([42, 128, 46], jitter / 2),
                tile::LEAVES_ACACIA => vary([118, 140, 56], jitter / 2),
                tile::LEAVES_PALM => vary([76, 148, 56], jitter / 2),
                tile::SWAMP_WATER => [46, 76, 56, 220],
                tile::LAVA_MAGMA => vary([245, 92, 20], jitter / 2),
                tile::GLOW_MUSHROOM_MAGENTA => vary([224, 62, 194], jitter / 2),
                tile::MUSHROOM_STEM => vary([204, 198, 188], jitter / 3),
                tile::AMETHYST_CRYSTAL => vary([164, 88, 230], jitter / 2),
                tile::CORAL_BLUE => vary([56, 142, 220], jitter / 2),
                tile::CORAL_PINK => vary([235, 108, 148], jitter / 2),
                tile::CORAL_GOLD => vary([240, 188, 62], jitter / 2),
                tile::LANTERN_WARM => vary([250, 210, 112], jitter / 3),
                tile::WILDFLOWER_GOLD => vary([224, 194, 62], jitter / 2),
                tile::LAVENDER_TUFT => vary([158, 112, 214], jitter / 2),
                tile::TALL_GRASS => vary([92, 152, 62], jitter / 2),
                tile::FERN => vary([56, 122, 56], jitter / 2),
                tile::LILYPAD => vary([62, 138, 62], jitter / 2),
                _ => vary([180, 180, 180], jitter / 2),
            };

            let offset = ((y * TILE_SIZE + x) * 4) as usize;
            out[offset..offset + 4].copy_from_slice(&rgba);
        }
    }
}

/// Crea el `Texture2DArray` (`16×16×16`) y su sampler `Nearest` en la GPU.
pub fn create_voxel_texture_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let layers = tile::LAYER_COUNT;
    let size = wgpu::Extent3d {
        width: TILE_SIZE,
        height: TILE_SIZE,
        depth_or_array_layers: layers,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vox_pixel_art_array_16x16"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut layer_buf = vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize];
    for layer in 0..layers {
        fill_layer(layer, &mut layer_buf);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &layer_buf,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TILE_SIZE * 4),
                rows_per_image: Some(TILE_SIZE),
            },
            wgpu::Extent3d {
                width: TILE_SIZE,
                height: TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("vox_pixel_art_array_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("vox_pixel_art_nearest_sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    (texture, view, sampler)
}
