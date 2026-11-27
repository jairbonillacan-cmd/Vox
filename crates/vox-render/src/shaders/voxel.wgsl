// Main PBR voxel terrain, architecture, foliage, alpha-cutout flora, weather wetness & emissives (Vox Engine v4).
// Imports unified vox::atmosphere and vox::brickmap_dda via naga_oil (zero duplicated math).

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_sky_hdr,
    eval_cloud_shadow_factor,
    apply_unified_fog,
    DIM_OVERWORLD,
    DIM_UMBRA,
    WEATHER_SANDSTORM,
}
#import vox::brickmap_dda::{
    trace_brickmap_shadow,
    sample_rtgi_probes,
    probe_grid,
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var voxel_albedo: texture_2d_array<f32>;
@group(1) @binding(1) var voxel_pbr: texture_2d_array<f32>;
@group(1) @binding(2) var voxel_sampler: sampler;

@group(2) @binding(0) var<uniform> chunk: ChunkUniform;

struct VsIn {
    @location(0) packed_pos: u32,
    @location(1) packed_tex: u32,
}

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) ao: f32,
    @location(4) @interpolate(flat) tex_layer: u32,
    @location(5) @interpolate(flat) flags: u32,
}

fn decode_normal(dir: u32) -> vec3<f32> {
    switch dir {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u, 6u, 7u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

fn is_foliage_layer(layer: u32) -> bool {
    return layer == 6u
        || layer == 7u
        || layer == 15u
        || (layer >= 61u && layer <= 68u)
        || (layer >= 78u && layer <= 82u)
        || layer == 112u;
}

fn is_ground_plant_layer(layer: u32) -> bool {
    return layer == 15u || (layer >= 78u && layer <= 81u);
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let lx = f32(v.packed_pos & 0x7Fu);
    let ly = f32((v.packed_pos >> 7u) & 0x7Fu);
    let lz = f32((v.packed_pos >> 14u) & 0x7Fu);
    let face_dir = (v.packed_pos >> 21u) & 0x7u;
    let ao_q = (v.packed_pos >> 24u) & 0x3u;
    let flags = (v.packed_pos >> 26u) & 0x3Fu;

    let tex_layer = v.packed_tex & 0xFFFFu;
    let tile_u = f32((v.packed_tex >> 16u) & 0xFFu);
    let tile_v = f32((v.packed_tex >> 24u) & 0xFFu);

    var world_pos = chunk.origin.xyz + vec3<f32>(lx, ly, lz);
    let is_alpha_cutout = (flags & 8u) != 0u;
    let wind_amp = clamp(frame.env_params.y, 0.25, 2.0);

    // 3-plane star/fan volumetric undergrowth (`FLORA_STAR = 32u`: FERN=81, TALL_GRASS=80, WILDFLOWER_BLUE=15).
    // Zero cost for opaque/foliage/Low terrain (never runs when !is_alpha_cutout!).
    if is_alpha_cutout && (flags & 32u) != 0u {
        let u = tile_u;
        let is_top = select(0.0, 1.0, (flags & 1u) != 0u);
        var cx = lx - u;
        var cz = lz - u;
        if face_dir == 6u {
            cx = lx - (1.0 - u);
            cz = lz - u;
        } else if face_dir == 7u {
            cx = lx - u;
            cz = lz - is_top;
        }
        let cy = ly - is_top;
        let world_cell = chunk.origin.xyz + vec3<f32>(cx, cy, cz);

        let h1 = hash21_vox(world_cell.xz + vec2<f32>(13.7, 29.3));
        let h2 = hash21_vox(world_cell.xz + vec2<f32>(71.9, 41.1));
        let h3 = hash21_vox(world_cell.xz + vec2<f32>(19.3, 83.7));
        let plane_idx = select(select(0.0, 1.0, face_dir == 6u), 2.0, face_dir == 7u);
        let base_ang = h1 * 6.2831853 + plane_idx * 1.04719755; // 0°, 60°, 120° star
        let jitter = (vec2<f32>(h2, h3) - vec2<f32>(0.5)) * 0.28; // ±0.14m organic placement
        let plant_h = mix(0.72, 1.25, fract(h1 * 3.71 + h2 * 1.93));
        let side = u * 2.0 - 1.0;
        let radius = select(mix(0.46, 0.54, is_top), mix(0.42, 0.68, is_top), tex_layer == 81u);
        let lean_ang = h3 * 6.2831853;
        let lean_mag = mix(0.04, 0.14, fract(h2 * 5.17)) * is_top;
        let lean = vec2<f32>(cos(lean_ang), sin(lean_ang)) * lean_mag;
        let dir_xz = vec2<f32>(cos(base_ang), sin(base_ang));
        let pos_xz = world_cell.xz + vec2<f32>(0.5) + jitter + dir_xz * (side * radius) + lean;
        world_pos = vec3<f32>(pos_xz.x, world_cell.y + is_top * plant_h, pos_xz.y);
    }

    if is_alpha_cutout && tex_layer == 82u {
        let t = frame.camera_pos.w;
        let bob = sin(t * 1.4 + world_pos.x * 0.55 + world_pos.z * 0.45) * 0.010;
        world_pos.y += 0.04 + bob;
    } else if (flags & 1u) != 0u {
        let cam_dist = length(world_pos - frame.camera_pos.xyz);
        let dist_fade = 1.0 - smoothstep(65.0, 145.0, cam_dist);
        let t = frame.camera_pos.w;
        let phase1 = world_pos.x * 0.28 + world_pos.z * 0.20 + world_pos.y * 0.16 + t * 1.65;
        let phase2 = world_pos.x * 0.61 - world_pos.z * 0.48 + t * 2.75;
        // Bit-identical to depth_prepass.wgsl when !is_alpha_cutout!
        let sway_scale = select(1.0, 1.55, is_alpha_cutout) * (0.70 + 0.30 * wind_amp);
        let sway = (sin(phase1) * 0.026 + sin(phase2) * 0.012) * dist_fade * sway_scale;
        world_pos.x += sway;
        world_pos.z += sway * 0.6;
        world_pos.y += cos(phase1 * 0.8) * 0.008 * dist_fade;
    }

    var ao_curve = array<f32, 4>(0.54, 0.72, 0.88, 1.0);

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = decode_normal(face_dir);
    out.uv = vec2<f32>(tile_u, tile_v);
    out.ao = ao_curve[ao_q];
    out.tex_layer = tex_layer;
    out.flags = flags;
    return out;
}

fn hash21_vox(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let d = dot(q, q + vec2<f32>(34.5));
    return fract(d * (q.x + q.y));
}

fn world_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(hash21_vox(i), hash21_vox(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21_vox(i + vec2<f32>(0.0, 1.0)), hash21_vox(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn eval_emissive_hdr(
    tex_layer: u32,
    emissive_mask: f32,
    albedo: vec3<f32>,
    world_pos: vec3<f32>,
    flags: u32,
    shade_mod: f32,
) -> vec3<f32> {
    let t = frame.camera_pos.w;
    let pulse = 0.92 + 0.08 * sin(t * 2.2 + world_pos.x * 0.4 + world_pos.z * 0.35);
    switch tex_layer {
        case 10u: { // GLOW_MUSHROOM_CYAN
            let is_spot = smoothstep(0.68, 0.92, emissive_mask);
            let form = mix(0.62 + 0.38 * shade_mod, 1.0, is_spot);
            let tint = mix(vec3<f32>(0.06, 1.68, 2.04), vec3<f32>(0.42, 2.60, 2.78), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 70u: { // LAVA_MAGMA
            let drift = vec2<f32>(t * 0.08, -t * 0.05);
            let macro1 = world_noise_2d(world_pos.xz * 0.22 + drift);
            let macro2 = world_noise_2d(world_pos.xz * 0.55 - drift * 1.4);
            let crust_plate = smoothstep(0.32, 0.68, macro1 * 0.65 + macro2 * 0.35);
            let river_fissure = smoothstep(0.18, 0.03, abs(macro1 - 0.50));
            let local_crack = smoothstep(0.28, 0.88, emissive_mask);
            let molten = clamp(local_crack * (0.28 + 0.72 * (1.0 - crust_plate)) + river_fissure * 0.85, 0.0, 1.0);
            let lava_pulse = 0.88 + 0.12 * sin(t * 2.8 + macro1 * 9.0);
            let magma_col = mix(vec3<f32>(2.48, 0.20, 0.015), vec3<f32>(4.25, 0.84, 0.08), molten * molten);
            return magma_col * molten * lava_pulse;
        }
        case 71u: { // GLOW_MUSHROOM_MAGENTA (controlled velvety violet cap, no bloom blowout)
            let is_spot = smoothstep(0.18, 0.32, emissive_mask);
            let form = mix(0.45 + 0.55 * shade_mod, 0.95, is_spot);
            let tint = mix(vec3<f32>(0.24, 0.08, 0.48), vec3<f32>(0.58, 0.44, 1.12), is_spot);
            return tint * emissive_mask * form * pulse;
        }
        case 73u: { // AMETHYST_CRYSTAL (3D faceted shading instead of flat pastel sticker)
            let form = 0.55 + 0.45 * shade_mod;
            return vec3<f32>(1.42, 0.46, 2.48) * emissive_mask * form * pulse;
        }
        case 77u: { // LANTERN_WARM
            let flicker = 0.95 + 0.05 * sin(t * 5.2 + world_pos.x * 1.9);
            return vec3<f32>(3.15, 1.78, 0.56) * emissive_mask * flicker;
        }
        case 100u: { // TORCH_EMISSIVE
            let flicker = 0.88 + 0.12 * sin(t * 9.5 + world_pos.x * 3.1 + world_pos.z * 2.7);
            return vec3<f32>(3.65, 1.95, 0.52) * emissive_mask * flicker;
        }
        case 101u, 102u: { // BRAZIER_TOP / BRAZIER_SIDE
            let flicker = 0.86 + 0.14 * sin(t * 8.2 + world_pos.x * 2.3 - world_pos.z * 2.1);
            return vec3<f32>(3.90, 1.48, 0.28) * emissive_mask * flicker;
        }
        case 103u, 104u: { // CAMPFIRE_TOP / CAMPFIRE_SIDE
            let flicker = 0.84 + 0.16 * sin(t * 10.4 + world_pos.x * 4.0);
            return vec3<f32>(3.45, 1.38, 0.32) * emissive_mask * flicker;
        }
        case 105u: { // GLOW_RUNE_GOLD
            return vec3<f32>(2.95, 2.12, 0.58) * emissive_mask * pulse;
        }
        case 106u: { // GLOW_RUNE_CYAN
            return vec3<f32>(0.36, 2.45, 2.95) * emissive_mask * pulse;
        }
        case 116u: { // UMBRA_MOSS
            return vec3<f32>(0.10, 0.86, 0.72) * emissive_mask * pulse;
        }
        case 117u: { // UMBRA_CRYSTAL (3D faceted shading instead of flat pastel sticker)
            let form = 0.55 + 0.45 * shade_mod;
            return vec3<f32>(2.35, 0.42, 2.95) * emissive_mask * form * pulse;
        }
        case 118u: { // PORTAL_AETHER_FRAME keystone shimmer
            return vec3<f32>(0.55, 1.85, 2.15) * emissive_mask * pulse;
        }
        case 120u: { // PORTAL_UMBRA_FRAME etched rune glow
            return vec3<f32>(1.65, 0.32, 2.25) * emissive_mask * pulse;
        }
        default: {
            if (flags & 2u) != 0u {
                return albedo * 1.9 * max(emissive_mask, 0.55);
            }
            return vec3<f32>(0.0);
        }
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    let sample_uv = fract(p_aa / tex_size);

    var albedo = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy).rgb;
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    var roughness = clamp(pbr.r, 0.08, 1.0);
    let micro_ao = mix(0.64, 1.0, pbr.g);
    let emissive_mask = pbr.b;
    let height_val = pbr.a;

    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let geom_n = normalize(in.normal);
    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let v_to_cam = -view_dir;
    let is_iso = frame.sun_dir.w > 0.5;

    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    let fog_strength = select(pow(fog_t, 1.75) * 0.985, fog_t * 0.16, is_iso);

    let is_foliage = ((in.flags & 1u) != 0u) || is_foliage_layer(in.tex_layer);
    let surface_sun_mask = select(1.0, smoothstep(-28.0, 4.0, in.world_pos.y), atm.dim_id == DIM_OVERWORLD);

    // Weather wetness: darken porous upward surfaces & drop roughness for glistening rain-slick puddles
    var wet_glint_factor = 0.0;
    if atm.wetness > 0.001 && atm.dim_id != DIM_UMBRA && atm.weather_kind != WEATHER_SANDSTORM && surface_sun_mask > 0.01 {
        let up_wet = smoothstep(-0.08, 0.72, geom_n.y);
        let wet_up = atm.wetness * up_wet * surface_sun_mask;
        let wet_side = atm.wetness * (1.0 - abs(geom_n.y)) * 0.30 * surface_sun_mask;
        let puddle_n = world_noise_2d(in.world_pos.xz * 0.42);
        let puddle_boost = smoothstep(0.32, 0.76, puddle_n);
        let porous = smoothstep(0.28, 0.85, roughness);
        albedo *= mix(1.0, 0.70, clamp(wet_up * porous + wet_side * porous * 0.45, 0.0, 0.82));
        roughness = mix(roughness, 0.08, clamp(wet_up * (0.65 + 0.35 * puddle_boost), 0.0, 0.94));
        wet_glint_factor = wet_up * (0.35 + 0.65 * puddle_boost) * select(1.0, 0.35, is_foliage);
    }

    let bump_fade = (1.0 - smoothstep(14.0, 44.0, dist)) * select(1.0, 0.0, is_foliage);
    let dh_dx = dpdx(height_val);
    let dh_dy = dpdy(height_val);
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let raw_bump = dp_dx * dh_dx + dp_dy * dh_dy;
    let bump_len = length(raw_bump);
    let safe_bump = raw_bump * min(1.0, 0.75 / max(bump_len, 1e-4));
    let n = normalize(geom_n - safe_bump * (0.26 * bump_fade * mix(1.0, 0.35, wet_glint_factor)));

    let eff_sun = atm.eff_sun;
    let sun_color = atm.sun_color * surface_sun_mask;
    let light_energy = atm.light_energy;

    let ndl_geom = dot(geom_n, eff_sun);
    let ndl = max(dot(n, eff_sun), 0.0);
    let terminator = smoothstep(0.0, 0.11, ndl_geom);
    var shadow = 1.0;
    var cloud_vis = 1.0;

    if ndl_geom > 0.005 && atm.direct_sun_energy > 0.01 && surface_sun_mask > 0.005 {
        if frame.render_flags.z > 0.5 && fog_strength < 0.96 {
            cloud_vis = eval_cloud_shadow_factor(
                in.world_pos,
                eff_sun,
                frame.camera_pos.w,
                frame.volumetric_params.w,
                frame.weather_params,
                frame.env_params,
            );
        }
        if frame.render_flags.x > 0.5 && fog_strength < 0.95 {
            let base_steps = clamp(i32(frame.render_flags.y), 16, 384);
            let dist_scale = mix(1.0, 0.42, smoothstep(105.0, 260.0, dist));
            let max_steps = max(i32(f32(base_steps) * dist_scale), 24);
            let max_ray_dist = mix(245.0, 128.0, smoothstep(110.0, 260.0, dist));

            let slope_bias = mix(0.085, 0.032, clamp(ndl_geom, 0.0, 1.0));
            let dist_bias = clamp(dist * 0.00042, 0.0, 0.075);
            let ray_origin = in.world_pos + geom_n * (slope_bias + dist_bias) + eff_sun * 0.032;

            let hit_res = trace_brickmap_shadow(ray_origin, eff_sun, max_steps, max_ray_dist);
            if hit_res.x < 0.5 {
                shadow = smoothstep(12.0, 62.0, hit_res.y) * 0.12;
            }
        }
        shadow *= cloud_vis;
    } else {
        shadow = 0.0;
    }

    let h_raw = eff_sun + v_to_cam;
    let h_len = length(h_raw);
    let h_vec = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let spec_pow = mix(140.0, 10.0, roughness * roughness);
    let spec_f0 = mix(0.04, 0.11, 1.0 - roughness);
    let ndh = max(dot(n, h_vec), 0.0);
    let spec = pow(ndh, spec_pow) * spec_f0 * (1.0 - roughness * 0.78) * shadow * ndl * terminator;

    let hemi_t = geom_n.y * 0.5 + 0.5;
    let frag_mantle = smoothstep(-145.0, -205.0, in.world_pos.y);
    let cavern_amb = mix(vec3<f32>(0.014, 0.022, 0.040), vec3<f32>(0.036, 0.016, 0.014), frag_mantle);
    let fallback_ambient = mix(cavern_amb, mix(atm.ground_bounce, atm.sky_hemi, hemi_t) * 0.62, surface_sun_mask);

    var indirect = fallback_ambient;
    var canopy_sky_vis = 0.72 * surface_sun_mask;
    var fog_air_open = 1.0;
    let rtgi_enabled = frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0;
    if rtgi_enabled {
        let rtgi = sample_rtgi_probes(in.world_pos, geom_n, frame.render_flags.w);
        // Luminous cool sky-blue bounce on shaded vertical trunks & open-sky surfaces (Photos 1, 3, 4!)
        let vertical_shade_bounce = 0.09 * (1.0 - shadow) * (1.0 - abs(geom_n.y));
        let cool_sky_tint = atm.sky_hemi * rtgi.sky_vis * surface_sun_mask * (0.15 + 0.08 * max(geom_n.y, 0.0) + vertical_shade_bounce);
        let shaded_floor = vec3<f32>(0.014, 0.018, 0.026)
            * max(light_energy, 0.16 + atm.moon_energy * 0.25)
            * surface_sun_mask
            + vec3<f32>(0.004, 0.006, 0.010);
        let rtgi_indirect = rtgi.irradiance * 0.92 + cool_sky_tint + shaded_floor;
        indirect = mix(fallback_ambient, rtgi_indirect, rtgi.confidence);
        canopy_sky_vis = mix(0.72 * surface_sun_mask, rtgi.sky_vis, rtgi.confidence);
        fog_air_open = mix(1.0, clamp(rtgi.sky_vis * 1.15, 0.0, 1.0), rtgi.confidence);
    } else {
        // Zero-cost Low preset ambient wrap (0 RTGI, 0 DDA)
        let low_sky = mix(vec3<f32>(0.032, 0.048, 0.092), atm.sky_hemi * 1.22, max(light_energy, 0.25));
        let low_ground = mix(vec3<f32>(0.022, 0.028, 0.044), atm.ground_bounce * 1.38, max(light_energy, 0.25));
        let half_lambert = ndl_geom * 0.5 + 0.5;
        let warm_wrap = sun_color * (0.14 * half_lambert) * (0.55 + 0.45 * cloud_vis);
        let surface_low = mix(low_ground, low_sky, hemi_t) + warm_wrap;
        let cave_low = cavern_amb * (1.8 + 0.6 * hemi_t);
        indirect = mix(cave_low, surface_low, surface_sun_mask);
    }

    // Subtle sky sheen + electric wet lightning rim reflection on rain-slick puddles
    var wet_env_spec = vec3<f32>(0.0);
    if wet_glint_factor > 0.01 && dist < 130.0 {
        let ndv = max(dot(n, v_to_cam), 0.0);
        let fres = 0.04 + 0.96 * pow(1.0 - ndv, 4.2);
        let refl_d = reflect(-v_to_cam, n);
        let sky_r = eval_sky_hdr(
            vec3<f32>(refl_d.x, max(refl_d.y, 0.04), refl_d.z),
            sun,
            frame.camera_pos.w,
            frame.weather_params,
            frame.env_params,
            false,
        );
        let wet_fade = 1.0 - smoothstep(45.0, 130.0, dist);
        let storm_rim = vec3<f32>(0.55, 0.72, 1.18) * atm.lightning_flash * fres * wet_glint_factor * 0.52 * wet_fade * max(canopy_sky_vis, 0.22);
        wet_env_spec = sky_r * fres * wet_glint_factor * 0.36 * wet_fade * max(canopy_sky_vis, 0.20) + storm_rim;
    }

    let dir_shade = 0.85 + 0.15 * abs(geom_n.y) + 0.05 * max(geom_n.x, 0.0);
    let combined_ao = in.ao * micro_ao;

    let direct_diffuse = albedo * sun_color * ndl * terminator * shadow * 1.14;
    let direct_spec = sun_color * spec * 1.20;

    // Subtle cool silver-blue directional moonlight for readable nighttime 3D terrain relief
    var moon_diffuse = vec3<f32>(0.0);
    var moon_spec = vec3<f32>(0.0);
    if atm.moon_energy > 0.01 && surface_sun_mask > 0.005 {
        let moon_ndl = max(dot(n, atm.moon_dir), 0.0);
        let moon_vis_mask = mix(0.28, 1.0, canopy_sky_vis) * surface_sun_mask;
        moon_diffuse = albedo * atm.moon_color * (0.14 + 0.86 * moon_ndl) * moon_vis_mask;
        let mh_raw = atm.moon_dir + v_to_cam;
        let mh_len = length(mh_raw);
        let mh_vec = select(vec3<f32>(0.0, 1.0, 0.0), mh_raw / mh_len, mh_len > 1e-4);
        moon_spec = atm.moon_color * pow(max(dot(n, mh_vec), 0.0), spec_pow) * spec_f0 * (1.0 - roughness * 0.75) * 0.65 * moon_ndl * moon_vis_mask;
    }

    var foliage_sss = vec3<f32>(0.0);
    if is_foliage && atm.direct_sun_energy > 0.01 {
        let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
        let is_conifer = in.tex_layer == 63u || in.tex_layer == 64u;
        let is_birch_oak = in.tex_layer == 6u || in.tex_layer == 61u;
        let is_gold_leaf = in.tex_layer == 7u;
        let warm_mix = max(atm.golden, atm.deep_sunset) * 0.65;

        let conifer_scale = select(1.0, 0.40, is_conifer);
        let up_look = smoothstep(-0.15, 0.48, view_dir.y);
        let canopy_boost = select(1.0, 1.18 + 0.42 * up_look, is_birch_oak || is_gold_leaf);

        let forward_glow = pow(v_dot_sun, 5.0) * 1.18 + pow(v_dot_sun, 2.0) * 0.38;
        let back_wrap = max(-ndl_geom, 0.0) * 0.42 + (1.0 - abs(ndl_geom)) * 0.16;
        let canopy_pass = max(shadow * 0.94, canopy_sky_vis * (0.30 + 0.56 * cloud_vis) * 0.86);

        var sss_tint = mix(
            albedo * vec3<f32>(1.26, 1.18, 0.68),
            albedo * vec3<f32>(1.56, 0.94, 0.42),
            warm_mix
        );
        if is_birch_oak {
            // Luminous translucent chartreuse-emerald chlorophyll glow when backlit against the sun
            let chart_day = albedo * vec3<f32>(1.48, 1.66, 0.44) + vec3<f32>(0.075, 0.135, 0.008) * albedo.g;
            let chart_gold = albedo * vec3<f32>(1.82, 1.38, 0.30) + vec3<f32>(0.115, 0.095, 0.006) * albedo.g;
            sss_tint = mix(chart_day, chart_gold, warm_mix);
        } else if is_gold_leaf {
            // Radiant translucent warm honey-gold birch canopy glow
            let gold_day = albedo * vec3<f32>(1.72, 1.40, 0.34) + vec3<f32>(0.095, 0.058, 0.004);
            let gold_warm = albedo * vec3<f32>(1.96, 1.16, 0.24) + vec3<f32>(0.115, 0.048, 0.003);
            sss_tint = mix(gold_day, gold_warm, warm_mix);
        }
        foliage_sss = sss_tint * sun_color * (forward_glow * 0.46 + back_wrap * 0.24) * canopy_pass * canopy_boost * conifer_scale;
    }

    var lit = (direct_diffuse + moon_diffuse + albedo * indirect * dir_shade + foliage_sss) * combined_ao + direct_spec + moon_spec + wet_env_spec;

    // Low water Beer-Lambert underwater tint (Overworld coastal waters when camera is above surface)
    let sea_level = frame.volumetric_params.z;
    let cam_surface = smoothstep(-8.0, 12.0, frame.camera_pos.y);
    if frame.underwater_params.x < 0.5 && atm.dim_id == DIM_OVERWORLD && frame.fog_params.w < 0.5 && cam_surface > 0.01 && in.world_pos.y < sea_level && in.world_pos.y > sea_level - 26.0 {
        let sub_depth = clamp(sea_level - in.world_pos.y, 0.0, 22.0);
        let low_beer = exp(-sub_depth * vec3<f32>(0.38, 0.12, 0.06));
        let shallow_mask = smoothstep(sea_level - 22.0, sea_level - 0.5, in.world_pos.y) * cam_surface;
        let low_water_lit = clamp(light_energy + atm.moon_energy * 0.06, 0.0, 1.0);
        let low_scatter = vec3<f32>(0.022, 0.19, 0.29) * (0.016 + 0.984 * low_water_lit);
        let tinted = lit * low_beer + low_scatter * (vec3<f32>(1.0) - low_beer) * 0.42;
        lit = mix(lit, tinted, shallow_mask);
    }

    lit += eval_emissive_hdr(
        in.tex_layer,
        emissive_mask,
        albedo,
        in.world_pos,
        in.flags,
        combined_ao * dir_shade,
    );

    // Reuse already-sampled `canopy_sky_vis` (`fog_air_open`) instead of extra probe buffer lookups!
    let air_open = select(1.0, fog_air_open, rtgi_enabled && !is_iso);
    let caustic_up = smoothstep(0.18, 0.72, max(geom_n.y, 0.0));

    let final_hdr = apply_unified_fog(
        lit,
        in.world_pos,
        frame.camera_pos.xyz,
        view_dir,
        dist,
        sun,
        frame.fog_params,
        frame.volumetric_params,
        frame.weather_params,
        frame.env_params,
        frame.underwater_params,
        frame.camera_pos.w,
        caustic_up,
        air_open,
        is_iso,
    );
    return vec4<f32>(final_hdr, 1.0);
}

// Entry point for 3D cross-flora & exterior leaf tufts (double-sided alpha-cutout)
@fragment
fn fs_flora(in: VsOut) -> @location(0) vec4<f32> {
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    let sample_uv = clamp(p_aa / tex_size, vec2<f32>(0.5 / tex_size), vec2<f32>(1.0 - 0.5 / tex_size));

    let albedo_rgba = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    if albedo_rgba.a < 0.45 {
        discard;
    }

    var albedo = albedo_rgba.rgb;
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let micro_ao = mix(0.70, 1.0, pbr.g);

    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);
    let eff_sun = atm.eff_sun;
    let surface_sun_mask = select(1.0, smoothstep(-28.0, 4.0, in.world_pos.y), atm.dim_id == DIM_OVERWORLD);
    let sun_color = atm.sun_color * surface_sun_mask;
    let light_energy = atm.light_energy;

    // Slight darkening on wet leaves/grass during rain
    if atm.wetness > 0.001 && atm.dim_id != DIM_UMBRA && atm.weather_kind != WEATHER_SANDSTORM {
        albedo *= mix(1.0, 0.82, atm.wetness * surface_sun_mask);
    }

    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let is_iso = frame.sun_dir.w > 0.5;
    let up_n = vec3<f32>(0.0, 1.0, 0.0);

    var shadow = 1.0;
    var cloud_vis = 1.0;
    if atm.direct_sun_energy > 0.01 && surface_sun_mask > 0.005 {
        if frame.render_flags.z > 0.5 {
            cloud_vis = eval_cloud_shadow_factor(
                in.world_pos,
                eff_sun,
                frame.camera_pos.w,
                frame.volumetric_params.w,
                frame.weather_params,
                frame.env_params,
            );
        }
        if frame.render_flags.x > 0.5 && dist < 115.0 {
            let max_steps = min(clamp(i32(frame.render_flags.y), 24, 96), 72);
            let ray_origin = in.world_pos + vec3<f32>(0.0, 0.18, 0.0) + eff_sun * 0.08;
            let hit_res = trace_brickmap_shadow(ray_origin, eff_sun, max_steps, 120.0);
            if hit_res.x < 0.5 {
                shadow = smoothstep(8.0, 44.0, hit_res.y) * 0.16;
            }
        }
        shadow *= cloud_vis;
    } else {
        shadow = 0.0;
    }

    let fallback_ambient = mix(atm.ground_bounce, atm.sky_hemi, 0.75) * 0.66;
    var indirect = fallback_ambient;
    var canopy_sky_vis = 0.75;
    var fog_air_open = 1.0;
    let rtgi_enabled = frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0;
    if rtgi_enabled {
        let rtgi = sample_rtgi_probes(in.world_pos + vec3<f32>(0.0, 0.25, 0.0), up_n, frame.render_flags.w);
        let cool_sky_tint = atm.sky_hemi * rtgi.sky_vis * 0.18;
        let shaded_floor = vec3<f32>(0.012, 0.016, 0.024)
            * max(light_energy, 0.16 + atm.moon_energy * 0.25)
            * surface_sun_mask
            + vec3<f32>(0.004, 0.006, 0.010);
        let rtgi_indirect = rtgi.irradiance * 0.90 + cool_sky_tint + shaded_floor;
        indirect = mix(fallback_ambient, rtgi_indirect, rtgi.confidence);
        canopy_sky_vis = mix(0.75, rtgi.sky_vis, rtgi.confidence);
        fog_air_open = mix(1.0, clamp(rtgi.sky_vis * 1.15, 0.0, 1.0), rtgi.confidence);
    } else {
        let low_sky = mix(vec3<f32>(0.034, 0.050, 0.094), atm.sky_hemi * 1.24, max(light_energy, 0.25));
        let low_ground = mix(vec3<f32>(0.024, 0.030, 0.046), atm.ground_bounce * 1.38, max(light_energy, 0.25));
        let warm_wrap = sun_color * 0.13 * (0.55 + 0.45 * cloud_vis);
        indirect = mix(low_ground, low_sky, 0.74) + warm_wrap;
    }

    let ndl_up = clamp(dot(up_n, eff_sun) * 0.72 + 0.28, 0.0, 1.0);
    let direct_diffuse = albedo * sun_color * ndl_up * shadow * 1.06;

    var moon_diffuse = vec3<f32>(0.0);
    if atm.moon_energy > 0.01 && surface_sun_mask > 0.005 {
        let moon_up = clamp(dot(up_n, atm.moon_dir) * 0.72 + 0.28, 0.0, 1.0);
        moon_diffuse = albedo * atm.moon_color * moon_up * mix(0.30, 1.0, canopy_sky_vis) * surface_sun_mask;
    }

    let v_dot_sun = max(dot(view_dir, eff_sun), 0.0);
    let is_conifer = in.tex_layer == 63u || in.tex_layer == 64u;
    let is_birch_oak = in.tex_layer == 6u || in.tex_layer == 61u;
    let is_gold_leaf = in.tex_layer == 7u;
    let is_fern = in.tex_layer == 81u;
    let is_bluebell = in.tex_layer == 15u;
    let warm_mix = max(atm.golden, atm.deep_sunset) * 0.65;

    let up_look = smoothstep(-0.15, 0.48, view_dir.y);
    let tip_glow = 1.0 - clamp(in.uv.y, 0.0, 1.0);
    let forward_glow = pow(v_dot_sun, 4.6) * 1.16 + pow(v_dot_sun, 1.8) * 0.38;
    let canopy_pass = max(shadow * 0.95, canopy_sky_vis * (0.30 + 0.54 * cloud_vis) * 0.82);

    var sss_tint = mix(
        albedo * vec3<f32>(1.28, 1.20, 0.72),
        albedo * vec3<f32>(1.58, 0.96, 0.44),
        warm_mix
    );
    var hero_scale = select(1.0, 0.45, is_conifer);
    if is_birch_oak {
        let chart_day = albedo * vec3<f32>(1.50, 1.70, 0.44) + vec3<f32>(0.08, 0.145, 0.008) * albedo.g;
        let chart_gold = albedo * vec3<f32>(1.86, 1.40, 0.30) + vec3<f32>(0.12, 0.10, 0.006) * albedo.g;
        sss_tint = mix(chart_day, chart_gold, warm_mix);
        hero_scale = 1.20 + 0.44 * up_look;
    } else if is_gold_leaf {
        let gold_day = albedo * vec3<f32>(1.74, 1.42, 0.34) + vec3<f32>(0.10, 0.062, 0.004);
        let gold_warm = albedo * vec3<f32>(1.98, 1.18, 0.24) + vec3<f32>(0.12, 0.052, 0.003);
        sss_tint = mix(gold_day, gold_warm, warm_mix);
        hero_scale = 1.20 + 0.42 * up_look;
    } else if is_fern {
        // Feathery sunlit chartreuse-emerald fern translucency (strongest along arching upper frond tips)
        let fern_day = albedo * vec3<f32>(1.44, 1.66, 0.42) + vec3<f32>(0.06, 0.12, 0.006) * albedo.g;
        let fern_gold = albedo * vec3<f32>(1.76, 1.42, 0.32) + vec3<f32>(0.09, 0.09, 0.005) * albedo.g;
        sss_tint = mix(fern_day, fern_gold, warm_mix);
        hero_scale = 1.10 + 0.34 * tip_glow;
    } else if is_bluebell {
        // Keep cobalt-blue bellflower petals crisp & vibrant when backlit
        sss_tint = albedo * vec3<f32>(0.96, 1.14, 1.38);
        hero_scale = 0.85;
    }
    let flora_sss = sss_tint * sun_color * (forward_glow * 0.48 + 0.16) * canopy_pass * hero_scale * atm.direct_sun_energy;

    let is_plant = is_ground_plant_layer(in.tex_layer);
    let root_grad = select(1.0, mix(1.04, 0.74, clamp(in.uv.y, 0.0, 1.0)), is_plant);
    let combined_ao = in.ao * micro_ao * root_grad;

    var lit = (direct_diffuse + moon_diffuse + albedo * indirect + flora_sss) * combined_ao;

    let sea_level = frame.volumetric_params.z;
    let cam_surface = smoothstep(-8.0, 12.0, frame.camera_pos.y);
    if frame.underwater_params.x < 0.5 && atm.dim_id == DIM_OVERWORLD && frame.fog_params.w < 0.5 && cam_surface > 0.01 && in.world_pos.y < sea_level && in.world_pos.y > sea_level - 26.0 {
        let sub_depth = clamp(sea_level - in.world_pos.y, 0.0, 22.0);
        let low_beer = exp(-sub_depth * vec3<f32>(0.38, 0.12, 0.06));
        let shallow_mask = smoothstep(sea_level - 22.0, sea_level - 0.5, in.world_pos.y) * cam_surface;
        let low_water_lit = clamp(light_energy + atm.moon_energy * 0.06, 0.0, 1.0);
        let low_scatter = vec3<f32>(0.022, 0.19, 0.29) * (0.016 + 0.984 * low_water_lit);
        let tinted = lit * low_beer + low_scatter * (vec3<f32>(1.0) - low_beer) * 0.42;
        lit = mix(lit, tinted, shallow_mask);
    }

    let air_open = select(1.0, fog_air_open, rtgi_enabled && !is_iso);

    let final_hdr = apply_unified_fog(
        lit,
        in.world_pos,
        frame.camera_pos.xyz,
        view_dir,
        dist,
        sun,
        frame.fog_params,
        frame.volumetric_params,
        frame.weather_params,
        frame.env_params,
        frame.underwater_params,
        frame.camera_pos.w,
        0.55,
        air_open,
        is_iso,
    );
    return vec4<f32>(final_hdr, 1.0);
}
