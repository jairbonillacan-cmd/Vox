// Translucent Voxel Pass (Vox Engine v4):
// Renders ChunkMesh::translucent with alpha blending, depth test ON, depth write OFF:
// - Clear GLASS (layer 96) & STAINED_GLASS_CYAN/AMBER/VIOLET (97..99): Fresnel rim sheen,
//   crisp leaded pixel border, sun specular glints & unified sky reflections.
// - PORTAL_AETHER_CORE (119) & PORTAL_UMBRA_CORE (121): animated swirling plasma vortex waves
//   with strong HDR emissive bloom!

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    eval_sky_hdr,
    apply_unified_fog,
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
    @builtin(position) clip_pos: vec4<f32>,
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
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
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

    let world_pos = chunk.origin.xyz + vec3<f32>(lx, ly, lz);
    var ao_curve = array<f32, 4>(0.55, 0.72, 0.88, 1.0);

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);

    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let v_to_cam = -view_dir;
    let is_iso = frame.sun_dir.w > 0.5;

    // Flip normal to face camera for double-sided glass panes & portal curtains
    var n = normalize(in.normal);
    if dot(n, v_to_cam) < 0.0 {
        n = -n;
    }
    let ndv = max(dot(n, v_to_cam), 0.0);
    let fresnel = 0.06 + 0.94 * pow(1.0 - ndv, 3.8);

    // --- Animated Swirling Glowing Portal Cores (`PORTAL_AETHER_CORE = 119`, `PORTAL_UMBRA_CORE = 121`) ---
    if in.tex_layer == 119u || in.tex_layer == 121u {
        let is_aether = in.tex_layer == 119u;
        let local_uv = fract(in.uv) - vec2<f32>(0.5);
        let wp_plane = select(in.world_pos.xy, in.world_pos.zy, abs(in.normal.x) > 0.5);
        let swirl_p = wp_plane * 0.75;
        let r = length(local_uv);
        let ang = atan2(local_uv.y, local_uv.x);

        // Multi-layer swirling vortex plasma waves with crisp band contrast
        let spiral1 = sin(ang * 3.0 + r * 14.5 - t * 3.4 + sin(swirl_p.y * 2.4 + t * 1.5)) * 0.5 + 0.5;
        let spiral2 = cos(ang * 5.0 - r * 11.5 + t * 2.6 + cos(swirl_p.x * 2.8 - t * 1.8)) * 0.5 + 0.5;
        let plasma = clamp(spiral1 * 0.56 + spiral2 * 0.44, 0.0, 1.0);
        let shimmer = pow(plasma, 2.75);
        let vortex_band = smoothstep(0.24, 0.88, plasma);
        let pulse = 0.88 + 0.12 * sin(t * 3.1 + swirl_p.x + swirl_p.y);

        let tex_uv = fract(in.uv + vec2<f32>(sin(t * 0.9 + swirl_p.y) * 0.08, cos(t * 0.7 + swirl_p.x) * 0.08));
        let tex_col = textureSampleLevel(voxel_albedo, voxel_sampler, tex_uv, i32(in.tex_layer), 0.0).rgb;

        var core_col: vec3<f32>;
        var rim_col: vec3<f32>;
        var alpha: f32;
        if is_aether {
            // Deep celestial sapphire troughs contrasting sharply against luminous pearl-cyan vortex ribbons
            let deep_trough = vec3<f32>(0.05, 0.36, 0.86);
            let bright_crest = vec3<f32>(1.55, 2.78, 3.15);
            core_col = mix(deep_trough, bright_crest, shimmer)
                + vec3<f32>(0.22, 0.88, 1.18) * vortex_band * 0.32;
            rim_col = vec3<f32>(2.55, 2.18, 1.18);
            // Gentle see-through translucency in darker vortex troughs while bright filaments stay crisp
            alpha = clamp(0.32 + shimmer * 0.40 + fresnel * 0.26, 0.28, 0.88);
        } else {
            core_col = mix(vec3<f32>(0.68, 0.10, 1.38), vec3<f32>(2.65, 0.48, 3.25), shimmer);
            rim_col = vec3<f32>(2.25, 0.32, 0.90);
            alpha = clamp(0.42 + shimmer * 0.34 + fresnel * 0.26, 0.38, 0.90);
        }

        let hdr_col = (core_col * (0.74 + 0.44 * tex_col) + rim_col * fresnel * 1.25) * pulse;
        let final_hdr = apply_unified_fog(
            hdr_col,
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
            t,
            0.0,
            1.0,
            is_iso,
        );
        return vec4<f32>(final_hdr, alpha);
    }

    // --- Crisp Clear & Stained Glass (`96..=99`) ---
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);
    let tex_size = 16.0;
    let p = in.uv * tex_size;
    let fw = max(abs(duv_dx) + abs(duv_dy), vec2<f32>(1e-4)) * tex_size;
    let nearest_edge = floor(p + vec2<f32>(0.5));
    let p_aa = nearest_edge + clamp((p - nearest_edge) / min(fw, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
    let sample_uv = fract(p_aa / tex_size);

    let albedo_rgba = textureSampleGrad(voxel_albedo, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let pbr = textureSampleGrad(voxel_pbr, voxel_sampler, sample_uv, i32(in.tex_layer), duv_dx, duv_dy);
    let albedo = albedo_rgba.rgb;
    let tex_alpha = albedo_rgba.a;
    let roughness = clamp(pbr.r, 0.06, 0.65);

    var shadow = 1.0;
    if frame.render_flags.x > 0.5 && dist < 120.0 && atm.direct_sun_energy > 0.01 {
        let hit_res = trace_brickmap_shadow(in.world_pos + n * 0.06, atm.eff_sun, 40, 110.0);
        if hit_res.x < 0.5 {
            shadow = 0.25;
        }
    }

    var indirect = mix(atm.ground_bounce, atm.sky_hemi, n.y * 0.5 + 0.5) * 0.72;
    if frame.render_flags.w > 0.5 && probe_grid.origin_probes.w != 0 {
        let rtgi = sample_rtgi_probes(in.world_pos, n, frame.render_flags.w);
        indirect = mix(indirect, rtgi.irradiance * 0.85 + atm.sky_hemi * rtgi.sky_vis * 0.16, rtgi.confidence);
    }

    let refl_dir = reflect(-v_to_cam, n);
    let sky_refl = eval_sky_hdr(
        vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z),
        sun,
        t,
        frame.weather_params,
        frame.env_params,
        false,
    );

    let h_raw = atm.eff_sun + v_to_cam;
    let h_len = length(h_raw);
    let h = select(vec3<f32>(0.0, 1.0, 0.0), h_raw / h_len, h_len > 1e-4);
    let ndl = max(dot(n, atm.eff_sun), 0.0);
    let spec_pow = mix(220.0, 24.0, roughness * roughness);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * 1.9 * shadow;

    // Frame pixels (high tex_alpha) read as solid leaded rim; clear glass (`96u`) stays crystal-clear with delicate Fresnel sheen
    let is_clear_glass = in.tex_layer == 96u;
    let is_pane = 1.0 - smoothstep(0.65, 0.88, tex_alpha);
    let moon_lit = atm.moon_color * (0.20 + 0.80 * max(dot(n, atm.moon_dir), 0.0));
    let diffuse_lit = albedo * (atm.sun_color * ndl * shadow * 0.95 + moon_lit + indirect) * in.ao;
    let sheen_strength = select(0.56 + atm.wetness * 0.22, 0.22 + atm.wetness * 0.14, is_clear_glass);
    let pane_sheen = sky_refl * fresnel * sheen_strength * is_pane;
    let lit = diffuse_lit + pane_sheen + atm.sun_color * spec * (0.45 + 0.55 * is_pane);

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
        t,
        0.15,
        1.0,
        is_iso,
    );

    let fres_alpha_w = select(0.36, 0.18, is_clear_glass);
    let min_alpha = select(0.16, 0.08, is_clear_glass);
    let out_alpha = clamp(tex_alpha + fresnel * fres_alpha_w * is_pane + min(spec * 0.26, 0.26), min_alpha, 0.96);
    return vec4<f32>(final_hdr, out_alpha);
}
