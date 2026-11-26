// Shader de agua refractiva consciente de profundidad en HDR lineal (Reversed-Z):
// - Absorción Beer-Lambert realista: orillas cristalinas -> turquesa -> azul profundo (y verde pantano para SWAMP_WATER).
// - Refracción del fondo submarino (corales y arena visibles) usando `scene_color_tex` + `scene_depth_tex`.
// - Espuma costera animada, micro-ondas estilizadas, reflejos Schlick Fresnel y brillos solares HDR.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality (0/1/2)
    render_flags: vec4<f32>,
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> chunk: ChunkUniform;
@group(2) @binding(0) var scene_color_tex: texture_2d<f32>;
@group(2) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(2) var linear_sampler: sampler;

struct VsIn {
    @location(0) packed_pos: u32,
    @location(1) packed_tex: u32,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) tex_layer: u32,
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
    let tex_layer = v.packed_tex & 0xFFFFu;

    let wp = chunk.origin.xyz + vec3<f32>(lx, ly, lz);

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.normal = decode_normal(face_dir);
    out.tex_layer = tex_layer;
    return out;
}

fn reconstruct_world_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let world = frame.inv_view_proj * clip;
    let safe_w = select(world.w, 1e-6, abs(world.w) < 1e-6);
    return world.xyz / safe_w;
}

fn eval_sky_reflection(refl_dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.10, 0.28, sun_elev);
    let golden = exp(-abs(sun_elev - 0.13) * 5.2);

    let zenith = mix(vec3<f32>(0.012, 0.022, 0.055), vec3<f32>(0.14, 0.38, 0.84), day);
    let horizon = mix(
        mix(vec3<f32>(0.028, 0.046, 0.095), vec3<f32>(0.58, 0.78, 0.96), day),
        vec3<f32>(1.05, 0.56, 0.28),
        golden * 0.75
    );
    let up = clamp(refl_dir.y, 0.0, 1.0);
    var col = mix(horizon, zenith, pow(up, 0.52));
    let sun_cos = max(dot(refl_dir, sun), 0.0);
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.62, 0.30), golden);
    col += sun_tint * pow(sun_cos, 12.0) * (0.28 + golden * 0.55) * day;
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = frame.camera_pos.w;
    let sun = normalize(frame.sun_dir.xyz);
    let day = smoothstep(-0.08, 0.26, sun.y);
    let golden = exp(-abs(sun.y - 0.13) * 5.2);
    let quality = frame.fog_params.w; // 0 = Low, 1 = Medium, 2 = High
    let is_swamp = in.tex_layer == 69u; // tile::SWAMP_WATER

    let tex_dims = vec2<f32>(textureDimensions(scene_color_tex));
    let screen_uv = in.clip_pos.xy / tex_dims;
    let pixel = vec2<i32>(clamp(in.clip_pos.xy, vec2<f32>(0.0), tex_dims - vec2<f32>(1.0)));

    // Micro-ondas animadas limpias (se suavizan a distancia para cero aliasing)
    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.001);
    let ripple_fade = 1.0 - smoothstep(40.0, 180.0, dist);

    let geom_n = normalize(in.normal);
    var n = geom_n;
    if abs(geom_n.y) > 0.5 {
        let p = in.world_pos.xz;
        let w1 = sin(p.x * 1.45 + p.y * 0.75 + t * 1.9);
        let w2 = cos(p.x * 0.85 - p.y * 1.65 + t * 1.55);
        let w3 = sin((p.x + p.y) * 3.1 - t * 2.6) * 0.45;
        let amp = (0.042 + select(0.0, 0.018, quality >= 1.5)) * ripple_fade;
        n = normalize(vec3<f32>((w1 + w3) * amp, 1.0, (w2 - w3) * amp));
    } else {
        // Cascada / borde lateral: flujo vertical animado
        let flow = sin(in.world_pos.y * 2.6 + t * 5.5 + in.world_pos.x + in.world_pos.z) * 0.05 * ripple_fade;
        n = normalize(geom_n + vec3<f32>(flow, 0.08, flow));
    }

    // Profundidad real bajo el agua a partir del depth buffer resuelto (Reversed-Z)
    let scene_d = textureLoad(scene_depth_tex, pixel, 0);
    var water_thickness = 12.0;
    var vertical_depth = 6.0;
    if scene_d > 1e-5 {
        let bg_world = reconstruct_world_from_depth(screen_uv, scene_d);
        water_thickness = max(length(bg_world - in.world_pos), 0.0);
        vertical_depth = max(in.world_pos.y - bg_world.y, 0.0);
    }

    // Refracción del fondo submarino (calidad Medium/High) verificando que no muestree geometría sobre el agua
    var refr_uv = screen_uv;
    if quality >= 0.5 {
        let refr_strength = clamp(water_thickness * 0.012, 0.0, 0.022) * ripple_fade;
        let cand_uv = clamp(screen_uv + n.xz * refr_strength, vec2<f32>(0.002), vec2<f32>(0.998));
        let cand_px = vec2<i32>(cand_uv * tex_dims);
        let cand_d = textureLoad(scene_depth_tex, cand_px, 0);
        // En Reversed-Z, detrás de la superficie de agua significa `cand_d <= in.clip_pos.z`
        if cand_d <= in.clip_pos.z + 0.0005 {
            refr_uv = cand_uv;
        }
    }
    let underwater_scene = textureSampleLevel(scene_color_tex, linear_sampler, refr_uv, 0.0).rgb;

    // Absorción Beer-Lambert (orillas cristalinas -> turquesa -> zafiro profundo, o jade en pantano)
    let extinction = select(vec3<f32>(0.36, 0.11, 0.065), vec3<f32>(0.68, 0.36, 0.52), is_swamp);
    let transmittance = exp(-water_thickness * extinction);

    let deep_scatter = select(
        vec3<f32>(0.025, 0.15, 0.28),
        vec3<f32>(0.045, 0.10, 0.065),
        is_swamp
    ) * (0.10 + 0.90 * day);
    let shallow_scatter = select(
        vec3<f32>(0.06, 0.42, 0.48),
        vec3<f32>(0.09, 0.18, 0.10),
        is_swamp
    ) * (0.10 + 0.90 * day);
    let body_scatter = mix(shallow_scatter, deep_scatter, clamp(water_thickness / 10.0, 0.0, 1.0));

    let refracted = underwater_scene * transmittance + body_scatter * (vec3<f32>(1.0) - transmittance);

    // Reflejo Schlick Fresnel del cielo atmosférico + brillo solar HDR
    let ndv = max(dot(n, v), 0.0);
    let fresnel = 0.035 + 0.965 * pow(1.0 - ndv, 4.5);
    let refl_dir = reflect(-v, n);
    let sky_refl = eval_sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z), sun);

    let h = normalize(sun + v);
    let spec_pow = select(140.0, 220.0, quality >= 1.5);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * 3.4 * day;
    let sun_tint = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.64, 0.32), golden);

    var color = mix(refracted, sky_refl, clamp(fresnel * 0.88, 0.06, 0.92)) + sun_tint * spec;

    // Espuma costera animada en orillas someras (< 0.85 m) y bordes de cascadas
    if quality >= 0.5 && !is_swamp {
        let shore_t = 1.0 - smoothstep(0.05, 0.85, min(water_thickness, vertical_depth + 0.25));
        let foam_wave = sin(water_thickness * 9.0 - t * 2.8 + sin(in.world_pos.x * 0.9 + in.world_pos.z * 0.8) * 1.5);
        let foam_mask = shore_t * smoothstep(0.15, 0.72, foam_wave * 0.5 + 0.5 + shore_t * 0.45);
        let foam_col = mix(vec3<f32>(0.85, 0.94, 0.98), vec3<f32>(1.0, 0.84, 0.72), golden * 0.5) * (0.18 + 0.82 * day);
        color = mix(color, foam_col, clamp(foam_mask * 0.72, 0.0, 0.82));
    }

    // Neblina atmosférica a distancia coherente con el horizonte
    let fog_t = smoothstep(frame.fog_params.x, frame.fog_params.y, dist);
    let fog_strength = select(fog_t * fog_t * 0.92, fog_t * 0.18, frame.sun_dir.w > 0.5);
    let fog_color = eval_sky_reflection(normalize(-to_cam), sun);
    color = mix(color, fog_color, fog_strength);

    // Transición ultra-suave en el borde exacto de la orilla (evita línea dura en intersección agua-arena)
    let edge_alpha = smoothstep(0.0, 0.16, water_thickness);
    return vec4<f32>(color, clamp(edge_alpha, 0.08, 1.0));
}
