// Shader principal de terreno, bosques, ruinas y hongos bioluminiscentes.
// Decodifica PackedVoxelVertex (8 bytes), aplica viento senoidal apilado a hojas,
// muestrea Texture2DArray 16x16 con fract(uv) sin sangrado y calcula atmósfera + ACES.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = pos, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = unused
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var voxel_textures: texture_2d_array<f32>;
@group(1) @binding(1)
var voxel_sampler: sampler;

@group(2) @binding(0)
var<uniform> chunk: ChunkUniform;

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

    var world_pos = chunk.origin.xyz + vec3<f32>(lx, ly, lz);

    // Viento en follaje mediante dos ondas senoidales apiladas (técnica revelada por @jj3maj)
    if (flags & 1u) != 0u {
        let t = frame.camera_pos.w;
        let phase1 = world_pos.x * 0.35 + world_pos.z * 0.22 + world_pos.y * 0.18 + t * 1.9;
        let phase2 = world_pos.x * 0.72 - world_pos.z * 0.55 + t * 3.1;
        let sway = sin(phase1) * 0.055 + sin(phase2) * 0.025;
        world_pos.x += sway;
        world_pos.z += sway * 0.55;
    }

    // Curva suave de Ambient Occlusion en esquinas (0..3)
    var ao_curve = array<f32, 4>(0.42, 0.64, 0.83, 1.0);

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

fn eval_horizon_fog(dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.25, 1.0);
    let day = smoothstep(-0.08, 0.32, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);

    let horizon_day = vec3<f32>(0.62, 0.78, 0.94);
    let horizon_golden = vec3<f32>(0.98, 0.56, 0.30);
    let horizon_night = vec3<f32>(0.04, 0.06, 0.11);
    var fog = mix(mix(horizon_night, horizon_day, day), horizon_golden, golden * 0.75);

    let sun_cos = max(dot(dir, sun), 0.0);
    let sun_tint = mix(vec3<f32>(1.0, 0.94, 0.82), vec3<f32>(1.0, 0.62, 0.32), golden);
    fog += sun_tint * pow(sun_cos, 8.0) * (0.25 + golden * 0.45) * day;
    return fog;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // fract(uv) permite repetir texturas 16x16 nítidas en quads greedy de cualquier tamaño
    let tiled_uv = fract(in.uv);
    let albedo = textureSample(voxel_textures, voxel_sampler, tiled_uv, i32(in.tex_layer)).rgb;

    let sun = normalize(frame.sun_dir.xyz);
    let n = normalize(in.normal);

    let sun_elev = clamp(sun.y, -0.25, 1.0);
    let day = smoothstep(-0.08, 0.25, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.2);

    // Luz directa solar con suavizado ligero y calidez en hora dorada
    let ndl = max(dot(n, sun), 0.0);
    let sun_color = mix(vec3<f32>(1.05, 0.98, 0.88), vec3<f32>(1.35, 0.76, 0.42), golden) * day;

    // Luz ambiental hemisférica (cielo arriba + rebote cálido desde el suelo abajo)
    let sky_hemi = mix(vec3<f32>(0.05, 0.08, 0.15), vec3<f32>(0.36, 0.50, 0.72), day);
    let ground_bounce = mix(vec3<f32>(0.03, 0.04, 0.06), vec3<f32>(0.22, 0.19, 0.15), day);
    let hemi_weight = n.y * 0.5 + 0.5;
    let ambient = mix(ground_bounce, sky_hemi, hemi_weight);

    // Contraste direccional sutil para legibilidad voxel impecable
    let dir_shade = 0.86 + 0.14 * abs(n.y) + 0.06 * max(n.x, 0.0);

    var lit = albedo * (sun_color * ndl * 1.15 + ambient * 0.78) * in.ao * dir_shade;

    // Emisivos bioluminiscentes (hongos cian brillan intensamente incluso en cuevas/noche)
    if (in.flags & 2u) != 0u {
        lit += vec3<f32>(0.18, 1.65, 1.55) * (0.85 + 0.15 * sin(frame.camera_pos.w * 2.5 + in.world_pos.x));
    }

    // Perspectiva aérea / neblina atmosférica direccional
    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let fog_start = frame.fog_params.x;
    let fog_end = frame.fog_params.y;
    let fog_t = smoothstep(fog_start, fog_end, dist);
    // Menos neblina en modo isométrico para nitidez tipo maqueta
    let fog_strength = select(fog_t * fog_t, fog_t * 0.22, frame.sun_dir.w > 0.5);
    let fog_color = eval_horizon_fog(view_dir, sun);

    let final_hdr = mix(lit, fog_color, fog_strength);
    return vec4<f32>(aces_tonemap(final_hdr), 1.0);
}
