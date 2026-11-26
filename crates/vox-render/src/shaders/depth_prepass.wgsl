// Pasada Depth-Only Pre-Pass (cero fragment shader) sobre el buffer Reversed-Z MSAA (`Depth32Float`).
// Decodifica únicamente la posición (y el mismo viento anti-grietas de `voxel.wgsl`) con `@invariant`
// para garantizar igualdad exacta bit-a-bit de `clip_pos.z` en la pasada de color (`depth_compare = Equal`).
// Resultado: CERO overdraw de fragmento en sombras ray-traced DDA y muestreo Probe RTGI.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>, // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
    volumetric_params: vec4<f32>,
}

struct ChunkUniform {
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> chunk: ChunkUniform;

struct VsIn {
    @location(0) packed_pos: u32,
}

@vertex
fn vs_main(v: VsIn) -> @invariant @builtin(position) vec4<f32> {
    let lx = f32(v.packed_pos & 0x7Fu);
    let ly = f32((v.packed_pos >> 7u) & 0x7Fu);
    let lz = f32((v.packed_pos >> 14u) & 0x7Fu);
    let flags = (v.packed_pos >> 26u) & 0x3Fu;

    var world_pos = chunk.origin.xyz + vec3<f32>(lx, ly, lz);

    // Fórmula de viento bit-idéntica a `voxel.wgsl` para que follaje participe en el Early-Z pre-pass
    if (flags & 1u) != 0u {
        let cam_dist = length(world_pos - frame.camera_pos.xyz);
        let dist_fade = 1.0 - smoothstep(65.0, 145.0, cam_dist);
        let t = frame.camera_pos.w;
        let phase1 = world_pos.x * 0.28 + world_pos.z * 0.20 + world_pos.y * 0.16 + t * 1.65;
        let phase2 = world_pos.x * 0.61 - world_pos.z * 0.48 + t * 2.75;
        let sway = (sin(phase1) * 0.026 + sin(phase2) * 0.012) * dist_fade;
        world_pos.x += sway;
        world_pos.z += sway * 0.6;
        world_pos.y += cos(phase1 * 0.8) * 0.008 * dist_fade;
    }

    return frame.view_proj * vec4<f32>(world_pos, 1.0);
}
