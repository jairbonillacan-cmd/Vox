// Shader 3D para líneas wireframe: contorno de bloque seleccionado y cable del gancho (Grappling Hook).

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_params: vec4<f32>,
    render_flags: vec4<f32>,
    volumetric_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var clip = frame.view_proj * vec4<f32>(v.pos, 1.0);
    // Pequeño sesgo positivo en Reversed-Z para que el contorno de bloque jamás haga Z-fighting con caras sólidas
    clip.z += 0.00018 * clip.w;
    var out: VsOut;
    out.clip_pos = clip;
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
