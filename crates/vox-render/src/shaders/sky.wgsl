// Cielo atmosférico físico en HDR lineal (Reversed-Z z = 0.0, depth_compare = Equal):
// - Gradiente celeste azul vívido de día, ámbar-melocotón radiante en hora dorada y crepúsculo profundo.
// - Dispersión Rayleigh + Mie Henyey-Greenstein + disco solar y corona HDR (alimenta Bloom físico).
// - Cielo nocturno cristalino con estrellas multicromáticas, Vía Láctea sutil y aurora ártica fluida.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = eye, w = time_sec
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = is_isometric (0/1)
    fog_params: vec4<f32>,   // x = fog_start, y = fog_end, z = aspect, w = water_quality
    render_flags: vec4<f32>, // x = rt_sun_shadows, y = rt_shadow_steps, z = cloud_shadows, w = probe_gi
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VsOut;
    let p = pos[vid];
    // Reversed-Z: el infinito está exactamente en z = 0.0 (Early-Z descarta todos los píxeles de terreno!)
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
    return fract(sin(h) * 43758.5453123);
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.06);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn eval_stars_and_aurora(dir: vec3<f32>, night_factor: f32, time_sec: f32) -> vec3<f32> {
    if night_factor <= 0.01 || dir.y <= 0.02 {
        return vec3<f32>(0.0);
    }
    // Cuadrícula estable en la bóveda celeste (cero deslizamiento al rotar cámara)
    let grid = floor(dir * 205.0);
    let cell_center = normalize(grid + vec3<f32>(0.5));
    let rnd = hash31(grid);
    var col = vec3<f32>(0.0);

    if rnd > 0.984 {
        let ang_dist = length(dir - cell_center) * 205.0;
        let star_core = smoothstep(0.42, 0.05, ang_dist);
        let twinkle = 0.68 + 0.32 * sin(time_sec * (1.8 + fract(rnd * 71.3) * 3.2) + rnd * 62.8);
        let tint_sel = fract(rnd * 137.0);
        let star_tint = mix(vec3<f32>(0.76, 0.88, 1.0), vec3<f32>(1.0, 0.88, 0.68), tint_sel);
        let brightness = (rnd - 0.984) / 0.016;
        col += star_tint * star_core * twinkle * (0.42 + brightness * brightness * 2.35) * smoothstep(0.03, 0.22, dir.y);
    }

    // Banda tenue de Vía Láctea cruzando la bóveda nocturna
    let mw_plane = abs(dot(dir, normalize(vec3<f32>(0.55, 0.36, -0.75))));
    let mw_band = exp(-mw_plane * 5.8) * smoothstep(0.06, 0.35, dir.y);
    let mw_dust = 0.55 + 0.45 * sin(dir.x * 11.0 + dir.z * 9.0) * cos(dir.y * 13.0 - dir.x * 7.0);
    col += vec3<f32>(0.026, 0.036, 0.068) * mw_band * mw_dust;

    // Banda de aurora ártica esmeralda-violeta fluida en cielos nocturnos despejados
    let az = atan2(dir.x, dir.z);
    let ribbon_y = 0.27 + 0.08 * sin(az * 2.3 + time_sec * 0.14) + 0.04 * cos(az * 5.1 - time_sec * 0.21);
    let band = exp(-pow((dir.y - ribbon_y) * 7.2, 2.0));
    let curtain = 0.5 + 0.5 * sin(az * 14.0 + time_sec * 0.45 + sin(az * 4.0) * 2.0);
    let north_mask = smoothstep(-0.28, 0.65, -dir.z);
    let aurora_col = mix(
        vec3<f32>(0.08, 0.92, 0.68),
        vec3<f32>(0.48, 0.28, 0.96),
        clamp((dir.y - 0.20) * 3.0, 0.0, 1.0)
    );
    col += aurora_col * band * curtain * north_mask * 0.34;

    return col * night_factor;
}

fn eval_atmosphere_hdr(dir: vec3<f32>, sun: vec3<f32>, time_sec: f32) -> vec3<f32> {
    let sun_elev = clamp(sun.y, -0.35, 1.0);
    let day = smoothstep(-0.10, 0.26, sun_elev);
    let golden = exp(-abs(sun_elev - 0.14) * 5.0);
    let twilight = exp(-abs(sun_elev + 0.02) * 8.0);
    let night = 1.0 - smoothstep(-0.14, 0.08, sun_elev);

    // Cielo diurno azul cobalto limpio, azur rico en hora dorada (cero gris-lavanda lechoso), índigo estrellado de noche
    let zenith_day = vec3<f32>(0.034, 0.22, 0.84);
    let zenith_golden = vec3<f32>(0.032, 0.20, 0.76);
    let zenith_twilight = vec3<f32>(0.035, 0.072, 0.25);
    let zenith_night = vec3<f32>(0.005, 0.011, 0.034);
    var zenith = mix(zenith_night, zenith_day, day);
    zenith = mix(zenith, zenith_golden, golden * 0.58);
    zenith = mix(zenith, zenith_twilight, twilight * 0.55);

    // Horizonte cristalino azul cielo -> cálido albaricoque-oro luminoso en el hemisferio solar
    let horizon_day = vec3<f32>(0.38, 0.72, 1.02);
    let horizon_golden_cool = vec3<f32>(0.28, 0.54, 0.90);
    let horizon_twilight = vec3<f32>(0.42, 0.20, 0.36);
    let horizon_night = vec3<f32>(0.018, 0.032, 0.072);
    var horizon = mix(horizon_night, horizon_day, day);
    horizon = mix(horizon, horizon_golden_cool, golden * 0.56);
    horizon = mix(horizon, horizon_twilight, twilight * 0.46);

    let dir_xz = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-5, 0.0));
    let sun_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let sun_hemi = smoothstep(-0.22, 0.86, dot(dir_xz, sun_xz));
    let warm_apricot = vec3<f32>(1.88, 0.86, 0.28);
    horizon = mix(horizon, warm_apricot, golden * sun_hemi * 0.88);

    let up = clamp(dir.y, 0.0, 1.0);
    var rayleigh = mix(horizon, zenith, pow(up, 0.50));

    // Banda baja resplandeciente albaricoque-dorada hacia el sol al amanecer/atardecer
    let low_band = exp(-up * 5.2) * golden * (0.20 + 0.80 * sun_hemi);
    rayleigh += vec3<f32>(1.18, 0.52, 0.14) * low_band * 0.56;

    // Dispersión Mie Henyey-Greenstein + disco solar y corona HDR limpia
    let sun_cos = clamp(dot(dir, sun), -1.0, 1.0);
    let sun_pos = max(sun_cos, 0.0);
    let mie_wide = (hg_phase(sun_cos, 0.68) * 0.62 + hg_phase(sun_cos, 0.30) * 0.38) * (0.24 + golden * 0.78) * day;
    let mie_tight = pow(sun_pos, 150.0) * (1.28 + golden * 1.25) * day;
    let sun_disc = smoothstep(0.9990, 0.99968, sun_pos) * 7.4 * day;
    let sun_tint = mix(vec3<f32>(1.08, 0.96, 0.82), vec3<f32>(1.56, 0.76, 0.26), golden);

    // Luna luminosa en la dirección opuesta al sol durante la noche
    let moon_dir = normalize(-sun);
    let moon_cos = max(dot(dir, moon_dir), 0.0);
    let moon_glow = pow(moon_cos, 42.0) * 0.19 * night;
    let moon_disc = smoothstep(0.9993, 0.99972, moon_cos) * 1.65 * night;
    let moon_col = vec3<f32>(0.78, 0.86, 1.0) * (moon_glow + moon_disc);

    var color = rayleigh + sun_tint * (mie_wide + mie_tight + sun_disc) + moon_col;
    color += eval_stars_and_aurora(dir, night, time_sec);

    let below_h = smoothstep(0.0, -0.24, dir.y);
    let ground_haze = mix(horizon * 0.56, vec3<f32>(0.016, 0.026, 0.050), night);
    color = mix(color, ground_haze, below_h);
    return color;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(frame.sun_dir.xyz);
    var ray_dir: vec3<f32>;

    if frame.sun_dir.w > 0.5 {
        // Fondo atmosférico limpio para el modo Isométrico
        let y_grad = clamp(in.ndc.y * 0.42 + 0.30, -0.1, 0.95);
        ray_dir = normalize(vec3<f32>(in.ndc.x * 0.22, y_grad, 0.82));
    } else {
        // Reversed-Z infinito: desproyectar en z = 0.5 evita división por w = 0 en z = 0.0
        let clip_mid = vec4<f32>(in.ndc, 0.5, 1.0);
        let world_mid = frame.inv_view_proj * clip_mid;
        let wp = world_mid.xyz / world_mid.w;
        ray_dir = normalize(wp - frame.camera_pos.xyz);
    }

    let sky_hdr = eval_atmosphere_hdr(ray_dir, sun, frame.camera_pos.w);
    return vec4<f32>(sky_hdr, 1.0);
}
