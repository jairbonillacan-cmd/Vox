// GPU Instanced 3D Particles Pass (Vox Engine v4, capacity 16,384 ParticleInstance).
// Renders RAIN, SNOW, SAND, DEBRIS, FIREFLY, and PORTAL_WISP in HDR space, depth-tested against scene depth!

#import vox::atmosphere::{
    FrameUniforms,
    eval_atmosphere_state,
    apply_unified_fog,
    DIM_OVERWORLD,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct InstIn {
    @location(0) pos: vec3<f32>,
    @location(1) size: f32,
    @location(2) vel: vec3<f32>,
    @location(3) kind: u32,
    @location(4) color_rgba: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) color_rgba: vec4<f32>,
    @location(3) @interpolate(flat) kind: u32,
}

const KIND_RAIN: u32 = 0u;
const KIND_SNOW: u32 = 1u;
const KIND_SAND: u32 = 2u;
const KIND_DEBRIS: u32 = 3u;
const KIND_FIREFLY: u32 = 4u;
const KIND_PORTAL_WISP: u32 = 5u;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid % 6u];

    let to_cam_raw = frame.camera_pos.xyz - inst.pos;
    let cam_dist = length(to_cam_raw);
    let to_cam = select(vec3<f32>(0.0, 0.0, 1.0), to_cam_raw / cam_dist, cam_dist > 1e-4);
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    var cam_right = normalize(cross(world_up, to_cam) + vec3<f32>(1e-4, 0.0, 0.0));
    var cam_up = normalize(cross(to_cam, cam_right));

    var right_axis = cam_right * inst.size;
    var up_axis = cam_up * inst.size;

    if inst.kind == KIND_RAIN {
        // Velocity-aligned thin bright translucent rain streak
        let vel_len = length(inst.vel);
        let streak_dir = select(vec3<f32>(0.0, -1.0, 0.0), inst.vel / vel_len, vel_len > 0.05);
        let side = normalize(cross(to_cam, streak_dir) + vec3<f32>(1e-4, 0.0, 0.0));
        let eff_size = min(inst.size, max(cam_dist, 0.5) * 0.032);
        right_axis = side * (eff_size * 0.22);
        up_axis = streak_dir * (eff_size * clamp(3.6 + vel_len * 0.22, 4.0, 9.0));
    } else if inst.kind == KIND_SNOW {
        // Crisp small crystalline snowflakes (clamped against near-lens bokeh blowout)
        let eff_size = min(inst.size * 0.56, max(cam_dist, 0.5) * 0.016);
        let flutter = frame.camera_pos.w * 2.2 + inst.pos.x * 1.7 + inst.pos.z * 1.3;
        let ca = cos(flutter);
        let sa = sin(flutter);
        right_axis = (cam_right * ca + cam_up * sa) * eff_size;
        up_axis = (-cam_right * sa + cam_up * ca) * eff_size;
    } else if inst.kind == KIND_SAND {
        // Fine wind-elongated ochre sand grains & dust streaks (never oversized bokeh circles)
        let eff_size = min(inst.size * 0.52, max(cam_dist, 0.5) * 0.015);
        let vel_len = length(inst.vel);
        if vel_len > 0.1 {
            let streak_dir = inst.vel / vel_len;
            let side = normalize(cross(to_cam, streak_dir) + vec3<f32>(1e-4, 0.0, 0.0));
            right_axis = side * (eff_size * 0.34);
            up_axis = streak_dir * (eff_size * 2.65);
        } else {
            right_axis = cam_right * (eff_size * 0.55);
            up_axis = cam_up * (eff_size * 0.55);
        }
    } else if inst.kind == KIND_DEBRIS {
        // Tumbling 3D voxel debris shard
        let angle = frame.camera_pos.w * 6.5 + inst.pos.x * 3.1 + inst.pos.z * 2.7;
        let ca = cos(angle);
        let sa = sin(angle);
        right_axis = (cam_right * ca + cam_up * sa) * inst.size;
        up_axis = (-cam_right * sa + cam_up * ca) * inst.size;
    } else if inst.kind == KIND_PORTAL_WISP {
        let vel_len = length(inst.vel);
        if vel_len > 0.15 {
            let streak_dir = inst.vel / vel_len;
            let side = normalize(cross(to_cam, streak_dir) + vec3<f32>(1e-4, 0.0, 0.0));
            right_axis = side * (inst.size * 0.95);
            up_axis = streak_dir * (inst.size * 1.65);
        }
    }

    let world_pos = inst.pos + right_axis * corner.x + up_axis * corner.y;

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = corner * 0.5 + vec2<f32>(0.5);
    out.world_pos = world_pos;
    out.color_rgba = inst.color_rgba;
    out.kind = inst.kind;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let p = in.uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(p, p);
    let sun = normalize(frame.sun_dir.xyz);
    let atm = eval_atmosphere_state(sun, frame.weather_params, frame.env_params);

    let to_frag = in.world_pos - frame.camera_pos.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 0.001);
    let is_iso = frame.sun_dir.w > 0.5;

    let is_weather_kind = in.kind == KIND_RAIN || in.kind == KIND_SNOW || in.kind == KIND_SAND;
    let near_fade = select(
        smoothstep(0.25, 0.55, dist),
        smoothstep(1.6, 3.6, dist),
        is_weather_kind
    );
    if near_fade < 0.02 {
        discard;
    }

    var hdr_col = in.color_rgba.rgb;
    var alpha = in.color_rgba.a * near_fade;

    // Modulate weather particle ambient by day + moonlight + surface mask so rain/snow/sand NEVER glow at midnight or in caves!
    let p_surface = select(1.0, smoothstep(-24.0, 4.0, in.world_pos.y), atm.dim_id == DIM_OVERWORLD);
    let day_moon = clamp(atm.light_energy + atm.moon_energy * 0.24, 0.0, 1.0) * p_surface;
    let p_amb_scale = 0.025 + 0.975 * day_moon;

    if in.kind == KIND_RAIN {
        // Crisp tapered raindrop streak
        let across = exp(-p.x * p.x * 5.2);
        let along = smoothstep(1.0, 0.15, abs(p.y));
        let mask = across * along;
        if mask < 0.03 {
            discard;
        }
        let sky_lit = (atm.sky_hemi * 1.45 + atm.sun_color * 0.25 + atm.moon_color * 0.45) * p_surface
            + vec3<f32>(0.18, 0.24, 0.34) * p_amb_scale;
        hdr_col = mix(in.color_rgba.rgb, vec3<f32>(0.84, 0.92, 1.0), 0.45) * sky_lit * (1.15 + atm.lightning_flash * 1.25);
        alpha *= mask * 0.78;
    } else if in.kind == KIND_SNOW {
        // Crisp delicate crystalline snowflake (star-faceted, never blurry bokeh)
        let r = sqrt(r2);
        let ang = atan2(p.y, p.x);
        let crystal = 0.74 + 0.26 * cos(ang * 6.0);
        let mask = smoothstep(0.92 * crystal, 0.18, r);
        if mask < 0.04 {
            discard;
        }
        let lit = (atm.sky_hemi * 1.35 + atm.sun_color * 0.38 + atm.moon_color * 0.52) * p_surface
            + vec3<f32>(0.22, 0.25, 0.32) * p_amb_scale;
        hdr_col = in.color_rgba.rgb * lit * 1.22;
        alpha *= mask * 0.84;
    } else if in.kind == KIND_SAND {
        // Fine wind-driven ochre sand streak/grain
        let across = exp(-p.x * p.x * 6.4);
        let along = smoothstep(1.0, 0.14, abs(p.y));
        let mask = across * along;
        if mask < 0.03 {
            discard;
        }
        let lit = (atm.sky_hemi * 1.15 + atm.sun_color * 0.48 + atm.moon_color * 0.32) * p_surface
            + vec3<f32>(0.18, 0.12, 0.06) * p_amb_scale;
        hdr_col = in.color_rgba.rgb * lit;
        alpha *= mask * 0.66;
    } else if in.kind == KIND_DEBRIS {
        // Crisp shaded 3D voxel block fragment
        let bevel = 1.0 - smoothstep(0.68, 1.0, max(abs(p.x), abs(p.y)));
        let shade_n = normalize(vec3<f32>(p.x * 0.45, 0.65 - p.y * 0.35, 0.6));
        let ndl = clamp(dot(shade_n, atm.eff_sun) * 0.65 + 0.35, 0.2, 1.0);
        let lit = (atm.sun_color * ndl * 0.85 + atm.moon_color * 0.55) * p_surface
            + mix(atm.ground_bounce, atm.sky_hemi, 0.6) * 0.85;
        hdr_col = in.color_rgba.rgb * lit * (0.72 + 0.28 * bevel);
        alpha = clamp(alpha, 0.85, 1.0);
    } else if in.kind == KIND_FIREFLY {
        // Soft glowing HDR firefly orb (triggers subtle bloom!)
        let core = exp(-r2 * 7.5);
        let halo = exp(-r2 * 2.2) * 0.45;
        let mask = clamp(core + halo, 0.0, 1.0) * smoothstep(1.0, 0.45, sqrt(r2));
        if mask < 0.02 {
            discard;
        }
        let pulse = 0.82 + 0.18 * sin(frame.camera_pos.w * 4.2 + in.world_pos.x * 2.0 + in.world_pos.z * 1.7);
        hdr_col = in.color_rgba.rgb * (2.6 + core * 3.2) * pulse;
        alpha *= mask;
    } else {
        // KIND_PORTAL_WISP: luminous swirling HDR portal orb
        let core = exp(-r2 * 6.0);
        let halo = exp(-r2 * 1.9) * 0.52;
        let mask = clamp(core + halo, 0.0, 1.0) * smoothstep(1.0, 0.40, sqrt(r2));
        if mask < 0.02 {
            discard;
        }
        let pulse = 0.85 + 0.15 * sin(frame.camera_pos.w * 5.4 + in.world_pos.y * 3.1);
        hdr_col = in.color_rgba.rgb * (3.1 + core * 3.8) * pulse;
        alpha *= mask;
    }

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
        frame.camera_pos.w,
        0.0,
        1.0,
        is_iso,
    );
    return vec4<f32>(final_hdr, clamp(alpha, 0.0, 1.0));
}
