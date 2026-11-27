//! Zero-allocation GPU-ready particle simulation for Vox Engine v4.
//!
//! Manages two pre-allocated particle pools outputting contiguous `&[ParticleInstance]`:
//! 1. **Camera-local Weather & Ambient Volume** (`36 × 24 × 36 m` seamless wrapping box):
//!    wind-slanted rain streaks, drifting snow flakes, blowing desert sand motes,
//!    Umbra volcanic embers / abyssal wisps, and Aetherium luminous stardust.
//! 2. **World Burst Pool**: gravity-affected bouncy 3D voxel break debris, block-place dust puffs,
//!    and swirling HDR dimensional portal bursts.

use glam::Vec3;
use vox_core::{DimensionId, WeatherKind, WeatherState};
use vox_physics::VoxelQuery;

use crate::{ParticleInstance, particle_kind};

/// Maximum pre-allocated weather / ambient volume particles.
pub const MAX_WEATHER_PARTICLES: usize = 3600;
/// Maximum pre-allocated world burst particles (debris, place puffs, portal bursts).
pub const MAX_BURST_PARTICLES: usize = 2048;
/// Total pre-allocated output instance capacity (`<= 16,384` GPU particle buffer limit).
pub const MAX_TOTAL_PARTICLES: usize = MAX_WEATHER_PARTICLES + MAX_BURST_PARTICLES;

/// Half-extents of the seamless camera-local wrapping weather box (`36 × 24 × 36 m`).
pub const WEATHER_BOX_HALF_XZ: f32 = 18.0;
pub const WEATHER_BOX_HALF_Y: f32 = 12.0;

#[derive(Debug, Clone, Copy)]
struct WeatherSlot {
    /// Camera-relative offset inside `[-18..18, -12..12, -18..18]` or world-wrapped position.
    pos: Vec3,
    seed: f32,
    size_jitter: f32,
    speed_jitter: f32,
    tint_variant: u8,
}

#[derive(Debug, Clone, Copy)]
struct BurstParticle {
    pos: Vec3,
    vel: Vec3,
    size: f32,
    age: f32,
    lifetime: f32,
    gravity: f32,
    drag: f32,
    bounce: f32,
    kind: u32,
    color_rgba: [f32; 4],
}

/// Unified pre-allocated weather + burst particle simulator.
///
/// All internal buffers are allocated once in [`ParticleSystem::new`]; per-frame updates
/// perform zero heap allocations.
pub struct ParticleSystem {
    weather_pool: Vec<WeatherSlot>,
    burst_pool: Vec<BurstParticle>,
    output: Vec<ParticleInstance>,
    quality_scale: f32,
    elapsed: f32,
    initialized_cam: bool,
    last_cam_pos: Vec3,
    active_weather_count: usize,
    last_weather: WeatherState,
    last_dim: DimensionId,
    rng_state: u64,
}

impl Default for ParticleSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleSystem {
    /// Pre-allocates all particle pools with deterministic seeding (zero per-frame allocations).
    pub fn new() -> Self {
        let mut rng_state = 0x564F_5850_4152_5434u64;
        let mut weather_pool = Vec::with_capacity(MAX_WEATHER_PARTICLES);
        for i in 0..MAX_WEATHER_PARTICLES {
            let rx = next_f32(&mut rng_state) * 2.0 - 1.0;
            let ry = next_f32(&mut rng_state) * 2.0 - 1.0;
            let rz = next_f32(&mut rng_state) * 2.0 - 1.0;
            weather_pool.push(WeatherSlot {
                pos: Vec3::new(
                    rx * WEATHER_BOX_HALF_XZ,
                    ry * WEATHER_BOX_HALF_Y,
                    rz * WEATHER_BOX_HALF_XZ,
                ),
                seed: next_f32(&mut rng_state) * std::f32::consts::TAU,
                size_jitter: 0.78 + next_f32(&mut rng_state) * 0.46,
                speed_jitter: 0.84 + next_f32(&mut rng_state) * 0.34,
                tint_variant: (i % 3) as u8,
            });
        }

        Self {
            weather_pool,
            burst_pool: Vec::with_capacity(MAX_BURST_PARTICLES),
            output: Vec::with_capacity(MAX_TOTAL_PARTICLES),
            quality_scale: 1.0,
            elapsed: 0.0,
            initialized_cam: false,
            last_cam_pos: Vec3::ZERO,
            active_weather_count: 0,
            last_weather: WeatherState::default(),
            last_dim: DimensionId::Overworld,
            rng_state,
        }
    }

    /// Sets particle density multiplier (`0.15..=1.5`; e.g., `0.35` on Low, `1.0` on High).
    pub fn set_quality_scale(&mut self, scale: f32) {
        self.quality_scale = if scale.is_finite() {
            scale.clamp(0.15, 1.5)
        } else {
            1.0
        };
    }

    #[inline]
    pub const fn quality_scale(&self) -> f32 {
        self.quality_scale
    }

    /// Clears active transient bursts and re-seeds weather slots back to relative local offsets
    /// (preserving all pre-allocated buffers and preventing `cam_pos` drift across dimension switches).
    pub fn clear(&mut self) {
        self.burst_pool.clear();
        self.output.clear();
        self.active_weather_count = 0;
        self.initialized_cam = false;
        self.reseed_weather_slots_local();
    }

    /// Resets every weather slot to a fresh relative offset inside `[-HALF..HALF]` in-place (0 allocs).
    fn reseed_weather_slots_local(&mut self) {
        for slot in &mut self.weather_pool {
            let rx = next_f32(&mut self.rng_state) * 2.0 - 1.0;
            let ry = next_f32(&mut self.rng_state) * 2.0 - 1.0;
            let rz = next_f32(&mut self.rng_state) * 2.0 - 1.0;
            slot.pos = Vec3::new(
                rx * WEATHER_BOX_HALF_XZ,
                ry * WEATHER_BOX_HALF_Y,
                rz * WEATHER_BOX_HALF_XZ,
            );
        }
    }

    /// Contiguous GPU-ready particle slice generated by the latest update.
    #[inline]
    pub fn instances(&self) -> &[ParticleInstance] {
        &self.output
    }

    /// Number of active rendered particles in the latest frame.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.output.len()
    }

    /// Number of currently active burst particles (debris, place puffs, portal wisps).
    #[inline]
    pub fn burst_count(&self) -> usize {
        self.burst_pool.len()
    }

    /// Advances the seamless camera-local `36 × 24 × 36 m` weather/ambient volume and ticks bursts,
    /// rebuilding the contiguous [`Self::instances`] output buffer with zero heap allocations.
    pub fn update_weather(
        &mut self,
        dt: f32,
        cam_pos: Vec3,
        weather: WeatherState,
        dim: DimensionId,
    ) {
        self.update_with_world::<NoopVoxelQuery>(dt, cam_pos, weather, dim, None);
    }

    /// Advances weather volume + world-colliding bouncy burst particles in a single pass.
    pub fn update_with_world<W: VoxelQuery>(
        &mut self,
        dt: f32,
        cam_pos: Vec3,
        weather: WeatherState,
        dim: DimensionId,
        world: Option<&W>,
    ) {
        if !dt.is_finite() || dt <= 0.0 || !cam_pos.is_finite() {
            return;
        }
        let dt = dt.clamp(0.0001, 0.1);
        let weather = weather.sanitized();
        self.elapsed += dt;
        self.last_weather = weather;
        self.last_dim = dim;

        if !self.initialized_cam {
            // Anchor fresh relative weather slots directly around the camera's starting position.
            for slot in &mut self.weather_pool {
                slot.pos = cam_pos
                    + Vec3::new(
                        slot.pos.x.clamp(-WEATHER_BOX_HALF_XZ, WEATHER_BOX_HALF_XZ),
                        slot.pos.y.clamp(-WEATHER_BOX_HALF_Y, WEATHER_BOX_HALF_Y),
                        slot.pos.z.clamp(-WEATHER_BOX_HALF_XZ, WEATHER_BOX_HALF_XZ),
                    );
            }
            self.initialized_cam = true;
        }
        self.last_cam_pos = cam_pos;

        // 1. Update burst particles (with optional solid-voxel ground bounce).
        self.step_bursts_internal(dt, world);

        // 2. Rebuild contiguous output buffer (capacity pre-allocated -> zero reallocations).
        self.output.clear();

        let target_weather = compute_weather_particle_count(weather, dim, self.quality_scale);
        self.active_weather_count = target_weather;

        let span_xz = WEATHER_BOX_HALF_XZ * 2.0;
        let span_y = WEATHER_BOX_HALF_Y * 2.0;
        let min_x = cam_pos.x - WEATHER_BOX_HALF_XZ;
        let min_y = cam_pos.y - WEATHER_BOX_HALF_Y;
        let min_z = cam_pos.z - WEATHER_BOX_HALF_XZ;

        let wind = weather.wind_strength.max(0.15);
        let flash_boost = weather.lightning_flash * 0.35;

        for idx in 0..target_weather {
            let slot = &mut self.weather_pool[idx];
            let (vel, size, kind, color_rgba) = evaluate_weather_particle(
                slot,
                weather.kind,
                weather.intensity,
                dim,
                wind,
                flash_boost,
                self.elapsed,
            );

            slot.pos += vel * dt;

            // Seamless modular wrap around camera box `36 × 24 × 36 m`.
            slot.pos.x = min_x + (slot.pos.x - min_x).rem_euclid(span_xz);
            slot.pos.y = min_y + (slot.pos.y - min_y).rem_euclid(span_y);
            slot.pos.z = min_z + (slot.pos.z - min_z).rem_euclid(span_xz);

            self.output.push(ParticleInstance {
                pos: slot.pos.to_array(),
                size,
                vel: vel.to_array(),
                kind,
                color_rgba,
            });
        }

        // 3. Append active burst particles.
        for b in &self.burst_pool {
            if self.output.len() >= MAX_TOTAL_PARTICLES {
                break;
            }
            let life_frac = (b.age / b.lifetime).clamp(0.0, 1.0);
            let alpha_fade = if life_frac > 0.72 {
                (1.0 - (life_frac - 0.72) / 0.28).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut color = b.color_rgba;
            color[3] *= alpha_fade;
            let shrink = if b.kind == particle_kind::DEBRIS {
                1.0 - life_frac * 0.35
            } else {
                1.0 - life_frac * 0.20
            };

            self.output.push(ParticleInstance {
                pos: b.pos.to_array(),
                size: (b.size * shrink).max(0.02),
                vel: b.vel.to_array(),
                kind: b.kind,
                color_rgba: color,
            });
        }
    }

    /// Spawns bouncing, gravity-affected 3D voxel debris cubes when a block breaks.
    pub fn spawn_block_break_burst(&mut self, pos: Vec3, albedo_rgb: [f32; 3], count: usize) {
        if !pos.is_finite() {
            return;
        }
        let n = count.clamp(1, 48);
        for _ in 0..n {
            let ox = (self.rand_f32() - 0.5) * 0.76;
            let oy = (self.rand_f32() - 0.5) * 0.76;
            let oz = (self.rand_f32() - 0.5) * 0.76;
            let offset = Vec3::new(ox, oy, oz);
            let radial = offset.normalize_or_zero();
            let speed_h = 1.4 + self.rand_f32() * 3.1;
            let vel = Vec3::new(
                radial.x * speed_h + (self.rand_f32() - 0.5) * 1.4,
                2.0 + self.rand_f32() * 3.8,
                radial.z * speed_h + (self.rand_f32() - 0.5) * 1.4,
            );
            let shade = 0.80 + self.rand_f32() * 0.34;
            let color = [
                (albedo_rgb[0] * shade).clamp(0.0, 1.5),
                (albedo_rgb[1] * shade).clamp(0.0, 1.5),
                (albedo_rgb[2] * shade).clamp(0.0, 1.5),
                1.0,
            ];
            let size = 0.065 + self.rand_f32() * 0.075;
            let lifetime = 0.55 + self.rand_f32() * 0.55;
            self.push_burst(BurstParticle {
                pos: pos + offset,
                vel,
                size,
                age: 0.0,
                lifetime,
                gravity: -18.5,
                drag: 1.1,
                bounce: 0.42,
                kind: particle_kind::DEBRIS,
                color_rgba: color,
            });
        }
    }

    /// Spawns a crisp dust & chip puff around a newly placed block.
    pub fn spawn_block_place_puff(&mut self, pos: Vec3, albedo_rgb: [f32; 3]) {
        if !pos.is_finite() {
            return;
        }
        for i in 0..12 {
            let angle = (i as f32 / 12.0) * std::f32::consts::TAU + self.rand_f32() * 0.35;
            let (s, c) = angle.sin_cos();
            let radius = 0.46 + self.rand_f32() * 0.14;
            let spawn = pos + Vec3::new(c * radius, -0.35 + self.rand_f32() * 0.70, s * radius);
            let vel = Vec3::new(c * (1.2 + self.rand_f32() * 1.1), 0.55 + self.rand_f32() * 1.1, s * (1.2 + self.rand_f32() * 1.1));
            let mix_dust = 0.35;
            let color = [
                (albedo_rgb[0] * (1.0 - mix_dust) + 0.85 * mix_dust).clamp(0.0, 1.2),
                (albedo_rgb[1] * (1.0 - mix_dust) + 0.84 * mix_dust).clamp(0.0, 1.2),
                (albedo_rgb[2] * (1.0 - mix_dust) + 0.80 * mix_dust).clamp(0.0, 1.2),
                0.78,
            ];
            let size = 0.06 + self.rand_f32() * 0.05;
            let lifetime = 0.28 + self.rand_f32() * 0.22;
            self.push_burst(BurstParticle {
                pos: spawn,
                vel,
                size,
                age: 0.0,
                lifetime,
                gravity: -2.2,
                drag: 4.5,
                bounce: 0.0,
                kind: particle_kind::SAND,
                color_rgba: color,
            });
        }
    }

    /// Spawns a swirling luminous HDR burst on portal activation or dimensional arrival.
    pub fn spawn_portal_burst(&mut self, pos: Vec3, dim: DimensionId) {
        if !pos.is_finite() {
            return;
        }
        let (primary, secondary) = match dim {
            DimensionId::Aetherium => ([0.65, 2.25, 2.85, 0.94], [2.65, 2.05, 0.72, 0.92]),
            DimensionId::Umbra => ([2.15, 0.48, 2.95, 0.94], [0.42, 2.35, 2.05, 0.90]),
            DimensionId::Overworld => ([0.72, 2.20, 1.35, 0.92], [2.35, 1.95, 0.82, 0.90]),
        };

        for i in 0..42 {
            let angle = (i as f32 / 42.0) * std::f32::consts::TAU + self.rand_f32() * 0.4;
            let (s, c) = angle.sin_cos();
            let rad = 0.25 + self.rand_f32() * 0.85;
            let y_off = (self.rand_f32() - 0.35) * 1.9;
            let spawn = pos + Vec3::new(c * rad, y_off, s * rad);
            let swirl_speed = 1.8 + self.rand_f32() * 2.8;
            // Tangential + outward spiral launch.
            let vel = Vec3::new(
                c * swirl_speed * 0.75 - s * swirl_speed * 0.65,
                0.8 + self.rand_f32() * 2.4,
                s * swirl_speed * 0.75 + c * swirl_speed * 0.65,
            );
            let color = if i % 2 == 0 { primary } else { secondary };
            let size = 0.09 + self.rand_f32() * 0.11;
            let lifetime = 0.85 + self.rand_f32() * 0.85;
            self.push_burst(BurstParticle {
                pos: spawn,
                vel,
                size,
                age: 0.0,
                lifetime,
                gravity: 0.45,
                drag: 1.8,
                bounce: 0.0,
                kind: particle_kind::PORTAL_WISP,
                color_rgba: color,
            });
        }
    }

    fn push_burst(&mut self, particle: BurstParticle) {
        if self.burst_pool.len() < MAX_BURST_PARTICLES {
            self.burst_pool.push(particle);
        } else {
            // Recycle the oldest burst slot in-place (zero reallocation).
            let mut oldest_idx = 0;
            let mut max_age = -1.0f32;
            for (i, p) in self.burst_pool.iter().enumerate() {
                if p.age > max_age {
                    max_age = p.age;
                    oldest_idx = i;
                }
            }
            self.burst_pool[oldest_idx] = particle;
        }
    }

    fn step_bursts_internal<W: VoxelQuery>(&mut self, dt: f32, world: Option<&W>) {
        let mut idx = 0;
        while idx < self.burst_pool.len() {
            let p = &mut self.burst_pool[idx];
            p.age += dt;
            if p.age >= p.lifetime {
                self.burst_pool.swap_remove(idx);
                continue;
            }

            p.vel.y += p.gravity * dt;
            let drag_factor = (-p.drag * dt).exp();
            p.vel.x *= drag_factor;
            p.vel.z *= drag_factor;

            let next_pos = p.pos + p.vel * dt;
            if p.bounce > 0.0
                && p.vel.y < 0.0
                && let Some(w) = world
            {
                let wx = next_pos.x.floor() as i64;
                let wy = (next_pos.y - p.size * 0.5).floor() as i64;
                let wz = next_pos.z.floor() as i64;
                if w.is_solid(wx, wy, wz) {
                    p.pos.x = next_pos.x;
                    p.pos.z = next_pos.z;
                    p.pos.y = (wy + 1) as f32 + p.size * 0.5;
                    p.vel.y = (-p.vel.y * p.bounce).min(4.0);
                    p.vel.x *= 0.65;
                    p.vel.z *= 0.65;
                    idx += 1;
                    continue;
                }
            }

            p.pos = next_pos;
            idx += 1;
        }
    }

    #[inline]
    fn rand_f32(&mut self) -> f32 {
        next_f32(&mut self.rng_state)
    }
}

struct NoopVoxelQuery;

impl VoxelQuery for NoopVoxelQuery {
    #[inline]
    fn get_voxel(&self, _wx: i64, _wy: i64, _wz: i64) -> vox_voxel::VoxelId {
        vox_voxel::VoxelId::AIR
    }
}

fn compute_weather_particle_count(
    weather: WeatherState,
    dim: DimensionId,
    quality_scale: f32,
) -> usize {
    let intensity = weather.intensity.clamp(0.0, 1.0);
    let base: f32 = match weather.kind {
        WeatherKind::Rain => 2100.0 * intensity.max(0.25),
        WeatherKind::Thunderstorm => 3100.0 * intensity.max(0.35),
        WeatherKind::Snow => 1700.0 * intensity.max(0.25),
        WeatherKind::Sandstorm => 2300.0 * intensity.max(0.30),
        WeatherKind::Clear | WeatherKind::Overcast => match dim {
            DimensionId::Umbra => 260.0,
            DimensionId::Aetherium => 210.0,
            DimensionId::Overworld => {
                if weather.kind == WeatherKind::Clear {
                    48.0
                } else {
                    84.0
                }
            }
        },
    };
    ((base * quality_scale).round() as usize).min(MAX_WEATHER_PARTICLES)
}

fn evaluate_weather_particle(
    slot: &WeatherSlot,
    kind: WeatherKind,
    intensity: f32,
    dim: DimensionId,
    wind: f32,
    flash_boost: f32,
    elapsed: f32,
) -> (Vec3, f32, u32, [f32; 4]) {
    match kind {
        WeatherKind::Rain => {
            let speed = 18.5 * slot.speed_jitter;
            let vel = Vec3::new(wind * 2.8, -speed, wind * 1.15);
            let alpha = (0.42 + intensity * 0.28).clamp(0.25, 0.78);
            (
                vel,
                0.055 * slot.size_jitter,
                particle_kind::RAIN,
                [0.74, 0.85, 0.98, alpha],
            )
        }
        WeatherKind::Thunderstorm => {
            let speed = 23.5 * slot.speed_jitter;
            let vel = Vec3::new(wind * 4.2, -speed, wind * 1.85);
            let b = flash_boost;
            (
                vel,
                0.065 * slot.size_jitter,
                particle_kind::RAIN,
                [
                    (0.76 + b).min(1.35),
                    (0.86 + b).min(1.40),
                    (1.0 + b).min(1.50),
                    (0.55 + intensity * 0.25).clamp(0.4, 0.86),
                ],
            )
        }
        WeatherKind::Snow => {
            let phase = slot.seed + elapsed * 1.45;
            let drift_x = phase.sin() * 1.15 + wind * 0.95;
            let drift_z = (phase * 0.83).cos() * 1.05 + wind * 0.40;
            let vel = Vec3::new(drift_x, -2.5 * slot.speed_jitter, drift_z);
            (
                vel,
                0.095 * slot.size_jitter,
                particle_kind::SNOW,
                [0.95, 0.98, 1.0, (0.62 + intensity * 0.28).clamp(0.4, 0.92)],
            )
        }
        WeatherKind::Sandstorm => {
            let gust = (slot.seed + elapsed * 2.2).sin() * 1.4;
            let vel = Vec3::new(wind * 8.6 * slot.speed_jitter, -0.45 + gust * 0.35, wind * 3.4);
            let color = match slot.tint_variant {
                0 => [0.88, 0.67, 0.38, 0.60],
                1 => [0.82, 0.56, 0.32, 0.54],
                _ => [0.92, 0.75, 0.48, 0.50],
            };
            (vel, 0.11 * slot.size_jitter, particle_kind::SAND, color)
        }
        WeatherKind::Clear | WeatherKind::Overcast => match dim {
            DimensionId::Umbra => {
                // Rising volcanic embers and slow violet-cyan bioluminescent wisps.
                let phase = slot.seed + elapsed * 1.1;
                let swirl_x = phase.sin() * 0.65 + wind * 0.35;
                let swirl_z = phase.cos() * 0.65;
                let rise = (0.75 + 0.55 * (phase * 0.7).sin().abs()) * slot.speed_jitter;
                let (pkind, color) = match slot.tint_variant {
                    0 => (particle_kind::FIREFLY, [2.35, 0.88, 0.24, 0.86]),
                    1 => (particle_kind::PORTAL_WISP, [1.65, 0.45, 2.35, 0.78]),
                    _ => (particle_kind::FIREFLY, [0.42, 1.95, 1.85, 0.76]),
                };
                (Vec3::new(swirl_x, rise, swirl_z), 0.085 * slot.size_jitter, pkind, color)
            }
            DimensionId::Aetherium => {
                // Serene floating golden & sky-cyan stardust motes.
                let phase = slot.seed + elapsed * 0.85;
                let vel = Vec3::new(
                    phase.cos() * 0.55 + wind * 0.45,
                    (phase * 1.3).sin() * 0.38 + 0.12,
                    phase.sin() * 0.55,
                );
                let color = if slot.tint_variant == 0 {
                    [2.10, 1.85, 0.88, 0.82]
                } else {
                    [0.75, 1.95, 2.25, 0.76]
                };
                (
                    vel,
                    0.075 * slot.size_jitter,
                    particle_kind::PORTAL_WISP,
                    color,
                )
            }
            DimensionId::Overworld => {
                // Gentle sunlit floating pollen / atmospheric motes.
                let phase = slot.seed + elapsed * 0.7;
                let vel = Vec3::new(
                    phase.sin() * 0.35 + wind * 0.28,
                    (phase * 1.1).cos() * 0.22,
                    phase.cos() * 0.35,
                );
                (
                    vel,
                    0.055 * slot.size_jitter,
                    particle_kind::SAND,
                    [0.96, 0.94, 0.82, 0.36],
                )
            }
        },
    }
}

#[inline]
fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}
