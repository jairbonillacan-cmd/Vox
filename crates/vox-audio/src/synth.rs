//! Real-time, zero-allocation procedural stereo DSP synthesizer for Vox Engine v5.
//!
//! Architecture:
//! - **Expressive Composed Music Engine** inspired by C418 & Studio Ghibli:
//!   - Warm **Felt Piano** (soft 2–6 ms hammer felt thump, 3 detuned unison trichord strings,
//!     warm overtone roll-off, velocity-sensitive closing low-pass filter, stereo key-tracking).
//!   - **Karplus-Strong Plucked Acoustic Harp / Guitar** (`PluckedString` with fixed stack ring
//!     buffer `[f32; 512]`, fractional delay interpolation, pluck-position comb warmth, and
//!     in-loop damping low-pass filter).
//!   - **Lush Ensemble Pads**: warm bowed strings + cello swell (Overworld), airy `"oo"`/`"ah"`
//!     vowel-formant celestial choir (Aetherium), and deep resonant bowed cello + sub-drone (Umbra).
//!   - **Composed Musical Progressions & Stepwise Motifs** with human rubato, chord-locked
//!     voicings, and peaceful 5–10 s natural breathing rests between phrases.
//!   - **Dedicated Concert-Hall Stereo Reverb + Subtle Chorus** on the music bus.
//! - **Living Nature Ecology & Weather Ambience**:
//!   - Woodland songbirds (Overworld Day, Clear/Overcast, open sky), evening summer crickets
//!     (Overworld Night, Clear, open sky), undulating pink-noise leaf breeze, rain patter +
//!     droplets, wind gusts, sandstorm grit, and subterranean room tone.
//! - **Real Underwater Acoustics**:
//!   - Smoothly swept ~380 Hz two-stage warm low-pass filter across SFX, weather, and ambience
//!     plus subtle deep hydrophone aquatic rumble when submerged.
//! - **Organic Dual-Layer Foley SFX**:
//!   - Upgraded tactile footsteps for all [`SurfaceSoundKind`] values, punchy block break/place
//!     with micro-debris scatter, jump, impact-scaled landing, ledge mantle, rising-pitch mining
//!     hits, entering/exiting water splashes, grapple, void rescue, portal travel, and thunder.
//! - **Real-time Voxel Cave Reverb** + DC blocker + `tanh` soft limiter guaranteeing finite,
//!   non-clipping output strictly within `-1.0..=1.0` with **zero heap allocations** in the
//!   real-time callback.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use vox_core::{AudioSettings, DimensionId, WeatherKind, WeatherState};
use vox_voxel::SurfaceSoundKind;

use crate::{AcousticEnvironment, AudioConfig};

/// Maximum simultaneous polyphonic SFX voices (fixed stack array, zero heap allocations).
pub const MAX_SFX_VOICES: usize = 16;
/// Maximum simultaneous melodic music notes in the generative music engine.
pub const MAX_MUSIC_NOTES: usize = 12;
/// Maximum simultaneous Karplus-Strong plucked acoustic strings (fixed stack array).
pub const MAX_PLUCKED_STRINGS: usize = 6;
/// Fixed stack ring-buffer length for each Karplus-Strong plucked acoustic string.
const PLUCK_BUF_LEN: usize = 512;
/// Bounded command channel capacity between the game thread and real-time audio callback.
pub const COMMAND_QUEUE_CAPACITY: usize = 256;

/// Lock-free commands sent from simulation/gameplay to the real-time synthesizer.
#[derive(Debug, Clone)]
pub enum AudioCommand {
    SetSettings(AudioSettings),
    SetVoxelReverbEnabled(bool),
    SetEnvironment {
        dimension: DimensionId,
        weather: WeatherState,
        acoustic: AcousticEnvironment,
        time_of_day: f32,
    },
    SetUnderwater(bool),
    PlayFootstep(SurfaceSoundKind),
    PlayBlockBreak(SurfaceSoundKind),
    PlayBlockPlace(SurfaceSoundKind),
    PlayGrapple {
        latched: bool,
    },
    PlayGrappleDetach,
    PlayVoidRescue,
    PlayPortalTravel(DimensionId),
    PlayThunder {
        distance_01: f32,
    },
    PlayJump,
    PlayLand {
        surface: SurfaceSoundKind,
        impact_speed: f32,
    },
    PlayMantle,
    PlayMineHit {
        surface: SurfaceSoundKind,
        progress_01: f32,
    },
    PlayWaterSplash {
        entering: bool,
        speed: f32,
    },
}

// ============================================================================
// Core Zero-Allocation DSP Primitives
// ============================================================================

/// Deterministic fast xorshift64 PRNG for real-time noise and organic variation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct XorShift64(u64);

impl XorShift64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform random float in `0.0..1.0`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Bipolar uniform random float in `-1.0..1.0`.
    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Uniform random float in `lo..hi`.
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Zero-allocation 3-stage Paul Kellet economy pink-noise filter (`-3 dB/oct` warm texture).
#[derive(Debug, Clone, Copy, Default)]
struct PinkNoise {
    b0: f32,
    b1: f32,
    b2: f32,
}

impl PinkNoise {
    #[inline]
    fn process(&mut self, white: f32) -> f32 {
        self.b0 = flush_denormal(0.99765 * self.b0 + white * 0.099_046_0);
        self.b1 = flush_denormal(0.96300 * self.b1 + white * 0.296_516_4);
        self.b2 = flush_denormal(0.57000 * self.b2 + white * 1.052_691_3);
        (self.b0 + self.b1 + self.b2 + white * 0.1848) * 0.22
    }
}

/// Zero-allocation one-pole low-pass filter.
#[derive(Debug, Clone, Copy, Default)]
struct OnePoleLp {
    state: f32,
}

impl OnePoleLp {
    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, inv_sr: f32) -> f32 {
        let alpha = (1.0 - (-TAU * cutoff_hz * inv_sr).exp()).clamp(0.0005, 0.99);
        self.state = flush_denormal(self.state + alpha * (input - self.state));
        self.state
    }
}

/// Simple zero-allocation Chamberlin state-variable filter (LP / BP / HP).
#[derive(Debug, Clone, Copy, Default)]
struct SvfFilter {
    lp: f32,
    bp: f32,
}

impl SvfFilter {
    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32) {
        let f = (2.0 * (PI * cutoff_hz / sample_rate).min(0.45)).sin();
        let damp = (1.0 / q.max(0.5)).clamp(0.14, 2.0);
        let hp = input - self.lp - damp * self.bp;
        self.bp = flush_denormal(self.bp + f * hp);
        self.lp = flush_denormal(self.lp + f * self.bp);
        // Clamp internal states against extreme inputs for unconditional stability.
        self.bp = self.bp.clamp(-8.0, 8.0);
        self.lp = self.lp.clamp(-8.0, 8.0);
        (self.lp, self.bp, hp)
    }
}

#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let clamped = pan.clamp(-1.0, 1.0);
    let angle = (clamped + 1.0) * 0.5 * FRAC_PI_2;
    (angle.cos(), angle.sin())
}

// ============================================================================
// Organic Multi-Layer Foley SFX Voice Pool
// ============================================================================

/// Single damped/swept sinusoidal or gentle-FM tonal partial inside an SFX voice.
#[derive(Debug, Clone, Copy, Default)]
struct TonePartial {
    freq_start: f32,
    freq_end: f32,
    /// When `> 0.0`, sweeps exponentially (`freq_end + (freq_start - freq_end) * e^(-pitch_decay * t)`)
    /// for natural percussive thuds & liquid bubble chirps. When `0.0`, sweeps linearly over voice life.
    pitch_decay: f32,
    phase: f32,
    mod_phase: f32,
    fm_ratio: f32,
    fm_index: f32,
    amp: f32,
    /// Exponential decay per second (`e^(-decay * t)`).
    decay_rate: f32,
    /// Optional onset delay in samples (for staggered bubbles / double-contact foley).
    delay_samples: u32,
}

#[derive(Debug, Clone, Copy, Default)]
enum NoiseFilterMode {
    #[default]
    Band,
    Low,
    High,
}

/// Fixed-size polyphonic dual-layer organic SFX voice (zero heap allocation).
#[derive(Debug, Clone, Copy, Default)]
struct SfxVoice {
    active: bool,
    age: u32,
    duration: u32,
    attack_samples: u32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    reverb_send: f32,
    tones: [TonePartial; 3],
    // Layer 1: warm low-passed body / heel impact noise
    body_amp: f32,
    body_decay_rate: f32,
    body_cutoff_hz: f32,
    body_lp: OnePoleLp,
    // Layer 2: primary shaped material noise (with pink/white warmth blend)
    noise_amp: f32,
    noise_decay_rate: f32,
    noise_cutoff_start: f32,
    noise_cutoff_end: f32,
    noise_q: f32,
    noise_pink_mix: f32,
    noise_mode: NoiseFilterMode,
    noise_filter: SvfFilter,
    noise_pink: PinkNoise,
    // Layer 3: optional delayed micro-texture / toe-roll / debris scatter layer
    tex_amp: f32,
    tex_delay_samples: u32,
    tex_decay_rate: f32,
    tex_cutoff_start: f32,
    tex_cutoff_end: f32,
    tex_q: f32,
    tex_pink_mix: f32,
    tex_mode: NoiseFilterMode,
    tex_grain_hz: f32,
    tex_grain_phase: f32,
    tex_grain_depth: f32,
    tex_filter: SvfFilter,
    tex_pink: PinkNoise,
    /// Optional slow amplitude rumble modulation (used by rolling thunder & portal swell).
    rumble_hz: f32,
    rumble_phase: f32,
    rumble_depth: f32,
}

impl SfxVoice {
    fn reset_common(
        duration_secs: f32,
        attack_secs: f32,
        gain: f32,
        pan: f32,
        reverb_send: f32,
        sample_rate: f32,
    ) -> Self {
        let (pan_l, pan_r) = pan_gains(pan);
        Self {
            active: true,
            age: 0,
            duration: (duration_secs * sample_rate).max(16.0) as u32,
            attack_samples: (attack_secs * sample_rate).max(1.0) as u32,
            gain,
            pan_l,
            pan_r,
            reverb_send: reverb_send.clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    #[inline]
    fn sample(&mut self, rng: &mut XorShift64, sample_rate: f32, inv_sr: f32) -> (f32, f32, f32) {
        if !self.active {
            return (0.0, 0.0, 0.0);
        }
        let t_norm = self.age as f32 / self.duration.max(1) as f32;
        let t_sec = self.age as f32 * inv_sr;

        // Smooth raised-cosine attack to eliminate electronic onset clicks.
        let attack = if self.age < self.attack_samples {
            let p = self.age as f32 / self.attack_samples.max(1) as f32;
            0.5 - 0.5 * (p * PI).cos()
        } else {
            1.0
        };
        // Smooth cosine fade on final 12% to prevent clicks when the voice completes.
        let release = if t_norm > 0.88 {
            let p = ((1.0 - t_norm) / 0.12).clamp(0.0, 1.0);
            0.5 - 0.5 * (p * PI).cos()
        } else {
            1.0
        };

        let mut sig = 0.0f32;

        // Tonal / modal partials
        for tone in &mut self.tones {
            if tone.amp <= 1e-5 || self.age < tone.delay_samples {
                continue;
            }
            let local_age = self.age - tone.delay_samples;
            let local_t = local_age as f32 * inv_sr;
            let local_attack = if local_age < 24 {
                local_age as f32 / 24.0
            } else {
                1.0
            };
            let env = (-tone.decay_rate * local_t).exp() * local_attack;
            let freq = if tone.pitch_decay > 1e-4 {
                let p_env = (-tone.pitch_decay * local_t).exp();
                tone.freq_end + (tone.freq_start - tone.freq_end) * p_env
            } else {
                tone.freq_start + (tone.freq_end - tone.freq_start) * t_norm
            };
            tone.phase = wrap_phase(tone.phase + freq.max(18.0) * inv_sr);
            let sample = if tone.fm_index > 1e-4 {
                tone.mod_phase =
                    wrap_phase(tone.mod_phase + freq.max(18.0) * tone.fm_ratio * inv_sr);
                let mod_env = (-tone.decay_rate * 2.4 * local_t).exp();
                let fm = (tone.mod_phase * TAU).sin() * tone.fm_index * mod_env;
                (tone.phase * TAU + fm).sin()
            } else {
                (tone.phase * TAU).sin()
            };
            sig += sample * tone.amp * env;
        }

        // Layer 1: warm low-passed body thud noise
        if self.body_amp > 1e-5 {
            let b_env = (-self.body_decay_rate * t_sec).exp();
            let white = rng.next_bipolar();
            let thud = self.body_lp.process(white, self.body_cutoff_hz.max(45.0), inv_sr);
            sig += thud * self.body_amp * b_env * 2.1;
        }

        // Layer 2: primary shaped material noise
        if self.noise_amp > 1e-5 {
            let n_env = (-self.noise_decay_rate * t_sec).exp();
            let cutoff = (self.noise_cutoff_start
                + (self.noise_cutoff_end - self.noise_cutoff_start) * t_norm)
                .clamp(35.0, sample_rate * 0.42);
            let white = rng.next_bipolar();
            let src = if self.noise_pink_mix > 1e-3 {
                let pink = self.noise_pink.process(white);
                white * (1.0 - self.noise_pink_mix) + pink * self.noise_pink_mix * 1.45
            } else {
                white
            };
            let (lp, bp, hp) = self
                .noise_filter
                .process(src, cutoff, self.noise_q.max(0.5), sample_rate);
            let filtered = match self.noise_mode {
                NoiseFilterMode::Band => bp,
                NoiseFilterMode::Low => lp,
                NoiseFilterMode::High => hp,
            };
            sig += filtered * self.noise_amp * n_env;
        }

        // Layer 3: delayed material texture / toe-scuff / micro-debris scatter
        if self.tex_amp > 1e-5 && self.age >= self.tex_delay_samples {
            let local_age = self.age - self.tex_delay_samples;
            let local_t = local_age as f32 * inv_sr;
            let local_attack = if local_age < 96 {
                let p = local_age as f32 / 96.0;
                0.5 - 0.5 * (p * PI).cos()
            } else {
                1.0
            };
            let local_norm = (local_age as f32
                / self.duration.saturating_sub(self.tex_delay_samples).max(1) as f32)
                .clamp(0.0, 1.0);
            let t_env = (-self.tex_decay_rate * local_t).exp() * local_attack;
            let cutoff = (self.tex_cutoff_start
                + (self.tex_cutoff_end - self.tex_cutoff_start) * local_norm)
                .clamp(45.0, sample_rate * 0.42);
            let white = rng.next_bipolar();
            let src = if self.tex_pink_mix > 1e-3 {
                let pink = self.tex_pink.process(white);
                white * (1.0 - self.tex_pink_mix) + pink * self.tex_pink_mix * 1.45
            } else {
                white
            };
            let (lp, bp, hp) = self
                .tex_filter
                .process(src, cutoff, self.tex_q.max(0.5), sample_rate);
            let filtered = match self.tex_mode {
                NoiseFilterMode::Band => bp,
                NoiseFilterMode::Low => lp,
                NoiseFilterMode::High => hp,
            };
            let grain_mod = if self.tex_grain_depth > 1e-4 {
                self.tex_grain_phase =
                    wrap_phase(self.tex_grain_phase + self.tex_grain_hz * inv_sr);
                let wave = 0.5 + 0.5 * (self.tex_grain_phase * TAU).sin();
                1.0 - self.tex_grain_depth * (1.0 - wave * wave)
            } else {
                1.0
            };
            sig += filtered * self.tex_amp * t_env * grain_mod;
        }

        // Optional rolling modulation (thunder / dimensional portal shimmer)
        let rumble_mod = if self.rumble_depth > 1e-4 {
            self.rumble_phase = wrap_phase(self.rumble_phase + self.rumble_hz * inv_sr);
            1.0 - self.rumble_depth * (0.5 - 0.5 * (self.rumble_phase * TAU).sin())
        } else {
            1.0
        };

        let out = sig * attack * release * rumble_mod * self.gain;

        self.age += 1;
        if self.age >= self.duration {
            self.active = false;
        }

        (out * self.pan_l, out * self.pan_r, self.reverb_send)
    }
}

// ============================================================================
// Karplus-Strong Plucked Acoustic Harp / Guitar (Fixed [f32; 512] Ring Buffer)
// ============================================================================

/// Parameters for plucking a physical-modeling [`PluckedString`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct PluckParams {
    pub dimension: DimensionId,
    pub freq_hz: f32,
    pub velocity: f32,
    pub brightness: f32,
    pub damping: f32,
    pub decay_secs: f32,
    pub pan: f32,
    pub body_freq_hz: f32,
}

/// Zero-allocation Karplus-Strong physical waveguide acoustic harp / guitar string
/// backed by a fixed stack ring buffer `[f32; 512]` with fractional-delay interpolation
/// and an in-loop low-pass damping filter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PluckedString {
    active: bool,
    dimension: DimensionId,
    buf: [f32; PLUCK_BUF_LEN],
    write_idx: usize,
    delay_samples: f32,
    lp_state: f32,
    damping: f32,
    feedback: f32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    body_filter: SvfFilter,
    body_freq: f32,
    age: u32,
    max_samples: u32,
    clock_div: u32,
    clock_acc: u32,
    prev_out: f32,
    curr_out: f32,
    energy_env: f32,
}

impl Default for PluckedString {
    fn default() -> Self {
        Self {
            active: false,
            dimension: DimensionId::Overworld,
            buf: [0.0; PLUCK_BUF_LEN],
            write_idx: 0,
            delay_samples: 128.0,
            lp_state: 0.0,
            damping: 0.28,
            feedback: 0.995,
            gain: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
            body_filter: SvfFilter::default(),
            body_freq: 260.0,
            age: 0,
            max_samples: 1,
            clock_div: 1,
            clock_acc: 0,
            prev_out: 0.0,
            curr_out: 0.0,
            energy_env: 0.0,
        }
    }
}

impl PluckedString {
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    pub(crate) fn pluck(
        &mut self,
        params: PluckParams,
        sample_rate: f32,
        rng: &mut XorShift64,
    ) {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        // Sub-clock divisor keeps `[f32; 512]` accurately tuned down to ~98 Hz even at 96/192 kHz.
        let clock_div = ((sr / 48_000.0).ceil() as u32).clamp(1, 4);
        let eff_sr = sr / (clock_div as f32);

        let freq = params.freq_hz.clamp(98.0, 2600.0);
        let damping = params.damping.clamp(0.10, 0.62);
        let brightness = params.brightness.clamp(0.15, 1.0);
        let velocity = params.velocity.clamp(0.05, 1.0);
        let decay_secs = params.decay_secs.clamp(0.6, 5.0);

        // Compensate fractional group delay of the 1-pole loop damping filter.
        let group_delay = damping / (1.0 - damping).max(0.25);
        let delay_samples =
            (eff_sr / freq - group_delay.min(0.85)).clamp(6.0, (PLUCK_BUF_LEN - 4) as f32);
        let init_len = (delay_samples.ceil() as usize).clamp(8, PLUCK_BUF_LEN - 1);

        // Clear buffer and synthesize warm physical finger/harp pluck excitation.
        self.buf = [0.0; PLUCK_BUF_LEN];
        let mut pink = PinkNoise::default();
        for (i, slot) in self.buf.iter_mut().enumerate().take(init_len) {
            let phase = i as f32 / init_len as f32;
            // Subtle warm triangular displacement + finger-plucked pink/white noise burst.
            let tri = if phase < 0.28 {
                phase / 0.28
            } else {
                (1.0 - phase) / 0.72
            } * 2.0
                - 1.0;
            let white = rng.next_bipolar();
            let p = pink.process(white);
            let noise = p * (1.15 - 0.45 * brightness) + white * (0.28 * brightness);
            *slot = noise * 0.72 + tri * 0.28;
        }

        // Pluck-position comb shaping (~27% along string) for authentic hollow acoustic harp/guitar tone.
        let pluck_offset = ((init_len as f32 * 0.27).round() as usize).clamp(2, init_len - 1);
        let mut temp = [0.0f32; PLUCK_BUF_LEN];
        for (i, slot) in temp.iter_mut().enumerate().take(init_len) {
            let shifted = self.buf[(i + pluck_offset) % init_len];
            *slot = self.buf[i] - 0.58 * shifted;
        }
        self.buf[..init_len].copy_from_slice(&temp[..init_len]);

        // Two-pass smoothing controlled by brightness so soft plucks sound velvety and nylon-warm.
        let smooth_passes = if brightness < 0.55 { 3 } else { 2 };
        let w_side = (0.30 - 0.14 * brightness).clamp(0.10, 0.30);
        let w_center = 1.0 - 2.0 * w_side;
        for _ in 0..smooth_passes {
            for (i, slot) in temp.iter_mut().enumerate().take(init_len) {
                let prev = self.buf[(i + init_len - 1) % init_len];
                let curr = self.buf[i];
                let next = self.buf[(i + 1) % init_len];
                *slot = prev * w_side + curr * w_center + next * w_side;
            }
            self.buf[..init_len].copy_from_slice(&temp[..init_len]);
        }

        // Remove exact DC offset and normalize excitation peak safely.
        let mean: f32 = self.buf[..init_len].iter().sum::<f32>() / init_len as f32;
        let mut peak = 0.001f32;
        for s in &mut self.buf[..init_len] {
            *s -= mean;
            peak = peak.max(s.abs());
        }
        let norm = (0.82 / peak).min(2.5);
        for s in &mut self.buf[..init_len] {
            *s *= norm;
        }

        // Frequency-compensated loop retention so every pitch rings naturally and decays cleanly.
        let feedback = (-3.4 / (decay_secs * freq)).exp().clamp(0.955, 0.9982);
        let (pan_l, pan_r) = pan_gains(params.pan);

        self.active = true;
        self.dimension = params.dimension;
        self.write_idx = init_len % PLUCK_BUF_LEN;
        self.delay_samples = delay_samples;
        self.lp_state = 0.0;
        self.damping = damping;
        self.feedback = feedback;
        self.gain = velocity * 0.24;
        self.pan_l = pan_l;
        self.pan_r = pan_r;
        self.body_filter = SvfFilter::default();
        self.body_freq = params.body_freq_hz.clamp(160.0, 480.0);
        self.age = 0;
        self.max_samples = ((decay_secs * 1.45) * sr).max(256.0) as u32;
        self.clock_div = clock_div;
        self.clock_acc = 0;
        self.prev_out = 0.0;
        self.curr_out = 0.0;
        self.energy_env = 1.0;
    }

    #[inline]
    pub(crate) fn sample(&mut self, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        if self.clock_acc == 0 {
            self.prev_out = self.curr_out;

            // Fractional delay read via linear interpolation.
            let mut read_pos = self.write_idx as f32 - self.delay_samples;
            while read_pos < 0.0 {
                read_pos += PLUCK_BUF_LEN as f32;
            }
            let i0 = (read_pos as usize) % PLUCK_BUF_LEN;
            let i1 = (i0 + 1) % PLUCK_BUF_LEN;
            let frac = read_pos - read_pos.floor();
            let delayed = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);

            // Gentle low-pass damping filter inside the Karplus-Strong waveguide loop.
            let filtered = flush_denormal(
                delayed * (1.0 - self.damping) + self.lp_state * self.damping,
            );
            self.lp_state = filtered;

            let next_val = flush_denormal((filtered * self.feedback).clamp(-2.0, 2.0));
            self.buf[self.write_idx] = next_val;
            self.write_idx = (self.write_idx + 1) % PLUCK_BUF_LEN;

            // Subtle wooden harp / guitar soundboard resonance.
            let eff_sr = sample_rate / (self.clock_div as f32);
            let (_, body_bp, _) =
                self.body_filter
                    .process(filtered, self.body_freq, 1.35, eff_sr);
            self.curr_out = flush_denormal(filtered * 0.80 + body_bp * 0.26);
            self.energy_env =
                flush_denormal(self.energy_env * 0.996 + self.curr_out.abs() * 0.004);
        }

        let sig = if self.clock_div == 1 {
            self.curr_out
        } else {
            let frac = self.clock_acc as f32 / self.clock_div as f32;
            self.prev_out + frac * (self.curr_out - self.prev_out)
        };

        self.clock_acc += 1;
        if self.clock_acc >= self.clock_div {
            self.clock_acc = 0;
        }

        // Smooth 3ms attack & clean release fade near end of lifetime.
        let attack_len = (0.003 * sample_rate).max(8.0) as u32;
        let attack = if self.age < attack_len {
            let p = self.age as f32 / attack_len as f32;
            0.5 - 0.5 * (p * PI).cos()
        } else {
            1.0
        };
        let t_norm = self.age as f32 / self.max_samples.max(1) as f32;
        let release = if t_norm > 0.85 {
            ((1.0 - t_norm) / 0.15).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let out = sig * attack * release * self.gain;

        self.age += 1;
        if self.age >= self.max_samples || (self.age > 4096 && self.energy_env < 2e-5) {
            self.active = false;
        }

        (out * self.pan_l, out * self.pan_r)
    }
}

// ============================================================================
// Expressive Acoustic Instruments: Felt Piano, Lydian Celesta & Basalt Bells
// ============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum InstrumentKind {
    #[default]
    FeltPiano,
    LydianCelesta,
    BasaltBell,
}

/// Melodic acoustic instrument voice (Felt Piano, Lydian Celesta, Tubular Basalt Bell).
#[derive(Debug, Clone, Copy, Default)]
struct MusicNote {
    active: bool,
    dimension: DimensionId,
    kind: InstrumentKind,
    age: u32,
    duration: u32,
    attack_samples: u32,
    freq: f32,
    /// Center string + two subtly detuned unison trichord strings (for Felt Piano warmth).
    phase_c: f32,
    phase_l: f32,
    phase_r: f32,
    /// Additional partial/modal phase for celesta & tubular basalt bell.
    modal_phase_a: f32,
    modal_phase_b: f32,
    detune_ratio: f32,
    velocity: f32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    decay_rate: f32,
    brightness: f32,
    /// Per-note dynamic velocity-sensitive low-pass filter state.
    lp: OnePoleLp,
    /// Soft felt hammer thump LP state.
    hammer_lp: OnePoleLp,
    hammer_phase: f32,
}

impl MusicNote {
    fn new_felt_piano(
        dimension: DimensionId,
        freq: f32,
        velocity: f32,
        brightness: f32,
        duration_secs: f32,
        pan_jitter: f32,
        sample_rate: f32,
    ) -> Self {
        let vel = velocity.clamp(0.15, 1.0);
        // Subtle stereo key-tracking: bass slightly left, treble slightly right (centered around C4).
        let key_pan = ((freq / 261.63).log2() * 0.22 + pan_jitter).clamp(-0.62, 0.62);
        let (pan_l, pan_r) = pan_gains(key_pan);
        // Slightly faster decay in treble, longer singing resonance in bass (like real piano strings).
        let register = (freq / 261.63).clamp(0.35, 3.5);
        let decay_rate = (0.72 + 0.34 * register.sqrt()).clamp(0.55, 1.75);
        // Gentle felt attack: softer notes have slightly slower wool-hammer onset.
        let attack_secs = (0.005 + (1.0 - vel) * 0.007).clamp(0.004, 0.014);

        Self {
            active: true,
            dimension,
            kind: InstrumentKind::FeltPiano,
            age: 0,
            duration: (duration_secs * sample_rate).max(256.0) as u32,
            attack_samples: (attack_secs * sample_rate).max(8.0) as u32,
            freq,
            phase_c: 0.0,
            phase_l: 0.13,
            phase_r: 0.41,
            modal_phase_a: 0.0,
            modal_phase_b: 0.0,
            detune_ratio: 0.00074, // ~1.28 cents trichord unison warmth
            velocity: vel,
            gain: vel * 0.24,
            pan_l,
            pan_r,
            decay_rate,
            brightness: brightness.clamp(0.20, 1.0),
            lp: OnePoleLp::default(),
            hammer_lp: OnePoleLp::default(),
            hammer_phase: 0.0,
        }
    }

    fn new_lydian_celesta(
        dimension: DimensionId,
        freq: f32,
        velocity: f32,
        duration_secs: f32,
        pan: f32,
        sample_rate: f32,
    ) -> Self {
        let vel = velocity.clamp(0.15, 1.0);
        let (pan_l, pan_r) = pan_gains(pan);
        Self {
            active: true,
            dimension,
            kind: InstrumentKind::LydianCelesta,
            age: 0,
            duration: (duration_secs * sample_rate).max(256.0) as u32,
            attack_samples: (0.0045 * sample_rate).max(8.0) as u32,
            freq,
            phase_c: 0.0,
            phase_l: 0.07,
            phase_r: 0.31,
            modal_phase_a: 0.0,
            modal_phase_b: 0.0,
            detune_ratio: 0.0011,
            velocity: vel,
            gain: vel * 0.19,
            pan_l,
            pan_r,
            decay_rate: 1.18,
            brightness: 0.85,
            lp: OnePoleLp::default(),
            hammer_lp: OnePoleLp::default(),
            hammer_phase: 0.0,
        }
    }

    fn new_basalt_bell(
        dimension: DimensionId,
        freq: f32,
        velocity: f32,
        duration_secs: f32,
        pan: f32,
        sample_rate: f32,
    ) -> Self {
        let vel = velocity.clamp(0.15, 1.0);
        let (pan_l, pan_r) = pan_gains(pan);
        Self {
            active: true,
            dimension,
            kind: InstrumentKind::BasaltBell,
            age: 0,
            duration: (duration_secs * sample_rate).max(256.0) as u32,
            attack_samples: (0.009 * sample_rate).max(8.0) as u32,
            freq,
            phase_c: 0.0,
            phase_l: 0.19,
            phase_r: 0.53,
            modal_phase_a: 0.0,
            modal_phase_b: 0.0,
            detune_ratio: 0.0009,
            velocity: vel,
            gain: vel * 0.21,
            pan_l,
            pan_r,
            decay_rate: 0.68,
            brightness: 0.55,
            lp: OnePoleLp::default(),
            hammer_lp: OnePoleLp::default(),
            hammer_phase: 0.0,
        }
    }

    #[inline]
    fn sample(&mut self, rng: &mut XorShift64, inv_sr: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t_sec = self.age as f32 * inv_sr;
        let t_norm = self.age as f32 / self.duration.max(1) as f32;
        let attack = if self.age < self.attack_samples {
            let p = self.age as f32 / self.attack_samples.max(1) as f32;
            0.5 - 0.5 * (p * PI).cos()
        } else {
            1.0
        };
        let tail_fade = if t_norm > 0.85 {
            let p = ((1.0 - t_norm) / 0.15).clamp(0.0, 1.0);
            0.5 - 0.5 * (p * PI).cos()
        } else {
            1.0
        };

        let out = match self.kind {
            InstrumentKind::FeltPiano => {
                // Two-stage singing acoustic piano envelope (prompt bloom + warm sustain).
                let fast_env = (-self.decay_rate * 2.1 * t_sec).exp();
                let slow_env = (-self.decay_rate * 0.44 * t_sec).exp();
                let env = 0.54 * fast_env + 0.46 * slow_env;

                let ov2 = (-self.decay_rate * 1.45 * t_sec).exp();
                let ov3 = (-self.decay_rate * 2.55 * t_sec).exp();
                let ov4 = (-self.decay_rate * 4.20 * t_sec).exp();

                // 3 subtly detuned unison strings (trichord warmth!).
                self.phase_c = wrap_phase(self.phase_c + self.freq * inv_sr);
                self.phase_l =
                    wrap_phase(self.phase_l + self.freq * (1.0 - self.detune_ratio) * inv_sr);
                self.phase_r =
                    wrap_phase(self.phase_r + self.freq * (1.0 + self.detune_ratio) * inv_sr);

                let (s1, c1) = (self.phase_c * TAU).sin_cos();
                let s2 = 2.0 * s1 * c1; // sin(2x)
                let s3 = s1 * (3.0 - 4.0 * s1 * s1); // sin(3x)
                let s4 = 2.0 * s2 * (2.0 * c1 * c1 - 1.0); // sin(4x)

                let u1 = (self.phase_l * TAU).sin()
                    + 0.18 * self.brightness * ov2 * (self.phase_l * 2.0 * TAU).sin();
                let u2 = (self.phase_r * TAU).sin()
                    + 0.18 * self.brightness * ov2 * (self.phase_r * 2.0 * TAU).sin();

                let b = self.brightness * (0.55 + 0.45 * self.velocity);
                let center_str = s1 + 0.30 * b * ov2 * s2 + 0.12 * b * ov3 * s3 + 0.045 * b * ov4 * s4;
                let strings = (center_str * 0.54 + (u1 + u2) * 0.25) * env;

                // Soft percussive hammer felt thump transient (2–6 ms low-passed felt impact).
                let hammer = if t_sec < 0.028 {
                    let h_env = (-390.0 * t_sec).exp();
                    let felt_noise = self.hammer_lp.process(
                        rng.next_bipolar(),
                        260.0 + 300.0 * self.velocity,
                        inv_sr,
                    );
                    self.hammer_phase = wrap_phase(self.hammer_phase + 148.0 * inv_sr);
                    let keybed = (self.hammer_phase * TAU).sin() * (-320.0 * t_sec).exp() * 0.16;
                    (felt_noise * 0.72 + keybed) * h_env * (0.28 + 0.26 * self.velocity)
                } else {
                    0.0
                };

                // Velocity-sensitive closing low-pass filter for authentic wool-felt warmth.
                let cutoff = (360.0
                    + (1950.0 * self.velocity * self.brightness) * (-1.45 * t_sec).exp()
                    + self.freq * 0.85)
                    .clamp(280.0, 4600.0);
                let warm = self.lp.process(strings + hammer, cutoff, inv_sr);
                warm * attack * tail_fade * self.gain
            }
            InstrumentKind::LydianCelesta => {
                // Shimmering glassy celesta: silky fundamental + soft 2nd & 4th partials + mallet ping.
                let env = 0.60 * (-self.decay_rate * t_sec).exp()
                    + 0.40 * (-self.decay_rate * 0.45 * t_sec).exp();
                let ov_hi = (-self.decay_rate * 3.1 * t_sec).exp();

                self.phase_c = wrap_phase(self.phase_c + self.freq * inv_sr);
                self.phase_l =
                    wrap_phase(self.phase_l + self.freq * (1.0 + self.detune_ratio) * inv_sr);
                self.modal_phase_a = wrap_phase(self.modal_phase_a + self.freq * 2.0 * inv_sr);
                self.modal_phase_b = wrap_phase(self.modal_phase_b + self.freq * 4.004 * inv_sr);

                let core = 0.56 * (self.phase_c * TAU).sin()
                    + 0.26 * (self.phase_l * TAU).sin()
                    + 0.16 * ov_hi * (self.modal_phase_a * TAU).sin()
                    + 0.08 * ov_hi * (self.modal_phase_b * TAU).sin();

                let mallet = if t_sec < 0.018 {
                    let m_env = (-420.0 * t_sec).exp();
                    let ping = self
                        .hammer_lp
                        .process(rng.next_bipolar(), 1900.0, inv_sr);
                    ping * m_env * 0.20
                } else {
                    0.0
                };

                let cutoff = (1200.0 + 3600.0 * (-2.0 * t_sec).exp()).clamp(900.0, 5600.0);
                let filtered = self.lp.process(core * env + mallet, cutoff, inv_sr);
                filtered * attack * tail_fade * self.gain
            }
            InstrumentKind::BasaltBell => {
                // Haunting tubular basalt chime/bell: warm fundamental + hollow tubular modes.
                let env = 0.48 * (-self.decay_rate * 1.4 * t_sec).exp()
                    + 0.52 * (-self.decay_rate * 0.36 * t_sec).exp();
                let mode2_env = (-self.decay_rate * 1.15 * t_sec).exp();
                let mode3_env = (-self.decay_rate * 2.10 * t_sec).exp();
                let mode4_env = (-self.decay_rate * 3.40 * t_sec).exp();

                self.phase_c = wrap_phase(self.phase_c + self.freq * inv_sr);
                self.phase_l =
                    wrap_phase(self.phase_l + self.freq * (1.0 - self.detune_ratio) * inv_sr);
                self.phase_r = wrap_phase(self.phase_r + self.freq * 2.0 * inv_sr);
                self.modal_phase_a = wrap_phase(self.modal_phase_a + self.freq * 2.756 * inv_sr);
                self.modal_phase_b = wrap_phase(self.modal_phase_b + self.freq * 4.07 * inv_sr);

                let bell = 0.54 * (self.phase_c * TAU).sin()
                    + 0.22 * (self.phase_l * TAU).sin()
                    + 0.19 * mode2_env * (self.phase_r * TAU).sin()
                    + 0.13 * mode3_env * (self.modal_phase_a * TAU).sin()
                    + 0.06 * mode4_env * (self.modal_phase_b * TAU).sin();

                let mallet = if t_sec < 0.030 {
                    let m_env = (-240.0 * t_sec).exp();
                    let tap = self.hammer_lp.process(rng.next_bipolar(), 420.0, inv_sr);
                    tap * m_env * 0.32
                } else {
                    0.0
                };

                let cutoff = (480.0 + 1300.0 * (-1.2 * t_sec).exp()).clamp(360.0, 2200.0);
                let filtered = self.lp.process(bell * env + mallet, cutoff, inv_sr);
                filtered * attack * tail_fade * self.gain
            }
        };

        self.age += 1;
        if self.age >= self.duration {
            self.active = false;
        }
        (out * self.pan_l, out * self.pan_r)
    }
}

// ============================================================================
// Lush Acoustic Pads: Warm Bowed Strings + Cello, Vowel Formant Choir, Umbra Cello
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PadMode {
    OverworldStrings,
    AetheriumChoir,
    UmbraCello,
}

/// Continuous expressive ensemble pad synchronized with the dimension's chord progression.
#[derive(Debug, Clone, Copy)]
struct DimPad {
    mode: PadMode,
    phases_l: [f32; 4],
    phases_r: [f32; 4],
    bass_phase_l: f32,
    bass_phase_r: f32,
    current_freqs: [f32; 4],
    target_freqs: [f32; 4],
    breath_phase: f32,
    vibrato_phase: f32,
    morph_phase: f32,
    lp_l: OnePoleLp,
    lp_r: OnePoleLp,
    // Dual stereo vowel formant resonators ("oo" <-> "ah") for Aetherium Choir
    formant1_l: SvfFilter,
    formant1_r: SvfFilter,
    formant2_l: SvfFilter,
    formant2_r: SvfFilter,
    air_pink: PinkNoise,
}

impl DimPad {
    fn new(mode: PadMode, initial_freqs: [f32; 4]) -> Self {
        Self {
            mode,
            phases_l: [0.0, 0.17, 0.39, 0.61],
            phases_r: [0.08, 0.24, 0.52, 0.77],
            bass_phase_l: 0.11,
            bass_phase_r: 0.43,
            current_freqs: initial_freqs,
            target_freqs: initial_freqs,
            breath_phase: 0.12,
            vibrato_phase: 0.0,
            morph_phase: 0.0,
            lp_l: OnePoleLp::default(),
            lp_r: OnePoleLp::default(),
            formant1_l: SvfFilter::default(),
            formant1_r: SvfFilter::default(),
            formant2_l: SvfFilter::default(),
            formant2_r: SvfFilter::default(),
            air_pink: PinkNoise::default(),
        }
    }

    #[inline]
    fn set_target_chord(&mut self, freqs: [f32; 4]) {
        self.target_freqs = freqs;
    }

    #[inline]
    fn step(
        &mut self,
        day_phase: f32,
        rng: &mut XorShift64,
        sample_rate: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let glide = (1.35 * inv_sr).min(1.0);
        for i in 0..4 {
            self.current_freqs[i] += (self.target_freqs[i] - self.current_freqs[i]) * glide;
        }

        match self.mode {
            PadMode::OverworldStrings => {
                // Warm bowed string ensemble + expressive cello bass swell!
                self.breath_phase = wrap_phase(self.breath_phase + 0.085 * inv_sr);
                self.vibrato_phase = wrap_phase(self.vibrato_phase + 5.05 * inv_sr);
                self.morph_phase = wrap_phase(self.morph_phase + 0.055 * inv_sr);

                let breath = 0.68 + 0.32 * (self.breath_phase * TAU).sin();
                let cello_swell = 0.55 + 0.45 * (self.morph_phase * TAU).sin();
                let vib_base = (self.vibrato_phase * TAU).sin() * 0.0020;

                let mut sum_l = 0.0f32;
                let mut sum_r = 0.0f32;
                for i in 0..4 {
                    let f = self.current_freqs[i];
                    let vib = vib_base * if i % 2 == 0 { 1.0 } else { -0.8 };
                    let spread = 0.32 * if i % 2 == 0 { 1.0 } else { -1.0 };
                    self.phases_l[i] =
                        wrap_phase(self.phases_l[i] + (f * (1.0 + vib) + spread) * inv_sr);
                    self.phases_r[i] =
                        wrap_phase(self.phases_r[i] + (f * (1.0 - vib) - spread) * inv_sr);

                    let w = [0.30, 0.24, 0.22, 0.20][i];
                    let pl = self.phases_l[i] * TAU;
                    let pr = self.phases_r[i] * TAU;
                    // Soft bowed string harmonic warmth (1st + 2nd + 3rd + faint 4th)
                    let sl = pl.sin()
                        + 0.32 * (2.0 * pl).sin()
                        + 0.13 * (3.0 * pl).sin()
                        + 0.04 * (4.0 * pl).sin();
                    let sr_v = pr.sin()
                        + 0.32 * (2.0 * pr).sin()
                        + 0.13 * (3.0 * pr).sin()
                        + 0.04 * (4.0 * pr).sin();
                    sum_l += sl * w;
                    sum_r += sr_v * w;
                }

                // Warm low cello swell an octave below root (floored at 65 Hz for clarity).
                let cello_f = (self.current_freqs[0] * 0.5).max(65.41);
                self.bass_phase_l = wrap_phase(self.bass_phase_l + (cello_f + 0.14) * inv_sr);
                self.bass_phase_r = wrap_phase(self.bass_phase_r + (cello_f - 0.14) * inv_sr);
                let cl = (self.bass_phase_l * TAU).sin()
                    + 0.36 * (self.bass_phase_l * 2.0 * TAU).sin()
                    + 0.14 * (self.bass_phase_l * 3.0 * TAU).sin();
                let cr = (self.bass_phase_r * TAU).sin()
                    + 0.36 * (self.bass_phase_r * 2.0 * TAU).sin()
                    + 0.14 * (self.bass_phase_r * 3.0 * TAU).sin();

                let raw_l = sum_l * breath + cl * 0.28 * cello_swell;
                let raw_r = sum_r * breath + cr * 0.28 * cello_swell;
                let cutoff = 420.0 + 360.0 * day_phase;
                (
                    self.lp_l.process(raw_l, cutoff, inv_sr),
                    self.lp_r.process(raw_r, cutoff, inv_sr),
                )
            }
            PadMode::AetheriumChoir => {
                // Ethereal celestial vowel-formant choir ("oo" <-> "ah") + airy fifth halo!
                self.breath_phase = wrap_phase(self.breath_phase + 0.11 * inv_sr);
                self.vibrato_phase = wrap_phase(self.vibrato_phase + 4.8 * inv_sr);
                self.morph_phase = wrap_phase(self.morph_phase + 0.068 * inv_sr);

                let breath = 0.72 + 0.28 * (self.breath_phase * TAU).sin();
                let vowel = 0.5 + 0.5 * (self.morph_phase * TAU).sin(); // 0="oo", 1="ah"
                let vib = (self.vibrato_phase * TAU).sin() * 0.0024;

                let mut voice_l = 0.0f32;
                let mut voice_r = 0.0f32;
                let mut halo_l = 0.0f32;
                let mut halo_r = 0.0f32;
                for i in 0..4 {
                    let f = self.current_freqs[i];
                    let spread = 0.42 * if i % 2 == 0 { 1.0 } else { -1.0 };
                    self.phases_l[i] =
                        wrap_phase(self.phases_l[i] + (f * (1.0 + vib) + spread) * inv_sr);
                    self.phases_r[i] =
                        wrap_phase(self.phases_r[i] + (f * (1.0 - vib) - spread) * inv_sr);
                    let w = [0.28, 0.26, 0.24, 0.22][i];
                    let pl = self.phases_l[i] * TAU;
                    let pr = self.phases_r[i] * TAU;
                    // Harmonic-rich glottal-like source for formant sculpting
                    let gl = pl.sin()
                        + 0.52 * (2.0 * pl).sin()
                        + 0.34 * (3.0 * pl).sin()
                        + 0.20 * (4.0 * pl).sin()
                        + 0.10 * (5.0 * pl).sin();
                    let gr = pr.sin()
                        + 0.52 * (2.0 * pr).sin()
                        + 0.34 * (3.0 * pr).sin()
                        + 0.20 * (4.0 * pr).sin()
                        + 0.10 * (5.0 * pr).sin();
                    voice_l += gl * w;
                    voice_r += gr * w;
                    halo_l += (pl.sin() + 0.22 * (2.0 * pl).sin()) * w;
                    halo_r += (pr.sin() + 0.22 * (2.0 * pr).sin()) * w;
                }

                // Delicate choral air breath whisper
                let air = self.air_pink.process(rng.next_bipolar()) * 0.055;
                let src_l = voice_l + air;
                let src_r = voice_r - air;

                // Morph vowel formants smoothly between "oo" (330/820 Hz) and "ah" (680/1180 Hz).
                let f1_hz = 330.0 + 350.0 * vowel;
                let f2_hz = 820.0 + 360.0 * vowel;
                let (_, bp1_l, _) = self.formant1_l.process(src_l, f1_hz, 2.8, sample_rate);
                let (_, bp1_r, _) = self.formant1_r.process(src_r, f1_hz * 1.015, 2.8, sample_rate);
                let (_, bp2_l, _) = self.formant2_l.process(src_l, f2_hz, 3.2, sample_rate);
                let (_, bp2_r, _) = self.formant2_r.process(src_r, f2_hz * 0.985, 3.2, sample_rate);

                let choir_l = (bp1_l * 0.65 + bp2_l * 0.42) * 1.15 + halo_l * 0.34;
                let choir_r = (bp1_r * 0.65 + bp2_r * 0.42) * 1.15 + halo_r * 0.34;
                (
                    self.lp_l.process(choir_l * breath, 2200.0, inv_sr),
                    self.lp_r.process(choir_r * breath, 2200.0, inv_sr),
                )
            }
            PadMode::UmbraCello => {
                // Deep resonant bowed cello chord + warm subterranean sub-drone!
                self.breath_phase = wrap_phase(self.breath_phase + 0.055 * inv_sr);
                self.vibrato_phase = wrap_phase(self.vibrato_phase + 4.2 * inv_sr);
                self.morph_phase = wrap_phase(self.morph_phase + 0.038 * inv_sr);

                let breath = 0.70 + 0.30 * (self.breath_phase * TAU).sin();
                let bow_press = 0.5 + 0.5 * (self.morph_phase * TAU).sin();
                let vib = (self.vibrato_phase * TAU).sin() * 0.0016;

                let mut sum_l = 0.0f32;
                let mut sum_r = 0.0f32;
                for i in 0..4 {
                    let f = self.current_freqs[i];
                    let spread = 0.18 * if i % 2 == 0 { 1.0 } else { -1.0 };
                    self.phases_l[i] =
                        wrap_phase(self.phases_l[i] + (f * (1.0 + vib) + spread) * inv_sr);
                    self.phases_r[i] =
                        wrap_phase(self.phases_r[i] + (f * (1.0 - vib) - spread) * inv_sr);
                    let w = [0.34, 0.24, 0.22, 0.18][i];
                    let pl = self.phases_l[i] * TAU;
                    let pr = self.phases_r[i] * TAU;
                    let h2 = 0.26 + 0.16 * bow_press;
                    let h3 = 0.10 + 0.08 * bow_press;
                    sum_l += (pl.sin() + h2 * (2.0 * pl).sin() + h3 * (3.0 * pl).sin()) * w;
                    sum_r += (pr.sin() + h2 * (2.0 * pr).sin() + h3 * (3.0 * pr).sin()) * w;
                }

                // Deep foundation sub-drone (warm octave pedal >= 49 Hz)
                let sub_f = (self.current_freqs[0] * 0.5).max(49.0);
                self.bass_phase_l = wrap_phase(self.bass_phase_l + sub_f * inv_sr);
                self.bass_phase_r = wrap_phase(self.bass_phase_r + (sub_f + 0.08) * inv_sr);
                let sub_l = (self.bass_phase_l * TAU).sin() * 0.36;
                let sub_r = (self.bass_phase_r * TAU).sin() * 0.36;

                let cutoff = 185.0 + 115.0 * bow_press;
                (
                    self.lp_l.process(sum_l * breath, cutoff, inv_sr) + sub_l * breath,
                    self.lp_r.process(sum_r * breath, cutoff, inv_sr) + sub_r * breath,
                )
            }
        }
    }
}

// ============================================================================
// Composed Musical Progressions, Stepwise Motifs & Breathing Rests
// ============================================================================

/// A chord with synchronized 4-voice pad voicing and 6-note harp/arpeggio chord tones.
#[derive(Debug, Clone, Copy)]
struct ChordVoicing {
    pad: [f32; 4],
    harp: [f32; 6],
    /// Left-hand piano bass + color tone for warm rolled voicings.
    piano_lh: [f32; 3],
}

/// Composed stepwise melodic motif (4–8 notes anchored to a diatonic scale, zero wild jumps).
#[derive(Debug, Clone, Copy)]
struct MelodicMotif {
    len: usize,
    /// Indices into the dimension's melodic scale.
    degrees: [usize; 8],
    /// Expressive rhythmic durations in seconds (before rubato & tempo scaling).
    durations: [f32; 8],
    /// Relative velocity contour (`0.55..1.0`) for natural phrasing & lyricism.
    velocities: [f32; 8],
}

// Note frequencies (equal temperament A4 = 440 Hz)
const F2: f32 = 87.31;
const G2: f32 = 98.00;
const A2: f32 = 110.00;
const B2: f32 = 123.47;
const C3: f32 = 130.81;
const D3: f32 = 146.83;
const E3: f32 = 164.81;
const F3: f32 = 174.61;
const G3: f32 = 196.00;
const A3: f32 = 220.00;
const BB3: f32 = 233.08;
const B3: f32 = 246.94;
const C4: f32 = 261.63;
const D4: f32 = 293.66;
const E4: f32 = 329.63;
const F4: f32 = 349.23;
const G4: f32 = 392.00;
const A4: f32 = 440.00;
const B4: f32 = 493.88;
const C5: f32 = 523.25;
const D5: f32 = 587.33;
const E5: f32 = 659.25;
const F5: f32 = 698.46;
const G5: f32 = 783.99;
const A5: f32 = 880.00;
const B5: f32 = 987.77;
const D2: f32 = 73.42;
const C2: f32 = 65.41;
const E2: f32 = 82.41;
const BB1: f32 = 58.27;
const A1: f32 = 55.00;

// Overworld Day/Night pastoral progressions:
// Prog A: Cmaj9 -> Am9 -> Fmaj9 -> G6/9
// Prog B: Fmaj7 -> Em7 -> Dm9 -> Cmaj9
const OVERWORLD_PROGRESSIONS: [[ChordVoicing; 4]; 2] = [
    [
        // Cmaj9
        ChordVoicing {
            pad: [C3, G3, B3, E4],
            harp: [C3, G3, D4, E4, G4, B4],
            piano_lh: [C3, G3, D4],
        },
        // Am9
        ChordVoicing {
            pad: [A2, E3, B3, C4],
            harp: [A2, E3, B3, C4, E4, G4],
            piano_lh: [A2, E3, B3],
        },
        // Fmaj9
        ChordVoicing {
            pad: [F2, C3, G3, A3],
            harp: [F3, C4, E4, G4, A4, C5],
            piano_lh: [F3, C4, G4],
        },
        // G6/9
        ChordVoicing {
            pad: [G2, D3, E3, A3],
            harp: [G3, D4, E4, A4, B4, D5],
            piano_lh: [G2, D3, A3],
        },
    ],
    [
        // Fmaj7
        ChordVoicing {
            pad: [F2, C3, E3, A3],
            harp: [F3, C4, E4, A4, C5, E5],
            piano_lh: [F3, C4, E4],
        },
        // Em7
        ChordVoicing {
            pad: [E2, B2, D3, G3],
            harp: [E3, B3, D4, G4, B4, D5],
            piano_lh: [E3, B3, D4],
        },
        // Dm9
        ChordVoicing {
            pad: [D2, A2, C3, E3],
            harp: [D3, A3, C4, E4, F4, A4],
            piano_lh: [D3, A3, E4],
        },
        // Cmaj9
        ChordVoicing {
            pad: [C3, G3, B3, E4],
            harp: [C3, G3, D4, E4, G4, B4],
            piano_lh: [C3, G3, B3],
        },
    ],
];

// C major pastoral scale (C4..G5) for lyrical stepwise melodies
const OVERWORLD_MELODY_SCALE: [f32; 12] = [C4, D4, E4, F4, G4, A4, B4, C5, D5, E5, F5, G5];

// Composed stepwise 4–8 note Ghibli / C418 motifs (adjacent steps & gentle thirds)
const OVERWORLD_MOTIFS: [MelodicMotif; 6] = [
    // 0: Nostalgic pastoral sigh (E4-G4-A4-G4-E4-D4)
    MelodicMotif {
        len: 6,
        degrees: [2, 4, 5, 4, 2, 1, 0, 0],
        durations: [0.68, 0.44, 0.88, 0.48, 0.62, 1.25, 0.0, 0.0],
        velocities: [0.76, 0.84, 0.94, 0.80, 0.72, 0.64, 0.0, 0.0],
    },
    // 1: Sunlit meadow answer (G4-A4-B4-C5-A4-G4-E4)
    MelodicMotif {
        len: 7,
        degrees: [4, 5, 6, 7, 5, 4, 2, 0],
        durations: [0.56, 0.44, 0.48, 0.92, 0.52, 0.58, 1.20, 0.0],
        velocities: [0.72, 0.80, 0.88, 0.96, 0.82, 0.74, 0.66, 0.0],
    },
    // 2: Tender birch-forest descent (C5-B4-A4-G4-E4-D4-C4)
    MelodicMotif {
        len: 7,
        degrees: [7, 6, 5, 4, 2, 1, 0, 0],
        durations: [0.78, 0.46, 0.54, 0.72, 0.50, 0.56, 1.30, 0.0],
        velocities: [0.88, 0.82, 0.78, 0.84, 0.74, 0.68, 0.62, 0.0],
    },
    // 3: Gentle wistful question (D4-E4-G4-A4-G4)
    MelodicMotif {
        len: 5,
        degrees: [1, 2, 4, 5, 4, 0, 0, 0],
        durations: [0.62, 0.52, 0.72, 0.88, 1.25, 0.0, 0.0, 0.0],
        velocities: [0.70, 0.78, 0.86, 0.92, 0.72, 0.0, 0.0, 0.0],
    },
    // 4: Floating sunlit climb (E4-G4-A4-C5-D5-C5-A4-G4)
    MelodicMotif {
        len: 8,
        degrees: [2, 4, 5, 7, 8, 7, 5, 4],
        durations: [0.54, 0.46, 0.52, 0.76, 0.66, 0.48, 0.58, 1.22],
        velocities: [0.72, 0.78, 0.84, 0.92, 0.96, 0.84, 0.76, 0.66],
    },
    // 5: Hushed lullaby reflection (A4-G4-E4-D4-C4)
    MelodicMotif {
        len: 5,
        degrees: [5, 4, 2, 1, 0, 0, 0, 0],
        durations: [0.82, 0.64, 0.72, 0.68, 1.35, 0.0, 0.0, 0.0],
        velocities: [0.74, 0.70, 0.66, 0.62, 0.58, 0.0, 0.0, 0.0],
    },
];

// Aetherium floating sky progressions (F Lydian shimmer)
const AETHERIUM_PROGRESSIONS: [[ChordVoicing; 4]; 2] = [
    [
        // Fmaj7#11
        ChordVoicing {
            pad: [F3, C4, G4, B4],
            harp: [F3, C4, E4, A4, B4, E5],
            piano_lh: [F3, C4, B4],
        },
        // G6/F
        ChordVoicing {
            pad: [F3, D4, G4, B4],
            harp: [G3, D4, G4, B4, D5, E5],
            piano_lh: [G3, D4, B4],
        },
        // Am9
        ChordVoicing {
            pad: [A3, E4, B4, C5],
            harp: [A3, E4, G4, B4, C5, E5],
            piano_lh: [A3, E4, B4],
        },
        // Em7
        ChordVoicing {
            pad: [E3, B3, D4, G4],
            harp: [E3, B3, D4, G4, B4, D5],
            piano_lh: [E3, B3, G4],
        },
    ],
    [
        // Cmaj9
        ChordVoicing {
            pad: [C4, G4, B4, D5],
            harp: [C4, G4, B4, D5, E5, G5],
            piano_lh: [C4, G4, D5],
        },
        // G6/9
        ChordVoicing {
            pad: [G3, D4, E4, B4],
            harp: [G3, D4, E4, A4, B4, D5],
            piano_lh: [G3, D4, A4],
        },
        // Fmaj9#11
        ChordVoicing {
            pad: [F3, C4, E4, B4],
            harp: [F3, C4, G4, A4, B4, E5],
            piano_lh: [F3, C4, G4],
        },
        // Am11
        ChordVoicing {
            pad: [A3, D4, E4, B4],
            harp: [A3, D4, E4, G4, B4, E5],
            piano_lh: [A3, E4, D5],
        },
    ],
];

// F Lydian shimmering celesta scale (F4..B5)
const AETHERIUM_SCALE: [f32; 11] = [F4, G4, A4, B4, C5, D5, E5, F5, G5, A5, B5];

const AETHERIUM_MOTIFS: [MelodicMotif; 4] = [
    // Shimmering Lydian rise & float
    MelodicMotif {
        len: 6,
        degrees: [2, 3, 4, 6, 4, 3, 0, 0],
        durations: [0.48, 0.42, 0.62, 0.78, 0.48, 1.05, 0.0, 0.0],
        velocities: [0.76, 0.84, 0.90, 0.94, 0.78, 0.68, 0.0, 0.0],
    },
    // Sky-isle cascade
    MelodicMotif {
        len: 7,
        degrees: [8, 6, 5, 4, 3, 2, 0, 0],
        durations: [0.54, 0.38, 0.40, 0.56, 0.44, 0.50, 1.10, 0.0],
        velocities: [0.88, 0.82, 0.78, 0.84, 0.76, 0.70, 0.64, 0.0],
    },
    // Ethereal starlight arc
    MelodicMotif {
        len: 5,
        degrees: [4, 5, 6, 8, 6, 0, 0, 0],
        durations: [0.52, 0.44, 0.56, 0.86, 1.12, 0.0, 0.0, 0.0],
        velocities: [0.74, 0.82, 0.88, 0.94, 0.72, 0.0, 0.0, 0.0],
    },
    // Delicate wind-chime reply
    MelodicMotif {
        len: 6,
        degrees: [3, 4, 6, 5, 4, 2, 0, 0],
        durations: [0.46, 0.42, 0.74, 0.44, 0.52, 1.08, 0.0, 0.0],
        velocities: [0.78, 0.84, 0.90, 0.80, 0.74, 0.66, 0.0, 0.0],
    },
];

// Umbra solemn subterranean progressions (D Aeolian / shadow fifths)
const UMBRA_PROGRESSIONS: [[ChordVoicing; 4]; 2] = [
    [
        // Dm9 (open hollow shadow)
        ChordVoicing {
            pad: [D2, A2, E3, F3],
            harp: [D3, A3, D4, E4, F4, A4],
            piano_lh: [D2, A2, F3],
        },
        // Bbmaj7#11
        ChordVoicing {
            pad: [BB1, F2, A2, D3],
            harp: [D3, F3, A3, C4, D4, E4],
            piano_lh: [BB1, F2, D3],
        },
        // Cadd9
        ChordVoicing {
            pad: [C2, G2, D3, E3],
            harp: [C3, G3, D4, E4, G4, A4],
            piano_lh: [C2, G2, D3],
        },
        // A7sus4
        ChordVoicing {
            pad: [A1, E2, A2, D3],
            harp: [A2, E3, A3, D4, E4, G4],
            piano_lh: [A1, E2, D3],
        },
    ],
    [
        // Dm(add9)
        ChordVoicing {
            pad: [D2, A2, D3, E3],
            harp: [D3, A3, E4, F4, A4, D5],
            piano_lh: [D2, A2, E3],
        },
        // C/D pedal shadow
        ChordVoicing {
            pad: [D2, G2, C3, E3],
            harp: [C3, G3, C4, D4, E4, G4],
            piano_lh: [D2, G2, C3],
        },
        // Bb6/9
        ChordVoicing {
            pad: [BB1, F2, G2, D3],
            harp: [D3, F3, G3, C4, D4, F4],
            piano_lh: [BB1, F2, G2],
        },
        // A5 dark resolve
        ChordVoicing {
            pad: [A1, E2, A2, C3],
            harp: [A2, E3, A3, C4, E4, A4],
            piano_lh: [A1, E2, C3],
        },
    ],
];

// D Aeolian basalt-bell scale (A3..A5)
const UMBRA_BELL_SCALE: [f32; 8] = [A3, BB3, C4, D4, E4, F4, G4, A4];

const UMBRA_MOTIFS: [MelodicMotif; 4] = [
    // Solemn basalt descent (D4-E4-F4-E4-D4)
    MelodicMotif {
        len: 5,
        degrees: [3, 4, 5, 4, 3, 0, 0, 0],
        durations: [1.15, 0.85, 1.35, 0.92, 1.80, 0.0, 0.0, 0.0],
        velocities: [0.80, 0.76, 0.88, 0.72, 0.66, 0.0, 0.0, 0.0],
    },
    // Deep shrine fifth call (A4-F4-E4-D4)
    MelodicMotif {
        len: 4,
        degrees: [7, 5, 4, 3, 0, 0, 0, 0],
        durations: [1.30, 1.05, 0.95, 1.90, 0.0, 0.0, 0.0, 0.0],
        velocities: [0.86, 0.78, 0.72, 0.66, 0.0, 0.0, 0.0, 0.0],
    },
    // Shadow sigh (D4-C4-Bb3-A3)
    MelodicMotif {
        len: 4,
        degrees: [3, 2, 1, 0, 0, 0, 0, 0],
        durations: [1.10, 0.92, 1.15, 1.95, 0.0, 0.0, 0.0, 0.0],
        velocities: [0.82, 0.76, 0.80, 0.64, 0.0, 0.0, 0.0, 0.0],
    },
    // Cavern echo question (A3-D4-E4-C4-D4)
    MelodicMotif {
        len: 5,
        degrees: [0, 3, 4, 2, 3, 0, 0, 0],
        durations: [1.18, 0.98, 1.22, 0.90, 1.85, 0.0, 0.0, 0.0],
        velocities: [0.74, 0.84, 0.88, 0.72, 0.68, 0.0, 0.0, 0.0],
    },
];

/// Per-dimension musical phrase & chord sequencer with peaceful natural breathing rests.
#[derive(Debug, Clone, Copy)]
struct PhraseState {
    progression_idx: usize,
    chord_idx: usize,
    chord_timer: f32,
    motif_idx: usize,
    note_in_motif: usize,
    in_rest: bool,
    note_timer: f32,
    arp_timer: f32,
    arp_step: usize,
    arp_remaining: usize,
    pending_roll_freq: f32,
    pending_roll_vel: f32,
    pending_roll_timer: f32,
}

impl PhraseState {
    fn new(initial_note_delay: f32, initial_arp_delay: f32, chord_period: f32) -> Self {
        Self {
            progression_idx: 0,
            chord_idx: 0,
            chord_timer: chord_period,
            motif_idx: 0,
            note_in_motif: 0,
            in_rest: false,
            note_timer: initial_note_delay,
            arp_timer: initial_arp_delay,
            arp_step: 0,
            arp_remaining: 5,
            pending_roll_freq: 0.0,
            pending_roll_vel: 0.0,
            pending_roll_timer: 0.0,
        }
    }
}

/// Dedicated lush concert-hall stereo reverb + subtle stereo chorus for the Music Bus.
/// All delay lines are pre-allocated ONCE during [`SynthState::new`]; ZERO allocations in real time.
struct MusicHallFx {
    chorus_l: Box<[f32]>,
    chorus_r: Box<[f32]>,
    chorus_idx: usize,
    chorus_lfo_l: f32,
    chorus_lfo_r: f32,
    predelay_l: Box<[f32]>,
    predelay_r: Box<[f32]>,
    predelay_idx: usize,
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    allpass_l: [AllpassFilter; 2],
    allpass_r: [AllpassFilter; 2],
    wet_lp_l: OnePoleLp,
    wet_lp_r: OnePoleLp,
}

impl MusicHallFx {
    fn new(sample_rate: f32) -> Self {
        let ms = |m: f32| ((m * 0.001 * sample_rate).round() as usize).max(16);
        Self {
            chorus_l: vec![0.0; ms(36.0)].into_boxed_slice(),
            chorus_r: vec![0.0; ms(36.0)].into_boxed_slice(),
            chorus_idx: 0,
            chorus_lfo_l: 0.0,
            chorus_lfo_r: 0.25,
            predelay_l: vec![0.0; ms(18.0)].into_boxed_slice(),
            predelay_r: vec![0.0; ms(19.5)].into_boxed_slice(),
            predelay_idx: 0,
            combs_l: [
                CombFilter::new(ms(46.3)),
                CombFilter::new(ms(53.1)),
                CombFilter::new(ms(60.7)),
                CombFilter::new(ms(68.9)),
            ],
            combs_r: [
                CombFilter::new(ms(48.1)),
                CombFilter::new(ms(55.3)),
                CombFilter::new(ms(62.9)),
                CombFilter::new(ms(71.1)),
            ],
            allpass_l: [AllpassFilter::new(ms(6.7)), AllpassFilter::new(ms(11.3))],
            allpass_r: [AllpassFilter::new(ms(7.3)), AllpassFilter::new(ms(12.1))],
            wet_lp_l: OnePoleLp::default(),
            wet_lp_r: OnePoleLp::default(),
        }
    }

    #[inline]
    fn read_chorus(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
        let len = buf.len();
        let max_d = (len.saturating_sub(3)) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let mut pos = write_idx as f32 - d;
        while pos < 0.0 {
            pos += len as f32;
        }
        let i0 = (pos as usize) % len;
        let i1 = (i0 + 1) % len;
        let frac = pos - pos.floor();
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, sample_rate: f32, inv_sr: f32) -> (f32, f32) {
        // 1. Subtle stereo chorus for warm nostalgic analog-hall ensemble sheen.
        self.chorus_lfo_l = wrap_phase(self.chorus_lfo_l + 0.34 * inv_sr);
        self.chorus_lfo_r = wrap_phase(self.chorus_lfo_r + 0.43 * inv_sr);
        let d_l = (0.017 + 0.0021 * (self.chorus_lfo_l * TAU).sin()) * sample_rate;
        let d_r = (0.019 + 0.0021 * (self.chorus_lfo_r * TAU).sin()) * sample_rate;

        let ch_l = Self::read_chorus(&self.chorus_l, self.chorus_idx, d_l);
        let ch_r = Self::read_chorus(&self.chorus_r, self.chorus_idx, d_r);
        self.chorus_l[self.chorus_idx] = flush_denormal(in_l);
        self.chorus_r[self.chorus_idx] = flush_denormal(in_r);
        self.chorus_idx = (self.chorus_idx + 1) % self.chorus_l.len();

        let dry_l = in_l * 0.86 + ch_l * 0.18;
        let dry_r = in_r * 0.86 + ch_r * 0.18;

        // 2. Pre-delay keeps Felt Piano & Harp attacks crystal clear before blooming into hall tail.
        let pd_idx_l = self.predelay_idx % self.predelay_l.len();
        let pd_idx_r = self.predelay_idx % self.predelay_r.len();
        let pre_l = self.predelay_l[pd_idx_l];
        let pre_r = self.predelay_r[pd_idx_r];
        self.predelay_l[pd_idx_l] = flush_denormal(dry_l * 0.72 + dry_r * 0.28);
        self.predelay_r[pd_idx_r] = flush_denormal(dry_r * 0.72 + dry_l * 0.28);
        self.predelay_idx = self.predelay_idx.wrapping_add(1);

        // 3. Lush Concert-Hall stereo reverb combs + allpass diffusion + warm HF damping.
        let feedback = 0.79;
        let damp = 0.44;
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for c in &mut self.combs_l {
            acc_l += c.process(pre_l * 0.24, feedback, damp);
        }
        for c in &mut self.combs_r {
            acc_r += c.process(pre_r * 0.24, feedback, damp);
        }
        for ap in &mut self.allpass_l {
            acc_l = ap.process(acc_l);
        }
        for ap in &mut self.allpass_r {
            acc_r = ap.process(acc_r);
        }

        let wet_l = self.wet_lp_l.process(acc_l, 2750.0, inv_sr);
        let wet_r = self.wet_lp_r.process(acc_r, 2750.0, inv_sr);

        (dry_l + wet_l * 0.36, dry_r + wet_r * 0.36)
    }
}

/// Expressive composed music engine across all three dimensions with Felt Piano,
/// Karplus-Strong Plucked Acoustic Harp/Guitar, Vowel-Formant Choir, Bowed Strings/Cello,
/// composed stepwise motifs, rubato phrasing, and peaceful breathing rests.
struct MusicEngine {
    overworld_pad: DimPad,
    aetherium_pad: DimPad,
    umbra_pad: DimPad,
    notes: [MusicNote; MAX_MUSIC_NOTES],
    plucked: [PluckedString; MAX_PLUCKED_STRINGS],
    phrases: [PhraseState; 3],
    hall_fx: MusicHallFx,
}

impl MusicEngine {
    fn new(sample_rate: f32) -> Self {
        Self {
            overworld_pad: DimPad::new(
                PadMode::OverworldStrings,
                OVERWORLD_PROGRESSIONS[0][0].pad,
            ),
            aetherium_pad: DimPad::new(
                PadMode::AetheriumChoir,
                AETHERIUM_PROGRESSIONS[0][0].pad,
            ),
            umbra_pad: DimPad::new(PadMode::UmbraCello, UMBRA_PROGRESSIONS[0][0].pad),
            notes: [MusicNote::default(); MAX_MUSIC_NOTES],
            plucked: [PluckedString::default(); MAX_PLUCKED_STRINGS],
            // Start opening phrases promptly (~0.02–0.05s) so entering a dimension immediately
            // blooms with music, followed by peaceful 5–10s natural breathing rests after each phrase.
            phrases: [
                PhraseState::new(0.025, 0.08, 8.8),  // Overworld
                PhraseState::new(0.035, 0.02, 7.6),  // Aetherium
                PhraseState::new(0.040, 0.30, 11.2), // Umbra
            ],
            hall_fx: MusicHallFx::new(sample_rate),
        }
    }

    fn spawn_note(&mut self, note: MusicNote) {
        if let Some(slot) = self.notes.iter_mut().find(|n| !n.active) {
            *slot = note;
            return;
        }
        if let Some(oldest) = self.notes.iter_mut().max_by_key(|n| n.age) {
            *oldest = note;
        }
    }

    fn spawn_pluck(&mut self, params: PluckParams, sample_rate: f32, rng: &mut XorShift64) {
        if let Some(slot) = self.plucked.iter_mut().find(|p| !p.is_active()) {
            slot.pluck(params, sample_rate, rng);
            return;
        }
        if let Some(oldest) = self.plucked.iter_mut().max_by_key(|p| p.age) {
            oldest.pluck(params, sample_rate, rng);
        }
    }

    fn step(
        &mut self,
        dim_weights: [f32; 3],
        time_of_day: f32,
        rng: &mut XorShift64,
        sample_rate: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        // Smooth daylight factor: 0.0 at night, peaking 1.0 at noon.
        let day_phase = ((time_of_day - 6.0) / 12.0 * PI).sin().clamp(0.0, 1.0);
        let is_night = day_phase < 0.26;

        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;

        // --------------------------------------------------------------------
        // 1. Overworld: Warm Felt Piano + Karplus-Strong Harp + Bowed Strings & Cello Swell
        // --------------------------------------------------------------------
        let w_ow = dim_weights[DimensionId::Overworld.index()];
        if w_ow > 0.001 {
            let (pl, pr) = self.overworld_pad.step(day_phase, rng, sample_rate, inv_sr);
            let pad_gain = if is_night { 0.14 } else { 0.19 };
            out_l += pl * pad_gain * w_ow;
            out_r += pr * pad_gain * w_ow;

            // Advance synchronized harmonic progression.
            let ow_period = if is_night { 10.5 } else { 8.6 };
            self.phrases[0].chord_timer -= inv_sr;
            if self.phrases[0].chord_timer <= 0.0 {
                self.phrases[0].chord_timer = ow_period;
                self.phrases[0].chord_idx += 1;
                if self.phrases[0].chord_idx >= 4 {
                    self.phrases[0].chord_idx = 0;
                    self.phrases[0].progression_idx =
                        (self.phrases[0].progression_idx + 1) % OVERWORLD_PROGRESSIONS.len();
                }
                let chord = OVERWORLD_PROGRESSIONS[self.phrases[0].progression_idx]
                    [self.phrases[0].chord_idx];
                self.overworld_pad.set_target_chord(chord.pad);

                // Trigger gentle harp arpeggio bloom on new daytime chords when not resting silently.
                if !is_night && (!self.phrases[0].in_rest || rng.next_f32() < 0.35) {
                    self.phrases[0].arp_step = 0;
                    self.phrases[0].arp_remaining = 4 + (rng.next_u64() as usize % 3);
                    self.phrases[0].arp_timer = 0.06;
                }
            }

            // Finish any pending rolled left-hand piano voicing note.
            if self.phrases[0].pending_roll_freq > 1.0 {
                self.phrases[0].pending_roll_timer -= inv_sr;
                if self.phrases[0].pending_roll_timer <= 0.0 {
                    let freq = self.phrases[0].pending_roll_freq;
                    let vel = self.phrases[0].pending_roll_vel;
                    self.phrases[0].pending_roll_freq = 0.0;
                    let brightness = if is_night {
                        0.36
                    } else {
                        0.50 + 0.25 * day_phase
                    };
                    let note = MusicNote::new_felt_piano(
                        DimensionId::Overworld,
                        freq,
                        vel,
                        brightness,
                        if is_night { 4.2 } else { 3.5 },
                        rng.range(-0.08, 0.08),
                        sample_rate,
                    );
                    self.spawn_note(note);
                }
            }

            // Karplus-Strong Plucked Acoustic Harp gentle chord arpeggio (Daytime pastoral shimmer)
            if self.phrases[0].arp_remaining > 0 {
                self.phrases[0].arp_timer -= inv_sr;
                if self.phrases[0].arp_timer <= 0.0 {
                    let chord = OVERWORLD_PROGRESSIONS[self.phrases[0].progression_idx]
                        [self.phrases[0].chord_idx];
                    let idx = self.phrases[0].arp_step % chord.harp.len();
                    let freq = chord.harp[idx];
                    let step_f = idx as f32 / (chord.harp.len() - 1) as f32;
                    let vel = if is_night {
                        rng.range(0.32, 0.44)
                    } else {
                        (0.56 + 0.20 * (step_f * PI).sin()) * rng.range(0.90, 1.08)
                    };
                    self.spawn_pluck(
                        PluckParams {
                            dimension: DimensionId::Overworld,
                            freq_hz: freq,
                            velocity: vel,
                            brightness: if is_night { 0.34 } else { 0.56 + 0.18 * day_phase },
                            damping: if is_night { 0.40 } else { 0.27 },
                            decay_secs: 2.8,
                            pan: -0.35 + 0.70 * step_f + rng.range(-0.06, 0.06),
                            body_freq_hz: 245.0,
                        },
                        sample_rate,
                        rng,
                    );
                    self.phrases[0].arp_step += 1;
                    self.phrases[0].arp_remaining -= 1;
                    // Gentle human rubato spacing between harp plucks
                    self.phrases[0].arp_timer =
                        rng.range(0.24, 0.36) * if is_night { 1.45 } else { 1.0 };
                }
            }

            // Composed stepwise Felt Piano melodic phrases + 5–10s peaceful breathing rests
            self.phrases[0].note_timer -= inv_sr;
            if self.phrases[0].note_timer <= 0.0 {
                if self.phrases[0].in_rest {
                    // Begin a fresh expressive musical phrase!
                    self.phrases[0].in_rest = false;
                    self.phrases[0].note_in_motif = 0;
                    self.phrases[0].motif_idx = if is_night {
                        // Prefer hushed tender lullaby motifs at night
                        [0, 3, 5][(rng.next_u64() as usize) % 3]
                    } else {
                        (self.phrases[0].motif_idx + 1 + (rng.next_u64() as usize % 2))
                            % OVERWORLD_MOTIFS.len()
                    };
                }

                let chord = OVERWORLD_PROGRESSIONS[self.phrases[0].progression_idx]
                    [self.phrases[0].chord_idx];
                let motif = OVERWORLD_MOTIFS[self.phrases[0].motif_idx];
                let step_i = self.phrases[0].note_in_motif;

                // Soft rolled left-hand piano chord voicing at phrase onset & mid-phrase breath.
                if step_i == 0 || (step_i == 3 && motif.len >= 6) {
                    let lh_vel = if is_night {
                        rng.range(0.36, 0.48)
                    } else {
                        rng.range(0.48, 0.62)
                    };
                    let brightness = if is_night {
                        0.34
                    } else {
                        0.48 + 0.24 * day_phase
                    };
                    let root_note = MusicNote::new_felt_piano(
                        DimensionId::Overworld,
                        chord.piano_lh[0],
                        lh_vel,
                        brightness,
                        if is_night { 4.5 } else { 3.8 },
                        rng.range(-0.08, 0.08),
                        sample_rate,
                    );
                    self.spawn_note(root_note);
                    // Queue gentle rolled fifth/ninth ~70ms later like real human hands.
                    self.phrases[0].pending_roll_freq = chord.piano_lh[1 + (step_i % 2)];
                    self.phrases[0].pending_roll_vel = lh_vel * 0.84;
                    self.phrases[0].pending_roll_timer = rng.range(0.055, 0.095);
                }

                // Right-hand stepwise melodic note with subtle rubato & dynamic contour.
                let deg = motif.degrees[step_i] % OVERWORLD_MELODY_SCALE.len();
                let mut freq = OVERWORLD_MELODY_SCALE[deg];
                if is_night && freq > 525.0 {
                    // Cozy hushed lullaby register at night
                    freq *= 0.5;
                }
                let vel_base = motif.velocities[step_i] * rng.range(0.92, 1.07);
                let vel = if is_night {
                    (vel_base * 0.66).clamp(0.28, 0.68)
                } else {
                    vel_base.clamp(0.45, 0.96)
                };
                let brightness = if is_night {
                    0.34 + 0.10 * vel
                } else {
                    0.50 + 0.34 * day_phase
                };
                let melody_note = MusicNote::new_felt_piano(
                    DimensionId::Overworld,
                    freq,
                    vel,
                    brightness,
                    if is_night { 3.8 } else { 3.1 },
                    rng.range(-0.06, 0.06),
                    sample_rate,
                );
                self.spawn_note(melody_note);

                self.phrases[0].note_in_motif += 1;
                if self.phrases[0].note_in_motif >= motif.len {
                    // Phrase complete -> enter peaceful 5–10s natural breathing rest!
                    self.phrases[0].in_rest = true;
                    self.phrases[0].note_in_motif = 0;
                    self.phrases[0].note_timer = if is_night {
                        rng.range(6.8, 10.2)
                    } else {
                        rng.range(5.2, 9.6)
                    };
                } else {
                    // Subtle human rubato + gentle ritardando on the penultimate resolving note.
                    let tempo_scale = if is_night { 1.32 } else { 1.0 };
                    let ritard = if self.phrases[0].note_in_motif + 1 == motif.len {
                        1.14
                    } else {
                        1.0
                    };
                    self.phrases[0].note_timer =
                        motif.durations[step_i] * tempo_scale * ritard * rng.range(0.93, 1.08);
                }
            }
        }

        // --------------------------------------------------------------------
        // 2. Aetherium: Celestial Formant Choir + Cascading Karplus-Strong Harp + Lydian Celesta
        // --------------------------------------------------------------------
        let w_ae = dim_weights[DimensionId::Aetherium.index()];
        if w_ae > 0.001 {
            let (pl, pr) = self.aetherium_pad.step(1.0, rng, sample_rate, inv_sr);
            out_l += pl * 0.20 * w_ae;
            out_r += pr * 0.20 * w_ae;

            self.phrases[1].chord_timer -= inv_sr;
            if self.phrases[1].chord_timer <= 0.0 {
                self.phrases[1].chord_timer = 7.6;
                self.phrases[1].chord_idx += 1;
                if self.phrases[1].chord_idx >= 4 {
                    self.phrases[1].chord_idx = 0;
                    self.phrases[1].progression_idx =
                        (self.phrases[1].progression_idx + 1) % AETHERIUM_PROGRESSIONS.len();
                }
                let chord = AETHERIUM_PROGRESSIONS[self.phrases[1].progression_idx]
                    [self.phrases[1].chord_idx];
                self.aetherium_pad.set_target_chord(chord.pad);

                // Cascading Karplus-Strong celestial harp arpeggio on chord bloom!
                self.phrases[1].arp_step = 0;
                self.phrases[1].arp_remaining = 6 + (rng.next_u64() as usize % 3);
                self.phrases[1].arp_timer = 0.05;
            }

            if self.phrases[1].arp_remaining > 0 {
                self.phrases[1].arp_timer -= inv_sr;
                if self.phrases[1].arp_timer <= 0.0 {
                    let chord = AETHERIUM_PROGRESSIONS[self.phrases[1].progression_idx]
                        [self.phrases[1].chord_idx];
                    // Up-and-down harp cascade across chord tones
                    let idx = if self.phrases[1].arp_step < chord.harp.len() {
                        self.phrases[1].arp_step
                    } else {
                        (2 * chord.harp.len() - 2).saturating_sub(self.phrases[1].arp_step)
                            % chord.harp.len()
                    };
                    let freq = chord.harp[idx];
                    let pan_pos = -0.62 + 1.24 * (idx as f32 / (chord.harp.len() - 1) as f32);
                    self.spawn_pluck(
                        PluckParams {
                            dimension: DimensionId::Aetherium,
                            freq_hz: freq,
                            velocity: rng.range(0.58, 0.78),
                            brightness: 0.80,
                            damping: 0.19,
                            decay_secs: 2.9,
                            pan: pan_pos,
                            body_freq_hz: 340.0,
                        },
                        sample_rate,
                        rng,
                    );
                    self.phrases[1].arp_step += 1;
                    self.phrases[1].arp_remaining -= 1;
                    self.phrases[1].arp_timer = rng.range(0.16, 0.25);
                }
            }

            self.phrases[1].note_timer -= inv_sr;
            if self.phrases[1].note_timer <= 0.0 {
                if self.phrases[1].in_rest {
                    self.phrases[1].in_rest = false;
                    self.phrases[1].note_in_motif = 0;
                    self.phrases[1].motif_idx =
                        (self.phrases[1].motif_idx + 1) % AETHERIUM_MOTIFS.len();
                }

                let motif = AETHERIUM_MOTIFS[self.phrases[1].motif_idx];
                let step_i = self.phrases[1].note_in_motif;
                let deg = motif.degrees[step_i] % AETHERIUM_SCALE.len();
                let freq = AETHERIUM_SCALE[deg];
                let vel = (motif.velocities[step_i] * rng.range(0.90, 1.08)).clamp(0.45, 0.95);
                let pan = ((deg as f32 / (AETHERIUM_SCALE.len() - 1) as f32) - 0.5) * 1.1
                    + rng.range(-0.12, 0.12);
                let celesta = MusicNote::new_lydian_celesta(
                    DimensionId::Aetherium,
                    freq,
                    vel,
                    2.8,
                    pan,
                    sample_rate,
                );
                self.spawn_note(celesta);

                self.phrases[1].note_in_motif += 1;
                if self.phrases[1].note_in_motif >= motif.len {
                    self.phrases[1].in_rest = true;
                    self.phrases[1].note_in_motif = 0;
                    self.phrases[1].note_timer = rng.range(5.0, 8.8);
                } else {
                    self.phrases[1].note_timer = motif.durations[step_i] * rng.range(0.93, 1.08);
                }
            }
        }

        // --------------------------------------------------------------------
        // 3. Umbra: Deep Bowed Cello + Sub-Drone + Sparse Tubular Basalt Bells
        // --------------------------------------------------------------------
        let w_um = dim_weights[DimensionId::Umbra.index()];
        if w_um > 0.001 {
            let (pl, pr) = self.umbra_pad.step(0.0, rng, sample_rate, inv_sr);
            out_l += pl * 0.27 * w_um;
            out_r += pr * 0.27 * w_um;

            self.phrases[2].chord_timer -= inv_sr;
            if self.phrases[2].chord_timer <= 0.0 {
                self.phrases[2].chord_timer = 11.2;
                self.phrases[2].chord_idx += 1;
                if self.phrases[2].chord_idx >= 4 {
                    self.phrases[2].chord_idx = 0;
                    self.phrases[2].progression_idx =
                        (self.phrases[2].progression_idx + 1) % UMBRA_PROGRESSIONS.len();
                }
                let chord = UMBRA_PROGRESSIONS[self.phrases[2].progression_idx]
                    [self.phrases[2].chord_idx];
                self.umbra_pad.set_target_chord(chord.pad);

                // Sparse dark low pizzicato string accent on chord change.
                self.phrases[2].arp_step = 0;
                self.phrases[2].arp_remaining = 2;
                self.phrases[2].arp_timer = 0.22;
            }

            if self.phrases[2].arp_remaining > 0 {
                self.phrases[2].arp_timer -= inv_sr;
                if self.phrases[2].arp_timer <= 0.0 {
                    let chord = UMBRA_PROGRESSIONS[self.phrases[2].progression_idx]
                        [self.phrases[2].chord_idx];
                    let idx = self.phrases[2].arp_step % 3;
                    self.spawn_pluck(
                        PluckParams {
                            dimension: DimensionId::Umbra,
                            freq_hz: chord.harp[idx].max(110.0),
                            velocity: rng.range(0.38, 0.50),
                            brightness: 0.25,
                            damping: 0.48,
                            decay_secs: 2.2,
                            pan: rng.range(-0.45, 0.45),
                            body_freq_hz: 185.0,
                        },
                        sample_rate,
                        rng,
                    );
                    self.phrases[2].arp_step += 1;
                    self.phrases[2].arp_remaining -= 1;
                    self.phrases[2].arp_timer = rng.range(0.75, 1.15);
                }
            }

            self.phrases[2].note_timer -= inv_sr;
            if self.phrases[2].note_timer <= 0.0 {
                if self.phrases[2].in_rest {
                    self.phrases[2].in_rest = false;
                    self.phrases[2].note_in_motif = 0;
                    self.phrases[2].motif_idx =
                        (self.phrases[2].motif_idx + 1) % UMBRA_MOTIFS.len();
                }

                let motif = UMBRA_MOTIFS[self.phrases[2].motif_idx];
                let step_i = self.phrases[2].note_in_motif;
                let deg = motif.degrees[step_i] % UMBRA_BELL_SCALE.len();
                let freq = UMBRA_BELL_SCALE[deg];
                let vel = (motif.velocities[step_i] * rng.range(0.90, 1.08)).clamp(0.45, 0.92);
                let bell = MusicNote::new_basalt_bell(
                    DimensionId::Umbra,
                    freq,
                    vel,
                    4.4,
                    rng.range(-0.65, 0.65),
                    sample_rate,
                );
                self.spawn_note(bell);

                self.phrases[2].note_in_motif += 1;
                if self.phrases[2].note_in_motif >= motif.len {
                    self.phrases[2].in_rest = true;
                    self.phrases[2].note_in_motif = 0;
                    self.phrases[2].note_timer = rng.range(6.2, 10.0);
                } else {
                    self.phrases[2].note_timer = motif.durations[step_i] * rng.range(0.92, 1.10);
                }
            }
        }

        // Mix active melodic notes weighted by their dimension's crossfade weight.
        for note in &mut self.notes {
            if !note.active {
                continue;
            }
            let w = dim_weights[note.dimension.index()];
            let (nl, nr) = note.sample(rng, inv_sr);
            out_l += nl * w;
            out_r += nr * w;
        }

        // Mix active Karplus-Strong plucked acoustic strings weighted by their dimension.
        for pluck in &mut self.plucked {
            if !pluck.is_active() {
                continue;
            }
            let w = dim_weights[pluck.dimension.index()];
            let (pl, pr) = pluck.sample(sample_rate);
            out_l += pl * w;
            out_r += pr * w;
        }

        // Dedicated lush Concert-Hall stereo reverb + subtle chorus on the Music Bus!
        self.hall_fx.process(out_l, out_r, sample_rate, inv_sr)
    }
}

// ============================================================================
// Living Nature Ecology & Dynamic Weather Ambience
// ============================================================================

/// Micro-droplet ping for continuous procedural rain patter.
#[derive(Debug, Clone, Copy, Default)]
struct RainDroplet {
    active: bool,
    phase: f32,
    freq: f32,
    amp: f32,
    pan_l: f32,
    pan_r: f32,
}

/// Delicate 2–3 note FM-swept resonant woodland songbird whistle voice.
#[derive(Debug, Clone, Copy, Default)]
struct BirdVoice {
    active: bool,
    syllable_count: usize,
    syllable_idx: usize,
    age: u32,
    syllable_len: u32,
    gap_len: u32,
    in_gap: bool,
    freq_start: [f32; 3],
    freq_end: [f32; 3],
    syllable_secs: [f32; 3],
    trill_hz: f32,
    trill_depth: f32,
    phase: f32,
    trill_phase: f32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
    air_lp: OnePoleLp,
}

impl BirdVoice {
    fn trigger(&mut self, pattern: usize, sample_rate: f32, rng: &mut XorShift64) {
        let pitch = rng.range(0.92, 1.09);
        let pan = rng.range(-0.82, 0.82);
        let (pan_l, pan_r) = pan_gains(pan);
        let (count, starts, ends, secs, trill_hz, trill_depth) = match pattern % 4 {
            // 0: Woodland Robin (3 liquid rising/falling whistles)
            0 => (
                3,
                [2450.0 * pitch, 3150.0 * pitch, 2980.0 * pitch],
                [3180.0 * pitch, 3360.0 * pitch, 2320.0 * pitch],
                [0.115, 0.085, 0.145],
                26.0,
                0.022,
            ),
            // 1: Birch Warbler (2 cheerful arched chirps)
            1 => (
                2,
                [3150.0 * pitch, 3620.0 * pitch, 0.0],
                [4020.0 * pitch, 2860.0 * pitch, 0.0],
                [0.095, 0.125, 0.0],
                31.0,
                0.028,
            ),
            // 2: Forest Thrush (3 flute-like melodic woodland notes)
            2 => (
                3,
                [1980.0 * pitch, 2680.0 * pitch, 2240.0 * pitch],
                [2420.0 * pitch, 2540.0 * pitch, 2790.0 * pitch],
                [0.135, 0.105, 0.155],
                18.0,
                0.014,
            ),
            // 3: Distant Chickadee (2 clear sweet descending notes)
            _ => (
                2,
                [3520.0 * pitch, 3040.0 * pitch, 0.0],
                [3480.0 * pitch, 2980.0 * pitch, 0.0],
                [0.130, 0.160, 0.0],
                14.0,
                0.008,
            ),
        };

        self.active = true;
        self.syllable_count = count;
        self.syllable_idx = 0;
        self.age = 0;
        self.syllable_len = (secs[0] * sample_rate).max(64.0) as u32;
        self.gap_len = (rng.range(0.055, 0.105) * sample_rate).max(32.0) as u32;
        self.in_gap = false;
        self.freq_start = starts;
        self.freq_end = ends;
        self.syllable_secs = secs;
        self.trill_hz = trill_hz;
        self.trill_depth = trill_depth;
        self.phase = 0.0;
        self.trill_phase = 0.0;
        self.gain = rng.range(0.048, 0.076);
        self.pan_l = pan_l;
        self.pan_r = pan_r;
        self.air_lp = OnePoleLp::default();
    }

    #[inline]
    fn step(&mut self, sample_rate: f32, inv_sr: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        if self.in_gap {
            self.age += 1;
            if self.age >= self.gap_len {
                self.in_gap = false;
                self.age = 0;
                self.syllable_idx += 1;
                if self.syllable_idx >= self.syllable_count {
                    self.active = false;
                    return (0.0, 0.0);
                }
                self.syllable_len =
                    (self.syllable_secs[self.syllable_idx] * sample_rate).max(64.0) as u32;
            }
            return (0.0, 0.0);
        }

        let p = self.age as f32 / self.syllable_len.max(1) as f32;
        // Smooth organic sine-bell syllable contour (zero click!)
        let env = (p * PI).sin().powf(1.25);
        // Smooth S-curve glide between syllable start & end frequency
        let glide = 0.5 - 0.5 * (p * PI).cos();
        let f0 = self.freq_start[self.syllable_idx];
        let f1 = self.freq_end[self.syllable_idx];
        self.trill_phase = wrap_phase(self.trill_phase + self.trill_hz * inv_sr);
        let trill = 1.0 + self.trill_depth * (self.trill_phase * TAU).sin() * env;
        let freq = (f0 + (f1 - f0) * glide) * trill;

        self.phase = wrap_phase(self.phase + freq * inv_sr);
        // Pure woodland syrinx whistle: warm fundamental + very gentle 2nd harmonic
        let raw = (self.phase * TAU).sin() + 0.14 * (self.phase * 2.0 * TAU).sin();
        let warm = self.air_lp.process(raw, 4800.0, inv_sr) * env * self.gain;

        self.age += 1;
        if self.age >= self.syllable_len {
            if self.syllable_idx + 1 >= self.syllable_count {
                self.active = false;
            } else {
                self.in_gap = true;
                self.age = 0;
            }
        }
        (warm * self.pan_l, warm * self.pan_r)
    }
}

/// Lightweight pre-allocated stereo forest air reflection tail for distant woodland songbirds.
struct ForestAirEcho {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    idx_l: usize,
    idx_r: usize,
    lp_l: OnePoleLp,
    lp_r: OnePoleLp,
}

impl ForestAirEcho {
    fn new(sample_rate: f32) -> Self {
        let len_l = ((0.083 * sample_rate).round() as usize).max(32);
        let len_r = ((0.119 * sample_rate).round() as usize).max(32);
        Self {
            buf_l: vec![0.0; len_l].into_boxed_slice(),
            buf_r: vec![0.0; len_r].into_boxed_slice(),
            idx_l: 0,
            idx_r: 0,
            lp_l: OnePoleLp::default(),
            lp_r: OnePoleLp::default(),
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, inv_sr: f32) -> (f32, f32) {
        let dl = self.buf_l[self.idx_l];
        let dr = self.buf_r[self.idx_r];
        let fb_l = self.lp_l.process(dl, 2400.0, inv_sr);
        let fb_r = self.lp_r.process(dr, 2400.0, inv_sr);
        // Gentle ping-pong cross-diffusion across forest canopy
        self.buf_l[self.idx_l] = flush_denormal(in_l + fb_r * 0.42);
        self.buf_r[self.idx_r] = flush_denormal(in_r + fb_l * 0.42);
        self.idx_l = (self.idx_l + 1) % self.buf_l.len();
        self.idx_r = (self.idx_r + 1) % self.buf_r.len();
        (in_l + fb_l * 0.48, in_r + fb_r * 0.48)
    }
}

/// Continuous dynamic weather & living nature ecology synthesizer.
struct WeatherSynth {
    rain_bp_l: SvfFilter,
    rain_bp_r: SvfFilter,
    rain_body_l: f32,
    rain_body_r: f32,
    droplets: [RainDroplet; 4],
    wind_bp_l: SvfFilter,
    wind_bp_r: SvfFilter,
    sand_bp_l: SvfFilter,
    sand_bp_r: SvfFilter,
    wind_lfo_a: f32,
    wind_lfo_b: f32,
    cave_air_l: f32,
    cave_air_r: f32,
    // Living leaf breeze (pink-noise undulating stereo foliage rustle)
    leaf_pink_l: PinkNoise,
    leaf_pink_r: PinkNoise,
    leaf_bp_l: SvfFilter,
    leaf_bp_r: SvfFilter,
    leaf_lfo_l: f32,
    leaf_lfo_r: f32,
    // Woodland songbirds (Overworld Day, Clear/Overcast, open sky)
    birds: [BirdVoice; 2],
    bird_timer: f32,
    bird_echo: ForestAirEcho,
    // Evening crickets (Overworld Night, Clear, open sky)
    cricket_phase_l: f32,
    cricket_phase_r: f32,
    cricket_pulse_l: f32,
    cricket_pulse_r: f32,
    cricket_chirp_l: f32,
    cricket_chirp_r: f32,
    /// Per-sample smoothed layer gains to eliminate stepped pops on transitions.
    rain_gain: f32,
    wind_gain: f32,
    sand_gain: f32,
    cave_gain: f32,
    leaf_gain: f32,
    bird_env_gain: f32,
    cricket_env_gain: f32,
}

#[derive(Debug, Clone, Copy)]
struct WeatherParams {
    kind: WeatherKind,
    intensity: f32,
    wind_strength: f32,
    cave_enclosure: f32,
    overworld_weight: f32,
    time_of_day: f32,
    underwater: f32,
}

impl WeatherSynth {
    fn new(sample_rate: f32) -> Self {
        Self {
            rain_bp_l: SvfFilter::default(),
            rain_bp_r: SvfFilter::default(),
            rain_body_l: 0.0,
            rain_body_r: 0.0,
            droplets: [RainDroplet::default(); 4],
            wind_bp_l: SvfFilter::default(),
            wind_bp_r: SvfFilter::default(),
            sand_bp_l: SvfFilter::default(),
            sand_bp_r: SvfFilter::default(),
            wind_lfo_a: 0.0,
            wind_lfo_b: 0.37,
            cave_air_l: 0.0,
            cave_air_r: 0.0,
            leaf_pink_l: PinkNoise::default(),
            leaf_pink_r: PinkNoise::default(),
            leaf_bp_l: SvfFilter::default(),
            leaf_bp_r: SvfFilter::default(),
            leaf_lfo_l: 0.11,
            leaf_lfo_r: 0.59,
            birds: [BirdVoice::default(); 2],
            // First woodland bird greets the player promptly on a clear open morning.
            bird_timer: 0.18,
            bird_echo: ForestAirEcho::new(sample_rate),
            cricket_phase_l: 0.0,
            cricket_phase_r: 0.31,
            cricket_pulse_l: 0.0,
            cricket_pulse_r: 0.42,
            cricket_chirp_l: 0.05,
            cricket_chirp_r: 0.52,
            rain_gain: 0.0,
            wind_gain: 0.0,
            sand_gain: 0.0,
            cave_gain: 0.0,
            leaf_gain: 0.0,
            bird_env_gain: 0.0,
            cricket_env_gain: 0.0,
        }
    }

    #[inline]
    fn target_gains(params: WeatherParams) -> (f32, f32, f32, f32, f32, f32, f32) {
        let intensity = params.intensity.clamp(0.0, 1.0);
        let wind_strength = params.wind_strength.clamp(0.0, 2.0);
        let cave_enclosure = params.cave_enclosure.clamp(0.0, 1.0);
        let ow = params.overworld_weight.clamp(0.0, 1.0);
        let surface_air = (1.0 - params.underwater.clamp(0.0, 1.0)).clamp(0.0, 1.0);

        let rain_target = match params.kind {
            WeatherKind::Rain | WeatherKind::Thunderstorm => intensity,
            _ => 0.0,
        };
        let sand_target = match params.kind {
            WeatherKind::Sandstorm => (0.25 + 0.85 * intensity + 0.35 * wind_strength).min(1.3),
            _ => 0.0,
        };
        let wind_target = match params.kind {
            WeatherKind::Sandstorm => 0.0,
            WeatherKind::Thunderstorm => (0.18 + 0.55 * intensity + 0.30 * wind_strength).min(1.1),
            WeatherKind::Snow => (0.12 + 0.45 * intensity + 0.25 * wind_strength).min(0.9),
            WeatherKind::Overcast | WeatherKind::Rain => (0.06 + 0.22 * wind_strength).min(0.55),
            WeatherKind::Clear => (0.04 * wind_strength).min(0.25),
        };
        let cave_target = (cave_enclosure - 0.08).clamp(0.0, 1.0) * 0.055;

        // Open-sky damping for living foliage rustle & wildlife.
        let open_leaf = (1.0 - cave_enclosure * 1.45).clamp(0.0, 1.0) * surface_air;
        let open_wildlife = (1.0 - cave_enclosure * 2.25).clamp(0.0, 1.0) * surface_air;

        // Living leaf breeze: gentle sunlit forest rustle scaled by wind, cleanly damped underground!
        let leaf_target = if matches!(params.kind, WeatherKind::Sandstorm) {
            0.0
        } else {
            ow * open_leaf * (0.20 + 0.52 * wind_strength.min(1.5)).min(0.90)
        };

        // Day/night ecology windows (smooth cosine transitions around dawn 5:30–7:00 & dusk 18:00–19:30).
        let day_phase = ((params.time_of_day - 6.0) / 12.0 * PI).sin().clamp(0.0, 1.0);
        let bird_day = ((day_phase - 0.14) / 0.32).clamp(0.0, 1.0);
        let cricket_night = ((0.18 - day_phase) / 0.18).clamp(0.0, 1.0);

        // Woodland songbirds: Overworld Day, Clear or Overcast, open sky, above water.
        let bird_weather_ok = matches!(params.kind, WeatherKind::Clear | WeatherKind::Overcast);
        let bird_target = if bird_weather_ok {
            let overcast_soften = if matches!(params.kind, WeatherKind::Overcast) {
                0.72
            } else {
                1.0
            };
            ow * open_wildlife * bird_day * overcast_soften
        } else {
            0.0
        };

        // Evening crickets: Overworld Night, Clear, open sky, above water.
        let cricket_target = if matches!(params.kind, WeatherKind::Clear) {
            ow * open_wildlife * cricket_night
        } else {
            0.0
        };

        (
            rain_target,
            wind_target,
            sand_target,
            cave_target,
            leaf_target,
            bird_target,
            cricket_target,
        )
    }

    fn snap_gains(&mut self, params: WeatherParams) {
        let (rain_t, wind_t, sand_t, cave_t, leaf_t, bird_t, cricket_t) =
            Self::target_gains(params);
        self.rain_gain = rain_t;
        self.wind_gain = wind_t;
        self.sand_gain = sand_t;
        self.cave_gain = cave_t;
        self.leaf_gain = leaf_t;
        self.bird_env_gain = bird_t;
        self.cricket_env_gain = cricket_t;
    }

    fn step(
        &mut self,
        params: WeatherParams,
        rng: &mut XorShift64,
        sample_rate: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let cave_enclosure = params.cave_enclosure.clamp(0.0, 1.0);
        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;

        // Smooth per-sample crossfade gains (~200ms time constant) so changing weather/environment
        // never introduces stepped pops or filter discontinuities.
        let fade_alpha = (5.0 * inv_sr).clamp(0.00005, 0.02);
        let (rain_t, wind_t, sand_t, cave_t, leaf_t, bird_t, cricket_t) =
            Self::target_gains(params);
        self.rain_gain = flush_denormal(self.rain_gain + (rain_t - self.rain_gain) * fade_alpha);
        self.wind_gain = flush_denormal(self.wind_gain + (wind_t - self.wind_gain) * fade_alpha);
        self.sand_gain = flush_denormal(self.sand_gain + (sand_t - self.sand_gain) * fade_alpha);
        self.cave_gain = flush_denormal(self.cave_gain + (cave_t - self.cave_gain) * fade_alpha);
        self.leaf_gain = flush_denormal(self.leaf_gain + (leaf_t - self.leaf_gain) * fade_alpha);
        self.bird_env_gain =
            flush_denormal(self.bird_env_gain + (bird_t - self.bird_env_gain) * fade_alpha);
        self.cricket_env_gain = flush_denormal(
            self.cricket_env_gain + (cricket_t - self.cricket_env_gain) * fade_alpha,
        );

        // Shelter factor: inside enclosed caves rain and open wind muffle gracefully.
        let shelter = 1.0 - 0.65 * cave_enclosure;

        // 1. Rain & thunderstorm patter
        if self.rain_gain > 1e-4 {
            let nl = rng.next_bipolar();
            let nr = rng.next_bipolar();
            let cutoff = (900.0 + 1300.0 * shelter).clamp(300.0, 3200.0);
            let (_, bp_l, _) = self.rain_bp_l.process(nl, cutoff, 0.75, sample_rate);
            let (_, bp_r, _) = self.rain_bp_r.process(nr, cutoff * 1.04, 0.75, sample_rate);

            let body_alpha = (TAU * 380.0 * inv_sr).clamp(0.001, 0.5);
            self.rain_body_l =
                flush_denormal(self.rain_body_l + body_alpha * (nl - self.rain_body_l));
            self.rain_body_r =
                flush_denormal(self.rain_body_r + body_alpha * (nr - self.rain_body_r));

            let rain_mix = self.rain_gain * (0.14 * shelter + 0.03);
            out_l += (bp_l * 0.72 + self.rain_body_l * 0.45) * rain_mix;
            out_r += (bp_r * 0.72 + self.rain_body_r * 0.45) * rain_mix;

            // Random raindrop micro-ticks (rate scales smoothly with rain_gain).
            let drop_prob = (45.0 * self.rain_gain * inv_sr).min(0.05);
            if rng.next_f32() < drop_prob
                && let Some(slot) = self.droplets.iter_mut().find(|d| !d.active)
            {
                let (pan_l, pan_r) = pan_gains(rng.range(-0.9, 0.9));
                *slot = RainDroplet {
                    active: true,
                    phase: 0.0,
                    freq: rng.range(1050.0, 2600.0) * (0.65 + 0.35 * shelter),
                    amp: rng.range(0.03, 0.075) * self.rain_gain * shelter,
                    pan_l,
                    pan_r,
                };
            }
        }

        // Advance active rain droplets so they decay cleanly even after rain stops.
        let drop_decay = (-110.0 * inv_sr).exp();
        for d in &mut self.droplets {
            if !d.active {
                continue;
            }
            d.phase = wrap_phase(d.phase + d.freq * inv_sr);
            let s = (d.phase * TAU).sin() * d.amp;
            out_l += s * d.pan_l;
            out_r += s * d.pan_r;
            d.amp *= drop_decay;
            if d.amp < 1e-4 {
                d.active = false;
            }
        }

        // Shared smooth gust LFOs for wind and sandstorm layers.
        if self.wind_gain > 1e-4 || self.sand_gain > 1e-4 {
            self.wind_lfo_a = wrap_phase(self.wind_lfo_a + 0.13 * inv_sr);
            self.wind_lfo_b = wrap_phase(self.wind_lfo_b + 0.21 * inv_sr);
        }
        let sweep_a = 0.5 + 0.5 * (self.wind_lfo_a * TAU).sin();
        let sweep_b = 0.5 + 0.5 * (self.wind_lfo_b * TAU).sin();
        let gust = 0.65 + 0.35 * sweep_a;

        // 2a. Clear / Rain / Snow / Storm open wind swoosh
        if self.wind_gain > 1e-4 {
            let cut_l = (210.0 + 440.0 * sweep_a) * (0.55 + 0.45 * shelter);
            let cut_r = (210.0 + 440.0 * sweep_b) * (0.55 + 0.45 * shelter);
            let (_, wl, _) = self
                .wind_bp_l
                .process(rng.next_bipolar(), cut_l, 1.65, sample_rate);
            let (_, wr, _) = self
                .wind_bp_r
                .process(rng.next_bipolar(), cut_r, 1.65, sample_rate);

            let wg = self.wind_gain * 0.11 * shelter * gust;
            out_l += wl * wg;
            out_r += wr * wg;
        }

        // 2b. Dedicated Sandstorm higher-frequency sweeping grit layer
        if self.sand_gain > 1e-4 {
            let cut_l = (480.0 + 950.0 * sweep_a) * (0.55 + 0.45 * shelter);
            let cut_r = (480.0 + 950.0 * sweep_b) * (0.55 + 0.45 * shelter);
            let (_, sl, _) = self
                .sand_bp_l
                .process(rng.next_bipolar(), cut_l, 1.35, sample_rate);
            let (_, sr_s, _) = self
                .sand_bp_r
                .process(rng.next_bipolar(), cut_r, 1.35, sample_rate);

            let sg = self.sand_gain * 0.11 * shelter * gust;
            out_l += sl * sg;
            out_r += sr_s * sg;
        }

        // 3. Subtle low cavern room tone when enclosed underground
        if self.cave_gain > 1e-4 {
            let alpha = (TAU * 135.0 * inv_sr).clamp(0.0005, 0.25);
            self.cave_air_l =
                flush_denormal(self.cave_air_l + alpha * (rng.next_bipolar() - self.cave_air_l));
            self.cave_air_r =
                flush_denormal(self.cave_air_r + alpha * (rng.next_bipolar() - self.cave_air_r));
            out_l += self.cave_air_l * self.cave_gain;
            out_r += self.cave_air_r * self.cave_gain;
        }

        // 4. Living Leaf Breeze: gentle undulating stereo pink-noise foliage rustle
        if self.leaf_gain > 1e-4 {
            self.leaf_lfo_l = wrap_phase(self.leaf_lfo_l + 0.17 * inv_sr);
            self.leaf_lfo_r = wrap_phase(self.leaf_lfo_r + 0.23 * inv_sr);
            let sw_l = 0.5 + 0.5 * (self.leaf_lfo_l * TAU).sin();
            let sw_r = 0.5 + 0.5 * (self.leaf_lfo_r * TAU).sin();
            let pink_l = self.leaf_pink_l.process(rng.next_bipolar());
            let pink_r = self.leaf_pink_r.process(rng.next_bipolar());
            let (_, rustle_l, _) =
                self.leaf_bp_l
                    .process(pink_l, 680.0 + 920.0 * sw_l, 0.85, sample_rate);
            let (_, rustle_r, _) =
                self.leaf_bp_r
                    .process(pink_r, 720.0 + 880.0 * sw_r, 0.85, sample_rate);
            let amp_l = self.leaf_gain * (0.042 + 0.036 * sw_l);
            let amp_r = self.leaf_gain * (0.042 + 0.036 * sw_r);
            out_l += rustle_l * amp_l;
            out_r += rustle_r * amp_r;
        }

        // 5. Woodland Songbirds (Overworld Day, Clear/Overcast, open sky, above water)
        if self.bird_env_gain > 0.02 {
            self.bird_timer -= inv_sr;
            if self.bird_timer <= 0.0 {
                if let Some(slot) = self.birds.iter_mut().find(|b| !b.active) {
                    let pattern = (rng.next_u64() as usize) % 4;
                    slot.trigger(pattern, sample_rate, rng);
                }
                self.bird_timer = rng.range(2.6, 7.0);
            }
        }
        let mut bird_raw_l = 0.0f32;
        let mut bird_raw_r = 0.0f32;
        for bird in &mut self.birds {
            if !bird.active {
                continue;
            }
            let (bl, br) = bird.step(sample_rate, inv_sr);
            bird_raw_l += bl;
            bird_raw_r += br;
        }
        let (bird_wet_l, bird_wet_r) = self.bird_echo.process(bird_raw_l, bird_raw_r, inv_sr);
        out_l += bird_wet_l * self.bird_env_gain;
        out_r += bird_wet_r * self.bird_env_gain;

        // 6. Evening Crickets (Overworld Night, Clear, open sky, above water)
        if self.cricket_env_gain > 1e-4 {
            // Left-ish & Right-ish distant soft summer cricket pulses
            self.cricket_chirp_l = wrap_phase(self.cricket_chirp_l + 1.08 * inv_sr);
            self.cricket_chirp_r = wrap_phase(self.cricket_chirp_r + 0.87 * inv_sr);
            self.cricket_pulse_l = wrap_phase(self.cricket_pulse_l + 24.0 * inv_sr);
            self.cricket_pulse_r = wrap_phase(self.cricket_pulse_r + 22.5 * inv_sr);
            self.cricket_phase_l = wrap_phase(self.cricket_phase_l + 4120.0 * inv_sr);
            self.cricket_phase_r = wrap_phase(self.cricket_phase_r + 4460.0 * inv_sr);

            let gate_l = if self.cricket_chirp_l < 0.20 {
                (self.cricket_chirp_l / 0.20 * PI).sin()
            } else {
                0.0
            };
            let gate_r = if self.cricket_chirp_r < 0.18 {
                (self.cricket_chirp_r / 0.18 * PI).sin()
            } else {
                0.0
            };
            let wing_l = (0.5 - 0.5 * (self.cricket_pulse_l * TAU).cos()).powf(1.5);
            let wing_r = (0.5 - 0.5 * (self.cricket_pulse_r * TAU).cos()).powf(1.5);

            let sig_l = (self.cricket_phase_l * TAU).sin() * gate_l * wing_l * 0.015;
            let sig_r = (self.cricket_phase_r * TAU).sin() * gate_r * wing_r * 0.014;
            out_l += (sig_l * 0.78 + sig_r * 0.24) * self.cricket_env_gain;
            out_r += (sig_r * 0.78 + sig_l * 0.24) * self.cricket_env_gain;
        }

        (out_l, out_r)
    }
}

// ============================================================================
// Voxel Cave Reverb (Schroeder/Freeverb Stereo Feedback Comb + Allpass)
// ============================================================================

/// Low-pass damped comb filter with pre-allocated delay line (zero alloc in real-time audio).
struct CombFilter {
    buf: Box<[f32]>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(delay_samples: usize) -> Self {
        let len = delay_samples.max(16);
        Self {
            buf: vec![0.0; len].into_boxed_slice(),
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let output = self.buf[self.idx];
        self.filter_store = flush_denormal(output * (1.0 - damp) + self.filter_store * damp);
        self.buf[self.idx] = flush_denormal(input + self.filter_store * feedback);
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// First-order Schroeder allpass diffuser with pre-allocated delay line.
struct AllpassFilter {
    buf: Box<[f32]>,
    idx: usize,
}

impl AllpassFilter {
    fn new(delay_samples: usize) -> Self {
        let len = delay_samples.max(8);
        Self {
            buf: vec![0.0; len].into_boxed_slice(),
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buffered = self.buf[self.idx];
        let output = -input + buffered;
        self.buf[self.idx] = flush_denormal(input + buffered * 0.5);
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// Lightweight real-time stereo feedback comb + allpass cave reverb with gentle LP damping.
struct CaveReverb {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    allpass_l: [AllpassFilter; 2],
    allpass_r: [AllpassFilter; 2],
    wet_lp_l: f32,
    wet_lp_r: f32,
}

impl CaveReverb {
    fn new(sample_rate: f32) -> Self {
        let ms = |m: f32| ((m * 0.001 * sample_rate).round() as usize).max(16);
        Self {
            combs_l: [
                CombFilter::new(ms(29.7)),
                CombFilter::new(ms(34.1)),
                CombFilter::new(ms(39.3)),
                CombFilter::new(ms(43.9)),
            ],
            combs_r: [
                CombFilter::new(ms(30.6)),
                CombFilter::new(ms(35.0)),
                CombFilter::new(ms(40.2)),
                CombFilter::new(ms(44.8)),
            ],
            allpass_l: [AllpassFilter::new(ms(5.1)), AllpassFilter::new(ms(7.3))],
            allpass_r: [AllpassFilter::new(ms(5.5)), AllpassFilter::new(ms(7.8))],
            wet_lp_l: 0.0,
            wet_lp_r: 0.0,
        }
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        enclosure: f32,
        decay_secs: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let enc = enclosure.clamp(0.0, 1.0);
        let decay = decay_secs.clamp(0.0, 3.6);
        // Feedback unconditionally < 0.85 for guaranteed stability.
        let feedback = (0.28 + 0.54 * (decay / 3.6).sqrt()).clamp(0.20, 0.84);
        // Stone caves have slightly brighter reflections than damp soil, still gently damped.
        let damp = (0.48 - 0.18 * enc).clamp(0.25, 0.55);

        let mono_l = (in_l * 0.75 + in_r * 0.25) * 0.25;
        let mono_r = (in_r * 0.75 + in_l * 0.25) * 0.25;

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for c in &mut self.combs_l {
            acc_l += c.process(mono_l, feedback, damp);
        }
        for c in &mut self.combs_r {
            acc_r += c.process(mono_r, feedback, damp);
        }

        for ap in &mut self.allpass_l {
            acc_l = ap.process(acc_l);
        }
        for ap in &mut self.allpass_r {
            acc_r = ap.process(acc_r);
        }

        // Gentle master reverb low-pass for lush acoustic warmth.
        let lp_hz = 2600.0 + 1400.0 * enc;
        let alpha = (TAU * lp_hz * inv_sr).clamp(0.01, 0.85);
        self.wet_lp_l = flush_denormal(self.wet_lp_l + alpha * (acc_l - self.wet_lp_l));
        self.wet_lp_r = flush_denormal(self.wet_lp_r + alpha * (acc_r - self.wet_lp_r));

        let wet_mix = 0.06 + 0.44 * enc;
        (self.wet_lp_l * wet_mix, self.wet_lp_r * wet_mix)
    }
}

// ============================================================================
// Master Real-Time SynthState
// ============================================================================

/// Complete real-time stereo DSP synthesizer state (zero allocations during `render_stereo`).
pub struct SynthState {
    sample_rate: f32,
    inv_sample_rate: f32,
    samples_rendered: u64,
    rng: XorShift64,

    settings: AudioSettings,
    smoothed_master: f32,
    smoothed_music: f32,
    smoothed_sfx: f32,
    smoothed_ambient: f32,
    mute_gain: f32,

    dimension: DimensionId,
    dim_weights: [f32; 3],
    weather: WeatherState,
    smoothed_weather_intensity: f32,
    smoothed_wind: f32,
    acoustic: AcousticEnvironment,
    smoothed_enclosure: f32,
    smoothed_reverb_decay: f32,
    reverb_enabled: bool,
    smoothed_reverb_enable: f32,
    time_of_day: f32,

    // Real underwater acoustics (380 Hz warm two-stage LP + deep hydrophone rumble)
    underwater: bool,
    smoothed_underwater: f32,
    uw_lp1_l: OnePoleLp,
    uw_lp2_l: OnePoleLp,
    uw_lp1_r: OnePoleLp,
    uw_lp2_r: OnePoleLp,
    uw_mus_lp_l: OnePoleLp,
    uw_mus_lp_r: OnePoleLp,
    hydro_pink_l: PinkNoise,
    hydro_pink_r: PinkNoise,
    hydro_lp_l: OnePoleLp,
    hydro_lp_r: OnePoleLp,
    hydro_lfo_l: f32,
    hydro_lfo_r: f32,

    music: MusicEngine,
    weather_synth: WeatherSynth,
    voices: [SfxVoice; MAX_SFX_VOICES],
    reverb: CaveReverb,

    // Master stereo DC blocker state
    dc_prev_in_l: f32,
    dc_prev_out_l: f32,
    dc_prev_in_r: f32,
    dc_prev_out_r: f32,
}

impl SynthState {
    /// Creates a new synthesizer configured for `sample_rate` Hz (pre-allocating reverb delay lines once).
    pub fn new(sample_rate: u32) -> Self {
        let sr = if sample_rate == 0 {
            48_000.0
        } else {
            (sample_rate as f32).clamp(8_000.0, 192_000.0)
        };
        let settings = AudioSettings::default();
        let weather = WeatherState::default();
        let acoustic = AcousticEnvironment::default();
        Self {
            sample_rate: sr,
            inv_sample_rate: 1.0 / sr,
            samples_rendered: 0,
            rng: XorShift64::new(0x5EED_A0D1_0420_2619),
            smoothed_master: settings.master_volume,
            smoothed_music: settings.music_volume,
            smoothed_sfx: settings.sfx_volume,
            smoothed_ambient: settings.ambient_volume,
            mute_gain: if settings.muted { 0.0 } else { 1.0 },
            settings,
            dimension: DimensionId::Overworld,
            dim_weights: [1.0, 0.0, 0.0],
            smoothed_weather_intensity: weather.intensity,
            smoothed_wind: weather.wind_strength,
            weather,
            smoothed_enclosure: acoustic.cave_enclosure,
            smoothed_reverb_decay: acoustic.reverb_decay_secs,
            reverb_enabled: true,
            smoothed_reverb_enable: 1.0,
            acoustic,
            time_of_day: 9.0,
            underwater: false,
            smoothed_underwater: 0.0,
            uw_lp1_l: OnePoleLp::default(),
            uw_lp2_l: OnePoleLp::default(),
            uw_lp1_r: OnePoleLp::default(),
            uw_lp2_r: OnePoleLp::default(),
            uw_mus_lp_l: OnePoleLp::default(),
            uw_mus_lp_r: OnePoleLp::default(),
            hydro_pink_l: PinkNoise::default(),
            hydro_pink_r: PinkNoise::default(),
            hydro_lp_l: OnePoleLp::default(),
            hydro_lp_r: OnePoleLp::default(),
            hydro_lfo_l: 0.0,
            hydro_lfo_r: 0.37,
            music: MusicEngine::new(sr),
            weather_synth: WeatherSynth::new(sr),
            voices: [SfxVoice::default(); MAX_SFX_VOICES],
            reverb: CaveReverb::new(sr),
            dc_prev_in_l: 0.0,
            dc_prev_out_l: 0.0,
            dc_prev_in_r: 0.0,
            dc_prev_out_r: 0.0,
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn current_dimension(&self) -> DimensionId {
        self.dimension
    }

    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    /// Enables or disables voxel cave reverb processing smoothly without audio clicks.
    #[inline]
    pub fn set_voxel_reverb_enabled(&mut self, enabled: bool) {
        self.reverb_enabled = enabled;
        if self.samples_rendered == 0 {
            self.smoothed_reverb_enable = if enabled { 1.0 } else { 0.0 };
        }
    }

    /// Returns whether voxel cave reverb processing is currently enabled.
    #[inline]
    pub fn is_voxel_reverb_enabled(&self) -> bool {
        self.reverb_enabled
    }

    /// Returns whether underwater muffled acoustics are currently engaged.
    #[inline]
    pub fn is_underwater(&self) -> bool {
        self.underwater
    }

    /// Applies an [`AudioConfig`] (master volume and `enable_voxel_reverb`) directly to the synth.
    pub fn apply_audio_config(&mut self, config: &AudioConfig) {
        self.settings.master_volume = sanitize_f32(config.master_volume, 0.8, 0.0, 1.0);
        self.reverb_enabled = config.enable_voxel_reverb;
        if self.samples_rendered == 0 {
            self.smoothed_master = self.settings.master_volume;
            self.smoothed_reverb_enable = if self.reverb_enabled { 1.0 } else { 0.0 };
        }
    }

    /// Applies an [`AudioCommand`] without allocating memory.
    pub fn apply_command(&mut self, cmd: AudioCommand) {
        let snap = self.samples_rendered == 0;
        match cmd {
            AudioCommand::SetSettings(raw) => {
                let sanitized = raw.sanitized();
                self.settings = sanitized;
                if snap {
                    self.smoothed_master = self.settings.master_volume;
                    self.smoothed_music = self.settings.music_volume;
                    self.smoothed_sfx = self.settings.sfx_volume;
                    self.smoothed_ambient = self.settings.ambient_volume;
                    self.mute_gain = if self.settings.muted { 0.0 } else { 1.0 };
                }
            }
            AudioCommand::SetVoxelReverbEnabled(enabled) => {
                self.set_voxel_reverb_enabled(enabled);
            }
            AudioCommand::SetEnvironment {
                dimension,
                weather,
                acoustic,
                time_of_day,
            } => {
                self.dimension = dimension;
                self.weather = weather.sanitized();
                self.acoustic = AcousticEnvironment {
                    cave_enclosure: sanitize_f32(acoustic.cave_enclosure, 0.0, 0.0, 1.0),
                    reverb_decay_secs: sanitize_f32(acoustic.reverb_decay_secs, 0.0, 0.0, 3.6),
                };
                self.time_of_day = if time_of_day.is_finite() {
                    time_of_day.rem_euclid(24.0)
                } else {
                    9.0
                };
                if snap {
                    self.dim_weights = [0.0; 3];
                    self.dim_weights[dimension.index()] = 1.0;
                    self.smoothed_weather_intensity = self.weather.intensity;
                    self.smoothed_wind = self.weather.wind_strength;
                    self.smoothed_enclosure = self.acoustic.cave_enclosure;
                    self.smoothed_reverb_decay = self.acoustic.reverb_decay_secs;
                    self.weather_synth.snap_gains(WeatherParams {
                        kind: self.weather.kind,
                        intensity: self.smoothed_weather_intensity,
                        wind_strength: self.smoothed_wind,
                        cave_enclosure: self.smoothed_enclosure,
                        overworld_weight: self.dim_weights[DimensionId::Overworld.index()],
                        time_of_day: self.time_of_day,
                        underwater: self.smoothed_underwater,
                    });
                }
            }
            AudioCommand::SetUnderwater(submerged) => {
                self.underwater = submerged;
                if snap {
                    self.smoothed_underwater = if submerged { 1.0 } else { 0.0 };
                    self.weather_synth.snap_gains(WeatherParams {
                        kind: self.weather.kind,
                        intensity: self.smoothed_weather_intensity,
                        wind_strength: self.smoothed_wind,
                        cave_enclosure: self.smoothed_enclosure,
                        overworld_weight: self.dim_weights[DimensionId::Overworld.index()],
                        time_of_day: self.time_of_day,
                        underwater: self.smoothed_underwater,
                    });
                }
            }
            AudioCommand::PlayFootstep(surface) => self.trigger_footstep(surface),
            AudioCommand::PlayBlockBreak(surface) => self.trigger_block_break(surface),
            AudioCommand::PlayBlockPlace(surface) => self.trigger_block_place(surface),
            AudioCommand::PlayGrapple { latched } => self.trigger_grapple(latched),
            AudioCommand::PlayGrappleDetach => self.trigger_grapple_detach(),
            AudioCommand::PlayVoidRescue => self.trigger_void_rescue(),
            AudioCommand::PlayPortalTravel(target) => self.trigger_portal_travel(target),
            AudioCommand::PlayThunder { distance_01 } => self.trigger_thunder(distance_01),
            AudioCommand::PlayJump => self.trigger_jump(),
            AudioCommand::PlayLand {
                surface,
                impact_speed,
            } => self.trigger_land(surface, impact_speed),
            AudioCommand::PlayMantle => self.trigger_mantle(),
            AudioCommand::PlayMineHit {
                surface,
                progress_01,
            } => self.trigger_mine_hit(surface, progress_01),
            AudioCommand::PlayWaterSplash { entering, speed } => {
                self.trigger_water_splash(entering, speed)
            }
        }
    }

    /// Renders interleaved stereo PCM frames `[L0, R0, L1, R1, ...]` strictly in `-1.0..=1.0`.
    /// Performs **zero heap allocations**.
    pub fn render_stereo(&mut self, interleaved_stereo: &mut [f32]) {
        let param_alpha = (35.0 * self.inv_sample_rate).clamp(0.0005, 0.2);
        let mute_alpha = (250.0 * self.inv_sample_rate).clamp(0.004, 0.5);
        let dim_alpha = (1.6 * self.inv_sample_rate).clamp(0.00002, 0.05);
        let uw_alpha = (14.0 * self.inv_sample_rate).clamp(0.0002, 0.12);
        let dc_r = 1.0 - (TAU * 15.0 * self.inv_sample_rate).clamp(0.0005, 0.05);

        let target_mute = if self.settings.muted { 0.0 } else { 1.0 };
        let target_dim_idx = self.dimension.index();
        let target_uw = if self.underwater { 1.0 } else { 0.0 };

        let (frames, remainder) = interleaved_stereo.as_chunks_mut::<2>();
        for frame in frames {
            self.samples_rendered = self.samples_rendered.saturating_add(1);

            // Smooth parameters to avoid zipper noise.
            self.smoothed_master +=
                (self.settings.master_volume - self.smoothed_master) * param_alpha;
            self.smoothed_music += (self.settings.music_volume - self.smoothed_music) * param_alpha;
            self.smoothed_sfx += (self.settings.sfx_volume - self.smoothed_sfx) * param_alpha;
            self.smoothed_ambient +=
                (self.settings.ambient_volume - self.smoothed_ambient) * param_alpha;
            self.mute_gain += (target_mute - self.mute_gain) * mute_alpha;
            if self.settings.muted && self.mute_gain < 1e-4 {
                self.mute_gain = 0.0;
            }

            self.smoothed_weather_intensity +=
                (self.weather.intensity - self.smoothed_weather_intensity) * param_alpha;
            self.smoothed_wind += (self.weather.wind_strength - self.smoothed_wind) * param_alpha;
            self.smoothed_enclosure +=
                (self.acoustic.cave_enclosure - self.smoothed_enclosure) * param_alpha;
            self.smoothed_reverb_decay +=
                (self.acoustic.reverb_decay_secs - self.smoothed_reverb_decay) * param_alpha;
            let target_reverb_enable = if self.reverb_enabled { 1.0 } else { 0.0 };
            self.smoothed_reverb_enable +=
                (target_reverb_enable - self.smoothed_reverb_enable) * param_alpha;
            if !self.reverb_enabled && self.smoothed_reverb_enable < 1e-4 {
                self.smoothed_reverb_enable = 0.0;
            }

            self.smoothed_underwater = flush_denormal(
                self.smoothed_underwater + (target_uw - self.smoothed_underwater) * uw_alpha,
            );
            if !self.underwater && self.smoothed_underwater < 1e-4 {
                self.smoothed_underwater = 0.0;
            }

            for (i, w) in self.dim_weights.iter_mut().enumerate() {
                let target = if i == target_dim_idx { 1.0 } else { 0.0 };
                *w += (target - *w) * dim_alpha;
            }

            // 1. Expressive composed dimensional music (with dedicated Music Hall reverb + chorus)
            let (mut mus_l, mut mus_r) = self.music.step(
                self.dim_weights,
                self.time_of_day,
                &mut self.rng,
                self.sample_rate,
                self.inv_sample_rate,
            );
            mus_l *= self.smoothed_music;
            mus_r *= self.smoothed_music;

            // 2. Dynamic weather & living nature ecology (leaf breeze, songbirds, crickets)
            let (mut amb_l, mut amb_r) = self.weather_synth.step(
                WeatherParams {
                    kind: self.weather.kind,
                    intensity: self.smoothed_weather_intensity,
                    wind_strength: self.smoothed_wind,
                    cave_enclosure: self.smoothed_enclosure,
                    overworld_weight: self.dim_weights[DimensionId::Overworld.index()],
                    time_of_day: self.time_of_day,
                    underwater: self.smoothed_underwater,
                },
                &mut self.rng,
                self.sample_rate,
                self.inv_sample_rate,
            );
            amb_l *= self.smoothed_ambient;
            amb_r *= self.smoothed_ambient;

            // 3. Polyphonic organic dual-layer SFX pool
            let mut sfx_l = 0.0f32;
            let mut sfx_r = 0.0f32;
            let mut rev_in_l = mus_l * 0.16;
            let mut rev_in_r = mus_r * 0.16;

            for voice in &mut self.voices {
                if !voice.active {
                    continue;
                }
                let (vl, vr, send) =
                    voice.sample(&mut self.rng, self.sample_rate, self.inv_sample_rate);
                let sl = vl * self.smoothed_sfx;
                let sr = vr * self.smoothed_sfx;
                sfx_l += sl;
                sfx_r += sr;
                rev_in_l += sl * send;
                rev_in_r += sr * send;
            }

            // 4. Real-time voxel cave reverb (gated smoothly by `enable_voxel_reverb`)
            let (wet_l, wet_r) = if self.smoothed_reverb_enable > 1e-4 {
                let (rl, rr) = self.reverb.process(
                    rev_in_l,
                    rev_in_r,
                    self.smoothed_enclosure,
                    self.smoothed_reverb_decay,
                    self.inv_sample_rate,
                );
                (
                    rl * self.smoothed_reverb_enable,
                    rr * self.smoothed_reverb_enable,
                )
            } else {
                (0.0, 0.0)
            };

            // 5. Real Underwater Acoustics: smooth ~380 Hz two-stage warm LP across SFX/weather/ambience
            //    + subtle deep hydrophone aquatic rumble!
            let mut world_l = amb_l + sfx_l + wet_l;
            let mut world_r = amb_r + sfx_r + wet_r;
            let mut hydro_l = 0.0f32;
            let mut hydro_r = 0.0f32;

            if self.smoothed_underwater > 1e-4 {
                let u = self.smoothed_underwater;
                // Exponential cutoff sweep: 11 kHz -> 380 Hz when fully submerged.
                let uw_cutoff = 11_000.0 * (380.0_f32 / 11_000.0).powf(u);
                let fl1 = self.uw_lp1_l.process(world_l, uw_cutoff, self.inv_sample_rate);
                let fl2 = self.uw_lp2_l.process(fl1, uw_cutoff, self.inv_sample_rate);
                let fr1 = self.uw_lp1_r.process(world_r, uw_cutoff, self.inv_sample_rate);
                let fr2 = self.uw_lp2_r.process(fr1, uw_cutoff, self.inv_sample_rate);

                let uw_blend = (u * 3.0).clamp(0.0, 1.0);
                world_l = world_l * (1.0 - uw_blend) + fl2 * uw_blend;
                world_r = world_r * (1.0 - uw_blend) + fr2 * uw_blend;

                // Gently warm music underwater so it feels dreamy without vanishing.
                let m_lp_l = self.uw_mus_lp_l.process(mus_l, 1280.0, self.inv_sample_rate);
                let m_lp_r = self.uw_mus_lp_r.process(mus_r, 1280.0, self.inv_sample_rate);
                let m_blend = u * 0.72;
                mus_l = mus_l * (1.0 - m_blend) + m_lp_l * m_blend;
                mus_r = mus_r * (1.0 - m_blend) + m_lp_r * m_blend;

                // Subtle deep hydrophone aquatic rumble (45–125 Hz warm undulating pressure bed).
                self.hydro_lfo_l = wrap_phase(self.hydro_lfo_l + 0.21 * self.inv_sample_rate);
                self.hydro_lfo_r = wrap_phase(self.hydro_lfo_r + 0.33 * self.inv_sample_rate);
                let p_l = self.hydro_pink_l.process(self.rng.next_bipolar());
                let p_r = self.hydro_pink_r.process(self.rng.next_bipolar());
                let cut_hl = 72.0 + 48.0 * (0.5 + 0.5 * (self.hydro_lfo_l * TAU).sin());
                let cut_hr = 72.0 + 48.0 * (0.5 + 0.5 * (self.hydro_lfo_r * TAU).sin());
                let hl = self.hydro_lp_l.process(p_l, cut_hl, self.inv_sample_rate);
                let hr = self.hydro_lp_r.process(p_r, cut_hr, self.inv_sample_rate);
                let h_gain = u * self.smoothed_ambient * 0.22;
                hydro_l = hl * h_gain;
                hydro_r = hr * h_gain;
            } else {
                // Keep filter states smoothly tracking dry signal so diving in has zero pop.
                self.uw_lp1_l.state = flush_denormal(world_l);
                self.uw_lp2_l.state = flush_denormal(world_l);
                self.uw_lp1_r.state = flush_denormal(world_r);
                self.uw_lp2_r.state = flush_denormal(world_r);
                self.uw_mus_lp_l.state = flush_denormal(mus_l);
                self.uw_mus_lp_r.state = flush_denormal(mus_r);
            }

            // 6. Master mix + DC blocker + soft tanh limiter
            let raw_l = mus_l + world_l + hydro_l;
            let raw_r = mus_r + world_r + hydro_r;

            let dc_l = flush_denormal(raw_l - self.dc_prev_in_l + dc_r * self.dc_prev_out_l);
            self.dc_prev_in_l = raw_l;
            self.dc_prev_out_l = dc_l;

            let dc_r_out = flush_denormal(raw_r - self.dc_prev_in_r + dc_r * self.dc_prev_out_r);
            self.dc_prev_in_r = raw_r;
            self.dc_prev_out_r = dc_r_out;

            let master = self.smoothed_master * self.mute_gain;
            let out_l = soft_limit(dc_l * master);
            let out_r = soft_limit(dc_r_out * master);

            frame[0] = out_l;
            frame[1] = out_r;
        }

        // Zero any stray odd trailing sample safely.
        for sample in remainder {
            *sample = 0.0;
        }
    }

    fn alloc_voice(&mut self, voice: SfxVoice) {
        if let Some(slot) = self.voices.iter_mut().find(|v| !v.active) {
            *slot = voice;
            return;
        }
        // Steal oldest active voice when pool is saturated.
        if let Some(oldest) = self.voices.iter_mut().max_by_key(|v| v.age) {
            *oldest = voice;
        }
    }

    // ------------------------------------------------------------------------
    // Organic Multi-Layer Foley Triggers
    // ------------------------------------------------------------------------

    fn trigger_footstep(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.92, 1.08);
        let gain_jitter = self.rng.range(0.90, 1.10);
        let pan = self.rng.range(-0.18, 0.18);
        let toe_delay = (self.rng.range(0.005, 0.013) * sr) as u32;

        let v = match surface {
            SurfaceSoundKind::Grass => {
                // Layer 1: soft earthen heel thump | Layer 2: silky sweeping grass blade brush
                let mut v =
                    SfxVoice::reset_common(0.14, 0.005, 0.44 * gain_jitter, pan, 0.40, sr);
                v.tones[0] = TonePartial {
                    freq_start: 92.0 * pitch,
                    freq_end: 46.0 * pitch,
                    pitch_decay: 48.0,
                    amp: 0.34,
                    decay_rate: 34.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.36;
                v.body_decay_rate = 38.0;
                v.body_cutoff_hz = 240.0 * pitch;
                v.noise_amp = 0.48;
                v.noise_decay_rate = 28.0;
                v.noise_cutoff_start = 1650.0 * pitch;
                v.noise_cutoff_end = 760.0;
                v.noise_q = 0.90;
                v.noise_pink_mix = 0.72;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.56;
                v.tex_delay_samples = toe_delay;
                v.tex_decay_rate = 20.0;
                v.tex_cutoff_start = 2450.0 * pitch;
                v.tex_cutoff_end = 980.0;
                v.tex_q = 0.85;
                v.tex_pink_mix = 0.62;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 46.0;
                v.tex_grain_depth = 0.28;
                v
            }
            SurfaceSoundKind::Stone => {
                // Layer 1: grounded boot-on-rock heel tap | Layer 2: dry mineral grit scuff
                // Keep total duration <= 125ms so dry stone footstep finishes cleanly before 200ms.
                let mut v =
                    SfxVoice::reset_common(0.115, 0.002, 0.50 * gain_jitter, pan, 0.82, sr);
                v.tones[0] = TonePartial {
                    freq_start: 235.0 * pitch,
                    freq_end: 108.0 * pitch,
                    pitch_decay: 95.0,
                    amp: 0.44,
                    decay_rate: 48.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 620.0 * pitch,
                    freq_end: 390.0 * pitch,
                    pitch_decay: 110.0,
                    amp: 0.16,
                    decay_rate: 68.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.34;
                v.body_decay_rate = 54.0;
                v.body_cutoff_hz = 340.0 * pitch;
                v.noise_amp = 0.60;
                v.noise_decay_rate = 52.0;
                v.noise_cutoff_start = 1950.0 * pitch;
                v.noise_cutoff_end = 880.0;
                v.noise_q = 1.25;
                v.noise_pink_mix = 0.45;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.46;
                v.tex_delay_samples = (self.rng.range(0.004, 0.008) * sr) as u32;
                v.tex_decay_rate = 56.0;
                v.tex_cutoff_start = 3100.0 * pitch;
                v.tex_cutoff_end = 1400.0;
                v.tex_q = 1.15;
                v.tex_pink_mix = 0.30;
                v.tex_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Wood => {
                // Layer 1: hollow resonant oak plank thump | Layer 2: dry boot-sole brush
                let mut v =
                    SfxVoice::reset_common(0.14, 0.0025, 0.50 * gain_jitter, pan, 0.65, sr);
                v.tones[0] = TonePartial {
                    freq_start: 172.0 * pitch,
                    freq_end: 112.0 * pitch,
                    pitch_decay: 58.0,
                    amp: 0.58,
                    decay_rate: 28.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 348.0 * pitch,
                    freq_end: 278.0 * pitch,
                    pitch_decay: 75.0,
                    amp: 0.28,
                    decay_rate: 42.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.32;
                v.body_decay_rate = 44.0;
                v.body_cutoff_hz = 280.0 * pitch;
                v.noise_amp = 0.34;
                v.noise_decay_rate = 54.0;
                v.noise_cutoff_start = 1350.0 * pitch;
                v.noise_cutoff_end = 620.0;
                v.noise_q = 1.15;
                v.noise_pink_mix = 0.62;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.30;
                v.tex_delay_samples = toe_delay;
                v.tex_decay_rate = 42.0;
                v.tex_cutoff_start = 1750.0 * pitch;
                v.tex_cutoff_end = 820.0;
                v.tex_q = 1.0;
                v.tex_pink_mix = 0.55;
                v.tex_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Sand => {
                // Layer 1: soft absorbing dune thump | Layer 2: granular shifting dry silica sizzle
                let mut v =
                    SfxVoice::reset_common(0.17, 0.007, 0.44 * gain_jitter, pan, 0.32, sr);
                v.tones[0] = TonePartial {
                    freq_start: 74.0 * pitch,
                    freq_end: 42.0 * pitch,
                    pitch_decay: 44.0,
                    amp: 0.24,
                    decay_rate: 30.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.34;
                v.body_decay_rate = 32.0;
                v.body_cutoff_hz = 210.0 * pitch;
                v.noise_amp = 0.60;
                v.noise_decay_rate = 21.0;
                v.noise_cutoff_start = 2650.0 * pitch;
                v.noise_cutoff_end = 1320.0;
                v.noise_q = 0.85;
                v.noise_pink_mix = 0.42;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.68;
                v.tex_delay_samples = toe_delay;
                v.tex_decay_rate = 16.0;
                v.tex_cutoff_start = 3400.0 * pitch;
                v.tex_cutoff_end = 1700.0;
                v.tex_q = 0.90;
                v.tex_pink_mix = 0.30;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 54.0;
                v.tex_grain_depth = 0.42;
                v
            }
            SurfaceSoundKind::Snow => {
                // Layer 1: pillowy cushioned thump | Layer 2: crisp powdery snow compression crunch
                let mut v =
                    SfxVoice::reset_common(0.18, 0.009, 0.44 * gain_jitter, pan, 0.28, sr);
                v.tones[0] = TonePartial {
                    freq_start: 68.0 * pitch,
                    freq_end: 38.0 * pitch,
                    pitch_decay: 38.0,
                    amp: 0.28,
                    decay_rate: 24.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.38;
                v.body_decay_rate = 24.0;
                v.body_cutoff_hz = 190.0 * pitch;
                v.noise_amp = 0.56;
                v.noise_decay_rate = 18.0;
                v.noise_cutoff_start = 1320.0 * pitch;
                v.noise_cutoff_end = 680.0;
                v.noise_q = 1.05;
                v.noise_pink_mix = 0.65;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.52;
                v.tex_delay_samples = (self.rng.range(0.009, 0.016) * sr) as u32;
                v.tex_decay_rate = 17.0;
                v.tex_cutoff_start = 2450.0 * pitch;
                v.tex_cutoff_end = 1150.0;
                v.tex_q = 1.30;
                v.tex_pink_mix = 0.40;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 42.0;
                v.tex_grain_depth = 0.38;
                v
            }
            SurfaceSoundKind::Water => {
                // Layer 1: wet plunge body | Layer 2: liquid bubble pop + splashing foam
                let mut v =
                    SfxVoice::reset_common(0.21, 0.004, 0.48 * gain_jitter, pan, 0.72, sr);
                v.tones[0] = TonePartial {
                    freq_start: 132.0 * pitch,
                    freq_end: 72.0 * pitch,
                    pitch_decay: 42.0,
                    amp: 0.28,
                    decay_rate: 24.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 280.0 * pitch,
                    freq_end: 690.0 * pitch,
                    pitch_decay: 18.0,
                    amp: 0.28,
                    decay_rate: 19.0,
                    delay_samples: (0.006 * sr) as u32,
                    ..TonePartial::default()
                };
                v.body_amp = 0.34;
                v.body_decay_rate = 24.0;
                v.body_cutoff_hz = 360.0 * pitch;
                v.noise_amp = 0.64;
                v.noise_decay_rate = 14.0;
                v.noise_cutoff_start = 1750.0 * pitch;
                v.noise_cutoff_end = 620.0;
                v.noise_q = 0.95;
                v.noise_pink_mix = 0.55;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.48;
                v.tex_delay_samples = (0.012 * sr) as u32;
                v.tex_decay_rate = 12.5;
                v.tex_cutoff_start = 2600.0 * pitch;
                v.tex_cutoff_end = 1050.0;
                v.tex_q = 1.05;
                v.tex_pink_mix = 0.35;
                v.tex_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Crystal => {
                // Layer 1: crisp mineral heel tap | Layer 2: pure airy quartz chime shimmer
                let mut v =
                    SfxVoice::reset_common(0.32, 0.002, 0.44 * gain_jitter, pan, 0.92, sr);
                v.tones[0] = TonePartial {
                    freq_start: 270.0 * pitch,
                    freq_end: 145.0 * pitch,
                    pitch_decay: 90.0,
                    amp: 0.28,
                    decay_rate: 46.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1174.66 * pitch,
                    freq_end: 1172.0 * pitch,
                    amp: 0.34,
                    decay_rate: 9.5,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 1760.0 * pitch,
                    freq_end: 1758.0 * pitch,
                    amp: 0.22,
                    decay_rate: 13.5,
                    delay_samples: (0.004 * sr) as u32,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.26;
                v.noise_decay_rate = 52.0;
                v.noise_cutoff_start = 3400.0 * pitch;
                v.noise_cutoff_end = 1900.0;
                v.noise_q = 1.15;
                v.noise_pink_mix = 0.30;
                v.noise_mode = NoiseFilterMode::High;
                v.tex_amp = 0.22;
                v.tex_delay_samples = (0.008 * sr) as u32;
                v.tex_decay_rate = 34.0;
                v.tex_cutoff_start = 4200.0 * pitch;
                v.tex_cutoff_end = 2500.0;
                v.tex_q = 1.4;
                v.tex_mode = NoiseFilterMode::Band;
                v
            }
            SurfaceSoundKind::Glass => {
                // Layer 1: light solid tap | Layer 2: delicate glassy ring + fine scuff
                let mut v =
                    SfxVoice::reset_common(0.18, 0.0015, 0.44 * gain_jitter, pan, 0.85, sr);
                v.tones[0] = TonePartial {
                    freq_start: 310.0 * pitch,
                    freq_end: 165.0 * pitch,
                    pitch_decay: 95.0,
                    amp: 0.26,
                    decay_rate: 52.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1580.0 * pitch,
                    freq_end: 1565.0 * pitch,
                    amp: 0.32,
                    decay_rate: 19.0,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 2680.0 * pitch,
                    freq_end: 2660.0 * pitch,
                    amp: 0.20,
                    decay_rate: 26.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.30;
                v.noise_decay_rate = 58.0;
                v.noise_cutoff_start = 3900.0 * pitch;
                v.noise_cutoff_end = 2300.0;
                v.noise_q = 1.1;
                v.noise_mode = NoiseFilterMode::High;
                v.tex_amp = 0.24;
                v.tex_delay_samples = (0.006 * sr) as u32;
                v.tex_decay_rate = 48.0;
                v.tex_cutoff_start = 4500.0 * pitch;
                v.tex_cutoff_end = 2600.0;
                v.tex_q = 1.2;
                v.tex_mode = NoiseFilterMode::High;
                v
            }
            SurfaceSoundKind::Metal => {
                // Layer 1: grounded boot impact | Layer 2: damped forged iron plate modes
                let mut v =
                    SfxVoice::reset_common(0.24, 0.0018, 0.46 * gain_jitter, pan, 0.85, sr);
                v.tones[0] = TonePartial {
                    freq_start: 150.0 * pitch,
                    freq_end: 88.0 * pitch,
                    pitch_decay: 70.0,
                    amp: 0.36,
                    decay_rate: 32.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 435.0 * pitch,
                    freq_end: 430.0 * pitch,
                    amp: 0.34,
                    decay_rate: 14.0,
                    fm_ratio: 2.31,
                    fm_index: 0.38,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 1090.0 * pitch,
                    freq_end: 1082.0 * pitch,
                    amp: 0.22,
                    decay_rate: 19.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.28;
                v.body_decay_rate = 46.0;
                v.body_cutoff_hz = 320.0 * pitch;
                v.noise_amp = 0.28;
                v.noise_decay_rate = 56.0;
                v.noise_cutoff_start = 2650.0 * pitch;
                v.noise_cutoff_end = 1350.0;
                v.noise_q = 1.45;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.24;
                v.tex_delay_samples = (0.006 * sr) as u32;
                v.tex_decay_rate = 42.0;
                v.tex_cutoff_start = 3200.0 * pitch;
                v.tex_cutoff_end = 1600.0;
                v.tex_q = 1.5;
                v.tex_mode = NoiseFilterMode::Band;
                v
            }
        };
        self.alloc_voice(v);
    }

    fn trigger_block_break(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.92, 1.08);
        let pan = self.rng.range(-0.14, 0.14);
        let mut v = SfxVoice::reset_common(0.28, 0.002, 0.64, pan, 0.85, sr);
        match surface {
            SurfaceSoundKind::Glass | SurfaceSoundKind::Crystal => {
                v.duration = (0.38 * sr) as u32;
                let base = if matches!(surface, SurfaceSoundKind::Crystal) {
                    1046.5
                } else {
                    1480.0
                };
                v.tones[0] = TonePartial {
                    freq_start: base * pitch,
                    freq_end: base * 0.97 * pitch,
                    amp: 0.36,
                    decay_rate: 9.0,
                    fm_ratio: 2.75,
                    fm_index: 0.38,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: base * 1.498 * pitch,
                    freq_end: base * 1.47 * pitch,
                    amp: 0.28,
                    decay_rate: 11.5,
                    delay_samples: (0.008 * sr) as u32,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: base * 2.12 * pitch,
                    freq_end: base * 2.04 * pitch,
                    amp: 0.20,
                    decay_rate: 14.5,
                    delay_samples: (0.018 * sr) as u32,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.56;
                v.noise_decay_rate = 18.0;
                v.noise_cutoff_start = 4600.0;
                v.noise_cutoff_end = 2100.0;
                v.noise_q = 1.2;
                v.noise_mode = NoiseFilterMode::High;
                // Sparkling shard scatter tail
                v.tex_amp = 0.48;
                v.tex_delay_samples = (0.022 * sr) as u32;
                v.tex_decay_rate = 13.0;
                v.tex_cutoff_start = 5200.0;
                v.tex_cutoff_end = 2600.0;
                v.tex_q = 1.3;
                v.tex_mode = NoiseFilterMode::High;
                v.tex_grain_hz = 64.0;
                v.tex_grain_depth = 0.55;
            }
            SurfaceSoundKind::Metal => {
                v.duration = (0.35 * sr) as u32;
                v.tones[0] = TonePartial {
                    freq_start: 335.0 * pitch,
                    freq_end: 318.0 * pitch,
                    pitch_decay: 24.0,
                    amp: 0.48,
                    decay_rate: 9.5,
                    fm_ratio: 2.41,
                    fm_index: 0.65,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 920.0 * pitch,
                    freq_end: 895.0 * pitch,
                    amp: 0.30,
                    decay_rate: 13.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.40;
                v.body_decay_rate = 28.0;
                v.body_cutoff_hz = 290.0;
                v.noise_amp = 0.46;
                v.noise_decay_rate = 24.0;
                v.noise_cutoff_start = 2600.0;
                v.noise_cutoff_end = 900.0;
                v.noise_q = 1.3;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.34;
                v.tex_delay_samples = (0.020 * sr) as u32;
                v.tex_decay_rate = 20.0;
                v.tex_cutoff_start = 3400.0;
                v.tex_cutoff_end = 1500.0;
                v.tex_q = 1.5;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 46.0;
                v.tex_grain_depth = 0.45;
            }
            SurfaceSoundKind::Wood => {
                // Punchy tactile woody fracture + splinter scatter!
                v.tones[0] = TonePartial {
                    freq_start: 195.0 * pitch,
                    freq_end: 86.0 * pitch,
                    pitch_decay: 44.0,
                    amp: 0.64,
                    decay_rate: 18.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 420.0 * pitch,
                    freq_end: 235.0 * pitch,
                    pitch_decay: 62.0,
                    amp: 0.30,
                    decay_rate: 26.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.48;
                v.body_decay_rate = 26.0;
                v.body_cutoff_hz = 320.0;
                v.noise_amp = 0.60;
                v.noise_decay_rate = 20.0;
                v.noise_cutoff_start = 1750.0 * pitch;
                v.noise_cutoff_end = 520.0;
                v.noise_q = 1.15;
                v.noise_pink_mix = 0.55;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.54;
                v.tex_delay_samples = (0.018 * sr) as u32;
                v.tex_decay_rate = 16.0;
                v.tex_cutoff_start = 2600.0 * pitch;
                v.tex_cutoff_end = 900.0;
                v.tex_q = 1.25;
                v.tex_pink_mix = 0.40;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 58.0;
                v.tex_grain_depth = 0.52;
            }
            SurfaceSoundKind::Water => {
                v.tones[0] = TonePartial {
                    freq_start: 220.0 * pitch,
                    freq_end: 620.0 * pitch,
                    pitch_decay: 16.0,
                    amp: 0.36,
                    decay_rate: 13.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.42;
                v.body_decay_rate = 18.0;
                v.body_cutoff_hz = 340.0;
                v.noise_amp = 0.80;
                v.noise_decay_rate = 11.5;
                v.noise_cutoff_start = 2100.0;
                v.noise_cutoff_end = 540.0;
                v.noise_q = 0.9;
                v.noise_pink_mix = 0.50;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.46;
                v.tex_delay_samples = (0.016 * sr) as u32;
                v.tex_decay_rate = 11.0;
                v.tex_cutoff_start = 2800.0;
                v.tex_cutoff_end = 980.0;
                v.tex_q = 1.0;
                v.tex_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Grass | SurfaceSoundKind::Sand | SurfaceSoundKind::Snow => {
                let cut = match surface {
                    SurfaceSoundKind::Sand => 2700.0,
                    SurfaceSoundKind::Snow => 1350.0,
                    _ => 1700.0,
                };
                v.tones[0] = TonePartial {
                    freq_start: 118.0 * pitch,
                    freq_end: 50.0 * pitch,
                    pitch_decay: 42.0,
                    amp: 0.46,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.52;
                v.body_decay_rate = 24.0;
                v.body_cutoff_hz = 250.0;
                v.noise_amp = 0.78;
                v.noise_decay_rate = 15.0;
                v.noise_cutoff_start = cut * pitch;
                v.noise_cutoff_end = cut * 0.35;
                v.noise_q = 0.95;
                v.noise_pink_mix = 0.60;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.56;
                v.tex_delay_samples = (0.020 * sr) as u32;
                v.tex_decay_rate = 14.0;
                v.tex_cutoff_start = cut * 1.25 * pitch;
                v.tex_cutoff_end = cut * 0.45;
                v.tex_q = 1.0;
                v.tex_pink_mix = 0.45;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 48.0;
                v.tex_grain_depth = 0.46;
            }
            SurfaceSoundKind::Stone => {
                // Punchy stony body crack + tumbling gravel/pebble micro-debris scatter!
                v.tones[0] = TonePartial {
                    freq_start: 162.0 * pitch,
                    freq_end: 58.0 * pitch,
                    pitch_decay: 46.0,
                    amp: 0.66,
                    decay_rate: 19.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 460.0 * pitch,
                    freq_end: 195.0 * pitch,
                    pitch_decay: 65.0,
                    amp: 0.26,
                    decay_rate: 30.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.54;
                v.body_decay_rate = 25.0;
                v.body_cutoff_hz = 310.0;
                v.noise_amp = 0.76;
                v.noise_decay_rate = 17.5;
                v.noise_cutoff_start = 2250.0 * pitch;
                v.noise_cutoff_end = 520.0;
                v.noise_q = 1.15;
                v.noise_pink_mix = 0.45;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.62;
                v.tex_delay_samples = (0.020 * sr) as u32;
                v.tex_decay_rate = 14.5;
                v.tex_cutoff_start = 3200.0 * pitch;
                v.tex_cutoff_end = 1100.0;
                v.tex_q = 1.25;
                v.tex_pink_mix = 0.30;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 62.0;
                v.tex_grain_depth = 0.58;
            }
        }
        self.alloc_voice(v);
    }

    fn trigger_block_place(&mut self, surface: SurfaceSoundKind) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.95, 1.06);
        let pan = self.rng.range(-0.10, 0.10);
        let mut v = SfxVoice::reset_common(0.15, 0.0018, 0.58, pan, 0.72, sr);
        // Punchy upward-settling tactile "thock" + contact settle tailored per material.
        let (f0, f1, noise_cut, chime) = match surface {
            SurfaceSoundKind::Stone => (135.0, 215.0, 1450.0, 0.0),
            SurfaceSoundKind::Wood => (165.0, 255.0, 1150.0, 0.0),
            SurfaceSoundKind::Grass | SurfaceSoundKind::Snow => (88.0, 134.0, 960.0, 0.0),
            SurfaceSoundKind::Sand => (102.0, 148.0, 2050.0, 0.0),
            SurfaceSoundKind::Water => (230.0, 520.0, 1600.0, 0.0),
            SurfaceSoundKind::Crystal => (880.0, 1175.0, 2900.0, 0.25),
            SurfaceSoundKind::Glass => (1240.0, 1560.0, 3400.0, 0.22),
            SurfaceSoundKind::Metal => (370.0, 495.0, 2100.0, 0.32),
        };
        v.tones[0] = TonePartial {
            freq_start: f0 * pitch,
            freq_end: f1 * pitch,
            pitch_decay: 48.0,
            amp: 0.66,
            decay_rate: 27.0,
            fm_ratio: if chime > 0.0 { 2.45 } else { 0.0 },
            fm_index: chime,
            ..TonePartial::default()
        };
        v.tones[1] = TonePartial {
            freq_start: f1 * 1.48 * pitch,
            freq_end: f1 * 1.42 * pitch,
            amp: 0.22,
            decay_rate: 38.0,
            ..TonePartial::default()
        };
        v.body_amp = 0.42;
        v.body_decay_rate = 38.0;
        v.body_cutoff_hz = 280.0 * pitch;
        v.noise_amp = 0.40;
        v.noise_decay_rate = 38.0;
        v.noise_cutoff_start = noise_cut;
        v.noise_cutoff_end = noise_cut * 0.55;
        v.noise_q = 1.2;
        v.noise_pink_mix = 0.55;
        v.noise_mode = NoiseFilterMode::Band;
        v.tex_amp = 0.30;
        v.tex_delay_samples = (0.008 * sr) as u32;
        v.tex_decay_rate = 44.0;
        v.tex_cutoff_start = noise_cut * 1.35;
        v.tex_cutoff_end = noise_cut * 0.65;
        v.tex_q = 1.1;
        v.tex_pink_mix = 0.45;
        v.tex_mode = NoiseFilterMode::Band;
        self.alloc_voice(v);
    }

    fn trigger_jump(&mut self) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.94, 1.07);
        // Soft airy cloth/push athletic takeoff (zero cartoonish boing!).
        let mut v = SfxVoice::reset_common(0.145, 0.008, 0.44, self.rng.range(-0.08, 0.08), 0.35, sr);
        v.tones[0] = TonePartial {
            freq_start: 108.0 * pitch,
            freq_end: 62.0 * pitch,
            pitch_decay: 44.0,
            amp: 0.26,
            decay_rate: 30.0,
            ..TonePartial::default()
        };
        v.body_amp = 0.32;
        v.body_decay_rate = 32.0;
        v.body_cutoff_hz = 210.0 * pitch;
        // Upward-sweeping silky cloth & air push swoosh
        v.noise_amp = 0.64;
        v.noise_decay_rate = 16.5;
        v.noise_cutoff_start = 360.0 * pitch;
        v.noise_cutoff_end = 1320.0 * pitch;
        v.noise_q = 1.15;
        v.noise_pink_mix = 0.78;
        v.noise_mode = NoiseFilterMode::Band;
        v.tex_amp = 0.38;
        v.tex_delay_samples = (0.012 * sr) as u32;
        v.tex_decay_rate = 18.0;
        v.tex_cutoff_start = 680.0 * pitch;
        v.tex_cutoff_end = 1850.0 * pitch;
        v.tex_q = 0.95;
        v.tex_pink_mix = 0.65;
        v.tex_mode = NoiseFilterMode::Band;
        self.alloc_voice(v);
    }

    fn trigger_land(&mut self, surface: SurfaceSoundKind, impact_speed: f32) {
        let sr = self.sample_rate;
        let speed = sanitize_f32(impact_speed.abs(), 6.0, 0.0, 40.0);
        let intensity = ((speed - 1.0) / 13.0).clamp(0.22, 1.0);
        let pitch = self.rng.range(0.92, 1.07) * (1.06 - 0.14 * intensity);
        let pan = self.rng.range(-0.10, 0.10);

        let duration = 0.16 + 0.14 * intensity;
        let gain = 0.34 + 0.44 * intensity;
        let reverb = match surface {
            SurfaceSoundKind::Stone
            | SurfaceSoundKind::Crystal
            | SurfaceSoundKind::Glass
            | SurfaceSoundKind::Metal => 0.85,
            SurfaceSoundKind::Water => 0.78,
            _ => 0.52,
        };
        let mut v = SfxVoice::reset_common(duration, 0.0025, gain, pan, reverb, sr);

        // Weighty dual-foot impact body thud scaled by fall speed.
        v.tones[0] = TonePartial {
            freq_start: (102.0 - 18.0 * intensity) * pitch,
            freq_end: (40.0 - 6.0 * intensity) * pitch,
            pitch_decay: 36.0,
            amp: 0.48 + 0.24 * intensity,
            decay_rate: 22.0 - 6.0 * intensity,
            ..TonePartial::default()
        };
        v.body_amp = 0.56 + 0.26 * intensity;
        v.body_decay_rate = 24.0 - 6.0 * intensity;
        v.body_cutoff_hz = 220.0 + 95.0 * intensity;

        match surface {
            SurfaceSoundKind::Grass => {
                v.noise_amp = 0.58;
                v.noise_decay_rate = 18.0;
                v.noise_cutoff_start = 1550.0 * pitch;
                v.noise_cutoff_end = 520.0;
                v.noise_q = 0.90;
                v.noise_pink_mix = 0.72;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.52 * intensity;
                v.tex_delay_samples = (0.015 * sr) as u32;
                v.tex_decay_rate = 14.0;
                v.tex_cutoff_start = 2200.0;
                v.tex_cutoff_end = 780.0;
                v.tex_q = 0.9;
                v.tex_pink_mix = 0.65;
                v.tex_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Stone => {
                v.tones[1] = TonePartial {
                    freq_start: 265.0 * pitch,
                    freq_end: 118.0 * pitch,
                    pitch_decay: 75.0,
                    amp: 0.34,
                    decay_rate: 34.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.68;
                v.noise_decay_rate = 26.0;
                v.noise_cutoff_start = 2150.0 * pitch;
                v.noise_cutoff_end = 680.0;
                v.noise_q = 1.2;
                v.noise_pink_mix = 0.42;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.55 * intensity;
                v.tex_delay_samples = (0.014 * sr) as u32;
                v.tex_decay_rate = 18.0;
                v.tex_cutoff_start = 3100.0;
                v.tex_cutoff_end = 1150.0;
                v.tex_q = 1.3;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 56.0;
                v.tex_grain_depth = 0.55;
            }
            SurfaceSoundKind::Wood => {
                v.tones[1] = TonePartial {
                    freq_start: 162.0 * pitch,
                    freq_end: 102.0 * pitch,
                    pitch_decay: 48.0,
                    amp: 0.54,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 330.0 * pitch,
                    freq_end: 255.0 * pitch,
                    pitch_decay: 64.0,
                    amp: 0.24,
                    decay_rate: 32.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.44;
                v.noise_decay_rate = 30.0;
                v.noise_cutoff_start = 1350.0 * pitch;
                v.noise_cutoff_end = 520.0;
                v.noise_q = 1.1;
                v.noise_pink_mix = 0.60;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Sand | SurfaceSoundKind::Snow => {
                let is_sand = matches!(surface, SurfaceSoundKind::Sand);
                v.noise_amp = 0.72;
                v.noise_decay_rate = 14.5;
                v.noise_cutoff_start = if is_sand { 2800.0 } else { 1450.0 };
                v.noise_cutoff_end = if is_sand { 1100.0 } else { 580.0 };
                v.noise_q = 0.90;
                v.noise_pink_mix = if is_sand { 0.42 } else { 0.65 };
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.62 * intensity;
                v.tex_delay_samples = (0.016 * sr) as u32;
                v.tex_decay_rate = 12.5;
                v.tex_cutoff_start = if is_sand { 3500.0 } else { 2200.0 };
                v.tex_cutoff_end = if is_sand { 1400.0 } else { 880.0 };
                v.tex_q = 1.05;
                v.tex_mode = NoiseFilterMode::Band;
                v.tex_grain_hz = 44.0;
                v.tex_grain_depth = 0.42;
            }
            SurfaceSoundKind::Water => {
                v.tones[1] = TonePartial {
                    freq_start: 240.0 * pitch,
                    freq_end: 660.0 * pitch,
                    pitch_decay: 15.0,
                    amp: 0.34,
                    decay_rate: 14.0,
                    delay_samples: (0.010 * sr) as u32,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.80;
                v.noise_decay_rate = 11.0;
                v.noise_cutoff_start = 2100.0;
                v.noise_cutoff_end = 480.0;
                v.noise_q = 0.90;
                v.noise_pink_mix = 0.50;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.56 * intensity;
                v.tex_delay_samples = (0.018 * sr) as u32;
                v.tex_decay_rate = 9.5;
                v.tex_cutoff_start = 2900.0;
                v.tex_cutoff_end = 980.0;
                v.tex_q = 1.0;
                v.tex_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Crystal | SurfaceSoundKind::Glass => {
                let f = if matches!(surface, SurfaceSoundKind::Crystal) {
                    1174.66
                } else {
                    1620.0
                };
                v.tones[1] = TonePartial {
                    freq_start: f * pitch,
                    freq_end: f * 0.99 * pitch,
                    amp: 0.34,
                    decay_rate: 11.0,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: f * 1.5 * pitch,
                    freq_end: f * 1.49 * pitch,
                    amp: 0.22,
                    decay_rate: 15.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.42;
                v.noise_decay_rate = 32.0;
                v.noise_cutoff_start = 3800.0;
                v.noise_cutoff_end = 1800.0;
                v.noise_q = 1.15;
                v.noise_mode = NoiseFilterMode::High;
            }
            SurfaceSoundKind::Metal => {
                v.tones[1] = TonePartial {
                    freq_start: 390.0 * pitch,
                    freq_end: 382.0 * pitch,
                    amp: 0.42,
                    decay_rate: 11.5,
                    fm_ratio: 2.34,
                    fm_index: 0.55,
                    ..TonePartial::default()
                };
                v.tones[2] = TonePartial {
                    freq_start: 980.0 * pitch,
                    freq_end: 965.0 * pitch,
                    amp: 0.26,
                    decay_rate: 15.5,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.44;
                v.noise_decay_rate = 32.0;
                v.noise_cutoff_start = 2600.0;
                v.noise_cutoff_end = 1100.0;
                v.noise_q = 1.4;
                v.noise_mode = NoiseFilterMode::Band;
            }
        }
        self.alloc_voice(v);
    }

    fn trigger_mantle(&mut self) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.95, 1.06);

        // Part 1: tactile palm/glove ledge grab + solid dry contact tap
        let mut grab = SfxVoice::reset_common(0.13, 0.0025, 0.48, -0.14, 0.45, sr);
        grab.tones[0] = TonePartial {
            freq_start: 168.0 * pitch,
            freq_end: 86.0 * pitch,
            pitch_decay: 56.0,
            amp: 0.44,
            decay_rate: 32.0,
            ..TonePartial::default()
        };
        grab.body_amp = 0.40;
        grab.body_decay_rate = 38.0;
        grab.body_cutoff_hz = 290.0 * pitch;
        grab.noise_amp = 0.52;
        grab.noise_decay_rate = 34.0;
        grab.noise_cutoff_start = 1750.0 * pitch;
        grab.noise_cutoff_end = 820.0;
        grab.noise_q = 1.25;
        grab.noise_pink_mix = 0.58;
        grab.noise_mode = NoiseFilterMode::Band;
        self.alloc_voice(grab);

        // Part 2: delayed upward cloth/gear hoist rustle (~55ms after ledge grab)
        let mut hoist = SfxVoice::reset_common(0.24, 0.012, 0.46, 0.14, 0.35, sr);
        hoist.tones[0] = TonePartial {
            freq_start: 98.0 * pitch,
            freq_end: 138.0 * pitch,
            amp: 0.16,
            decay_rate: 16.0,
            delay_samples: (0.055 * sr) as u32,
            ..TonePartial::default()
        };
        hoist.tex_amp = 0.72;
        hoist.tex_delay_samples = (0.052 * sr) as u32;
        hoist.tex_decay_rate = 11.5;
        hoist.tex_cutoff_start = 460.0 * pitch;
        hoist.tex_cutoff_end = 1520.0 * pitch;
        hoist.tex_q = 1.05;
        hoist.tex_pink_mix = 0.76;
        hoist.tex_mode = NoiseFilterMode::Band;
        hoist.tex_grain_hz = 28.0;
        hoist.tex_grain_depth = 0.28;
        self.alloc_voice(hoist);
    }

    fn trigger_mine_hit(&mut self, surface: SurfaceSoundKind, progress_01: f32) {
        let sr = self.sample_rate;
        let prog = sanitize_f32(progress_01, 0.0, 0.0, 1.0);
        // Pitch rises gently as block approaches fracture (+~5 semitones across 0..1)!
        let crack_pitch = (0.90 + 0.36 * prog) * self.rng.range(0.97, 1.03);
        let pan = self.rng.range(-0.10, 0.10);
        let stress_boost = 0.85 + 0.25 * prog;

        let mut v = SfxVoice::reset_common(0.135, 0.0014, 0.52 * stress_boost, pan, 0.78, sr);
        match surface {
            SurfaceSoundKind::Stone => {
                // Crisp tactile pick-on-rock clink + chipping stone fragment
                v.tones[0] = TonePartial {
                    freq_start: 310.0 * crack_pitch,
                    freq_end: 155.0 * crack_pitch,
                    pitch_decay: 85.0,
                    amp: 0.46,
                    decay_rate: 42.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1120.0 * crack_pitch,
                    freq_end: 940.0 * crack_pitch,
                    pitch_decay: 95.0,
                    amp: 0.28 + 0.14 * prog,
                    decay_rate: 52.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.34;
                v.body_decay_rate = 48.0;
                v.body_cutoff_hz = 340.0 * crack_pitch;
                v.noise_amp = 0.56;
                v.noise_decay_rate = 42.0;
                v.noise_cutoff_start = 2600.0 * crack_pitch;
                v.noise_cutoff_end = 1100.0;
                v.noise_q = 1.35;
                v.noise_pink_mix = 0.35;
                v.noise_mode = NoiseFilterMode::Band;
                v.tex_amp = 0.38 * (0.6 + 0.6 * prog);
                v.tex_delay_samples = (0.010 * sr) as u32;
                v.tex_decay_rate = 38.0;
                v.tex_cutoff_start = 3600.0 * crack_pitch;
                v.tex_cutoff_end = 1600.0;
                v.tex_q = 1.4;
                v.tex_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Wood => {
                // Hollow tactile axe/hand chop knock rising in tension
                v.tones[0] = TonePartial {
                    freq_start: 215.0 * crack_pitch,
                    freq_end: 138.0 * crack_pitch,
                    pitch_decay: 62.0,
                    amp: 0.62,
                    decay_rate: 30.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 445.0 * crack_pitch,
                    freq_end: 365.0 * crack_pitch,
                    pitch_decay: 75.0,
                    amp: 0.30,
                    decay_rate: 42.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.42;
                v.body_decay_rate = 38.0;
                v.body_cutoff_hz = 300.0 * crack_pitch;
                v.noise_amp = 0.46;
                v.noise_decay_rate = 42.0;
                v.noise_cutoff_start = 1800.0 * crack_pitch;
                v.noise_cutoff_end = 740.0;
                v.noise_q = 1.15;
                v.noise_pink_mix = 0.55;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Crystal | SurfaceSoundKind::Glass => {
                let base = if matches!(surface, SurfaceSoundKind::Crystal) {
                    1120.0
                } else {
                    1520.0
                };
                v.duration = (0.20 * sr) as u32;
                v.tones[0] = TonePartial {
                    freq_start: base * crack_pitch,
                    freq_end: base * 0.99 * crack_pitch,
                    amp: 0.42,
                    decay_rate: 17.0,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: base * 1.50 * crack_pitch,
                    freq_end: base * 1.48 * crack_pitch,
                    amp: 0.28,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.36;
                v.noise_decay_rate = 48.0;
                v.noise_cutoff_start = 4200.0 * crack_pitch;
                v.noise_cutoff_end = 2100.0;
                v.noise_q = 1.2;
                v.noise_mode = NoiseFilterMode::High;
            }
            SurfaceSoundKind::Metal => {
                v.duration = (0.22 * sr) as u32;
                v.tones[0] = TonePartial {
                    freq_start: 480.0 * crack_pitch,
                    freq_end: 472.0 * crack_pitch,
                    amp: 0.46,
                    decay_rate: 16.0,
                    fm_ratio: 2.38,
                    fm_index: 0.52,
                    ..TonePartial::default()
                };
                v.tones[1] = TonePartial {
                    freq_start: 1240.0 * crack_pitch,
                    freq_end: 1225.0 * crack_pitch,
                    amp: 0.30,
                    decay_rate: 21.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.34;
                v.noise_decay_rate = 48.0;
                v.noise_cutoff_start = 3100.0 * crack_pitch;
                v.noise_cutoff_end = 1400.0;
                v.noise_q = 1.5;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Water => {
                v.tones[0] = TonePartial {
                    freq_start: 260.0 * crack_pitch,
                    freq_end: 620.0 * crack_pitch,
                    pitch_decay: 22.0,
                    amp: 0.36,
                    decay_rate: 22.0,
                    ..TonePartial::default()
                };
                v.noise_amp = 0.65;
                v.noise_decay_rate = 20.0;
                v.noise_cutoff_start = 1900.0 * crack_pitch;
                v.noise_cutoff_end = 640.0;
                v.noise_q = 0.95;
                v.noise_pink_mix = 0.50;
                v.noise_mode = NoiseFilterMode::Band;
            }
            SurfaceSoundKind::Grass | SurfaceSoundKind::Sand | SurfaceSoundKind::Snow => {
                let cut = match surface {
                    SurfaceSoundKind::Sand => 2550.0,
                    SurfaceSoundKind::Snow => 1380.0,
                    _ => 1680.0,
                };
                v.tones[0] = TonePartial {
                    freq_start: 132.0 * crack_pitch,
                    freq_end: 64.0 * crack_pitch,
                    pitch_decay: 52.0,
                    amp: 0.44,
                    decay_rate: 32.0,
                    ..TonePartial::default()
                };
                v.body_amp = 0.48;
                v.body_decay_rate = 34.0;
                v.body_cutoff_hz = 250.0 * crack_pitch;
                v.noise_amp = 0.68;
                v.noise_decay_rate = 24.0;
                v.noise_cutoff_start = cut * crack_pitch;
                v.noise_cutoff_end = cut * 0.42;
                v.noise_q = 0.95;
                v.noise_pink_mix = 0.62;
                v.noise_mode = NoiseFilterMode::Band;
            }
        }
        self.alloc_voice(v);
    }

    fn trigger_water_splash(&mut self, entering: bool, speed: f32) {
        let sr = self.sample_rate;
        let sp = sanitize_f32(speed.abs(), 6.0, 0.0, 35.0);
        let intensity = (sp / 11.0).clamp(0.24, 1.0);
        let pitch = self.rng.range(0.93, 1.07);

        if entering {
            // Voice 1: rich weighty plunge thump + plunging foam wash
            let mut plunge = SfxVoice::reset_common(
                0.38 + 0.22 * intensity,
                0.004,
                0.48 + 0.34 * intensity,
                self.rng.range(-0.18, 0.18),
                0.78,
                sr,
            );
            plunge.tones[0] = TonePartial {
                freq_start: (150.0 - 25.0 * intensity) * pitch,
                freq_end: 48.0 * pitch,
                pitch_decay: 22.0,
                amp: 0.56,
                decay_rate: 12.5,
                ..TonePartial::default()
            };
            plunge.tones[1] = TonePartial {
                freq_start: 240.0 * pitch,
                freq_end: 610.0 * pitch,
                pitch_decay: 14.0,
                amp: 0.26,
                decay_rate: 12.0,
                delay_samples: (0.015 * sr) as u32,
                ..TonePartial::default()
            };
            plunge.body_amp = 0.62;
            plunge.body_decay_rate = 13.0;
            plunge.body_cutoff_hz = 340.0;
            plunge.noise_amp = 0.78;
            plunge.noise_decay_rate = 7.8 - 2.2 * intensity;
            plunge.noise_cutoff_start = 2300.0 * pitch;
            plunge.noise_cutoff_end = 360.0;
            plunge.noise_q = 0.85;
            plunge.noise_pink_mix = 0.58;
            plunge.noise_mode = NoiseFilterMode::Band;
            self.alloc_voice(plunge);

            // Voice 2: sparkling cascading filtered droplet bubbles!
            let mut bubbles = SfxVoice::reset_common(
                0.44 + 0.18 * intensity,
                0.006,
                0.36 + 0.24 * intensity,
                self.rng.range(-0.35, 0.35),
                0.85,
                sr,
            );
            bubbles.tones[0] = TonePartial {
                freq_start: 330.0 * pitch,
                freq_end: 940.0 * pitch,
                pitch_decay: 16.0,
                amp: 0.34,
                decay_rate: 14.0,
                delay_samples: (0.024 * sr) as u32,
                ..TonePartial::default()
            };
            bubbles.tones[1] = TonePartial {
                freq_start: 510.0 * pitch,
                freq_end: 1320.0 * pitch,
                pitch_decay: 18.0,
                amp: 0.28,
                decay_rate: 15.0,
                delay_samples: (0.068 * sr) as u32,
                ..TonePartial::default()
            };
            bubbles.tones[2] = TonePartial {
                freq_start: 740.0 * pitch,
                freq_end: 1680.0 * pitch,
                pitch_decay: 20.0,
                amp: 0.22,
                decay_rate: 16.5,
                delay_samples: (0.120 * sr) as u32,
                ..TonePartial::default()
            };
            bubbles.tex_amp = 0.62;
            bubbles.tex_delay_samples = (0.018 * sr) as u32;
            bubbles.tex_decay_rate = 8.5;
            bubbles.tex_cutoff_start = 3400.0 * pitch;
            bubbles.tex_cutoff_end = 1250.0;
            bubbles.tex_q = 1.2;
            bubbles.tex_pink_mix = 0.30;
            bubbles.tex_mode = NoiseFilterMode::Band;
            bubbles.tex_grain_hz = 38.0;
            bubbles.tex_grain_depth = 0.45;
            self.alloc_voice(bubbles);
        } else {
            // Exiting / surfacing out of water: airy rising spray + sparkling falling drips
            let mut exit = SfxVoice::reset_common(
                0.34 + 0.14 * intensity,
                0.008,
                0.42 + 0.28 * intensity,
                self.rng.range(-0.22, 0.22),
                0.72,
                sr,
            );
            exit.tones[0] = TonePartial {
                freq_start: 280.0 * pitch,
                freq_end: 780.0 * pitch,
                pitch_decay: 18.0,
                amp: 0.24,
                decay_rate: 15.0,
                ..TonePartial::default()
            };
            exit.tones[1] = TonePartial {
                freq_start: 1120.0 * pitch,
                freq_end: 620.0 * pitch,
                pitch_decay: 24.0,
                amp: 0.22,
                decay_rate: 18.0,
                delay_samples: (0.045 * sr) as u32,
                ..TonePartial::default()
            };
            exit.tones[2] = TonePartial {
                freq_start: 1560.0 * pitch,
                freq_end: 940.0 * pitch,
                pitch_decay: 26.0,
                amp: 0.18,
                decay_rate: 20.0,
                delay_samples: (0.095 * sr) as u32,
                ..TonePartial::default()
            };
            exit.noise_amp = 0.72;
            exit.noise_decay_rate = 9.5;
            exit.noise_cutoff_start = 620.0 * pitch;
            exit.noise_cutoff_end = 2650.0 * pitch;
            exit.noise_q = 1.0;
            exit.noise_pink_mix = 0.50;
            exit.noise_mode = NoiseFilterMode::Band;
            exit.tex_amp = 0.56;
            exit.tex_delay_samples = (0.032 * sr) as u32;
            exit.tex_decay_rate = 10.0;
            exit.tex_cutoff_start = 3600.0 * pitch;
            exit.tex_cutoff_end = 1650.0;
            exit.tex_q = 1.25;
            exit.tex_mode = NoiseFilterMode::High;
            exit.tex_grain_hz = 46.0;
            exit.tex_grain_depth = 0.50;
            self.alloc_voice(exit);
        }
    }

    fn trigger_grapple(&mut self, latched: bool) {
        let sr = self.sample_rate;
        if latched {
            // Metallic hook latch + taut rope twang
            let mut v = SfxVoice::reset_common(0.24, 0.001, 0.62, 0.0, 0.80, sr);
            v.tones[0] = TonePartial {
                freq_start: 165.0,
                freq_end: 235.0,
                amp: 0.52,
                decay_rate: 15.0,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 780.0,
                freq_end: 770.0,
                amp: 0.40,
                decay_rate: 16.0,
                fm_ratio: 2.71,
                fm_index: 0.72,
                ..TonePartial::default()
            };
            v.tones[2] = TonePartial {
                freq_start: 1640.0,
                freq_end: 1620.0,
                amp: 0.26,
                decay_rate: 24.0,
                ..TonePartial::default()
            };
            v.noise_amp = 0.35;
            v.noise_decay_rate = 42.0;
            v.noise_cutoff_start = 3200.0;
            v.noise_cutoff_end = 1400.0;
            v.noise_q = 1.5;
            v.noise_mode = NoiseFilterMode::Band;
            self.alloc_voice(v);
        } else {
            // Zippy grapple cast / cable launch whoosh
            let mut v = SfxVoice::reset_common(0.22, 0.004, 0.58, 0.0, 0.60, sr);
            v.tones[0] = TonePartial {
                freq_start: 280.0,
                freq_end: 1240.0,
                amp: 0.44,
                decay_rate: 11.0,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 560.0,
                freq_end: 1960.0,
                amp: 0.24,
                decay_rate: 14.0,
                ..TonePartial::default()
            };
            v.noise_amp = 0.72;
            v.noise_decay_rate = 10.5;
            v.noise_cutoff_start = 750.0;
            v.noise_cutoff_end = 3600.0;
            v.noise_q = 1.7;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 52.0;
            v.rumble_depth = 0.30;
            self.alloc_voice(v);
        }
    }

    fn trigger_grapple_detach(&mut self) {
        let sr = self.sample_rate;
        let pitch = self.rng.range(0.96, 1.05);
        // Crisp short metallic retract click & spring seat (distinct from launch whoosh!)
        let mut v = SfxVoice::reset_common(0.11, 0.001, 0.54, 0.0, 0.55, sr);
        v.tones[0] = TonePartial {
            freq_start: 1480.0 * pitch,
            freq_end: 620.0 * pitch,
            amp: 0.48,
            decay_rate: 44.0,
            ..TonePartial::default()
        };
        v.tones[1] = TonePartial {
            freq_start: 2350.0 * pitch,
            freq_end: 1120.0 * pitch,
            amp: 0.30,
            decay_rate: 56.0,
            fm_ratio: 2.42,
            fm_index: 0.36,
            ..TonePartial::default()
        };
        v.tones[2] = TonePartial {
            freq_start: 320.0 * pitch,
            freq_end: 175.0 * pitch,
            amp: 0.24,
            decay_rate: 40.0,
            ..TonePartial::default()
        };
        v.noise_amp = 0.26;
        v.noise_decay_rate = 62.0;
        v.noise_cutoff_start = 3800.0;
        v.noise_cutoff_end = 1500.0;
        v.noise_q = 1.8;
        v.noise_mode = NoiseFilterMode::Band;
        self.alloc_voice(v);
    }

    fn trigger_void_rescue(&mut self) {
        let sr = self.sample_rate;
        // Airy uplifting stereo wind swell + gentle celestial ascending fifth shimmer.
        for &(pan, detune) in &[(-0.38_f32, 0.997_f32), (0.38_f32, 1.003_f32)] {
            let mut v = SfxVoice::reset_common(1.05, 0.075, 0.54, pan, 0.92, sr);
            v.tones[0] = TonePartial {
                freq_start: 293.66 * detune,
                freq_end: 440.00 * detune,
                amp: 0.34,
                decay_rate: 2.2,
                ..TonePartial::default()
            };
            v.tones[1] = TonePartial {
                freq_start: 440.00 * detune,
                freq_end: 659.25 * detune,
                amp: 0.26,
                decay_rate: 2.5,
                fm_ratio: 2.0,
                fm_index: 0.18,
                ..TonePartial::default()
            };
            v.tones[2] = TonePartial {
                freq_start: 659.25 * detune,
                freq_end: 880.00 * detune,
                amp: 0.16,
                decay_rate: 2.8,
                ..TonePartial::default()
            };
            v.noise_amp = 0.64;
            v.noise_decay_rate = 2.05;
            v.noise_cutoff_start = 360.0;
            v.noise_cutoff_end = 2250.0;
            v.noise_q = 1.55;
            v.noise_pink_mix = 0.65;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 4.2;
            v.rumble_depth = 0.16;
            self.alloc_voice(v);
        }
    }

    fn trigger_portal_travel(&mut self, target: DimensionId) {
        let sr = self.sample_rate;
        let (chord_start, chord_end, cut_start, cut_end) = match target {
            DimensionId::Aetherium => (
                [261.63, 392.00, 587.33], // Rising bright Lydian shimmer
                [349.23, 523.25, 783.99],
                500.0,
                3200.0,
            ),
            DimensionId::Umbra => (
                [146.83, 220.00, 311.13], // Deep descending obsidian resonance
                [73.42, 110.00, 293.66],
                1800.0,
                260.0,
            ),
            DimensionId::Overworld => (
                [196.00, 293.66, 440.00], // Warm grounding major-9th resolve
                [261.63, 329.63, 523.25],
                420.0,
                1900.0,
            ),
        };

        // Layered stereo pair for wide majestic portal sweep.
        for &(pan, detune) in &[(-0.45_f32, 0.996_f32), (0.45_f32, 1.004_f32)] {
            let mut v = SfxVoice::reset_common(1.45, 0.12, 0.56, pan, 1.0, sr);
            for i in 0..3 {
                v.tones[i] = TonePartial {
                    freq_start: chord_start[i] * detune,
                    freq_end: chord_end[i] * detune,
                    amp: [0.44, 0.34, 0.24][i],
                    decay_rate: 1.65 + (i as f32) * 0.25,
                    fm_ratio: 2.0,
                    fm_index: 0.32,
                    ..TonePartial::default()
                };
            }
            v.noise_amp = 0.42;
            v.noise_decay_rate = 1.9;
            v.noise_cutoff_start = cut_start;
            v.noise_cutoff_end = cut_end;
            v.noise_q = 2.1;
            v.noise_pink_mix = 0.60;
            v.noise_mode = NoiseFilterMode::Band;
            v.rumble_hz = 5.5;
            v.rumble_depth = 0.22;
            self.alloc_voice(v);
        }
    }

    fn trigger_thunder(&mut self, distance_01: f32) {
        let sr = self.sample_rate;
        let dist = sanitize_f32(distance_01, 0.5, 0.0, 1.0);
        let proximity = 1.0 - dist;
        let duration = 2.1 + 1.2 * dist;
        let attack = 0.006 + 0.14 * dist;
        let gain = 0.42 + 0.52 * proximity;

        // Deep low-passed rolling rumble
        let mut rumble = SfxVoice::reset_common(
            duration,
            attack,
            gain,
            self.rng.range(-0.35, 0.35),
            0.90,
            sr,
        );
        rumble.tones[0] = TonePartial {
            freq_start: 68.0 - 22.0 * dist,
            freq_end: 30.0,
            amp: 0.58 * (0.5 + 0.5 * proximity),
            decay_rate: 1.35 - 0.35 * dist,
            ..TonePartial::default()
        };
        rumble.tones[1] = TonePartial {
            freq_start: 112.0 - 38.0 * dist,
            freq_end: 42.0,
            amp: 0.34 * proximity,
            decay_rate: 2.2,
            ..TonePartial::default()
        };
        rumble.noise_amp = 0.95;
        rumble.noise_decay_rate = 1.05 - 0.25 * dist;
        rumble.noise_cutoff_start = 520.0 * proximity + 150.0;
        rumble.noise_cutoff_end = 75.0;
        rumble.noise_q = 0.85;
        rumble.noise_pink_mix = 0.50;
        rumble.noise_mode = NoiseFilterMode::Low;
        rumble.rumble_hz = 3.2 + 2.4 * proximity;
        rumble.rumble_depth = 0.45;
        self.alloc_voice(rumble);

        // Close lightning strike adds a sharp initial atmospheric crack.
        if proximity > 0.35 {
            let mut crack = SfxVoice::reset_common(
                0.38,
                0.001,
                0.60 * proximity,
                self.rng.range(-0.25, 0.25),
                0.95,
                sr,
            );
            crack.noise_amp = 0.92;
            crack.noise_decay_rate = 9.5;
            crack.noise_cutoff_start = 2600.0 * proximity + 600.0;
            crack.noise_cutoff_end = 180.0;
            crack.noise_q = 0.9;
            crack.noise_mode = NoiseFilterMode::Low;
            self.alloc_voice(crack);
        }
    }
}

#[inline]
fn wrap_phase(p: f32) -> f32 {
    p - p.floor()
}

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 || !x.is_finite() {
        0.0
    } else {
        x
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    (x * 1.15).tanh().clamp(-1.0, 1.0)
}

#[inline]
fn sanitize_f32(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    use super::*;

    // Thread-local allocation counter used exclusively inside `vox-audio` unit tests to prove
    // zero heap allocations inside `apply_command` and `render_stereo`.
    struct CountingAlloc;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = TRACKING.try_with(|flag| {
                if flag.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let _ = TRACKING.try_with(|flag| {
                if flag.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static TEST_ALLOC: CountingAlloc = CountingAlloc;

    fn count_allocations<F: FnOnce()>(f: F) -> usize {
        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        f();
        TRACKING.with(|t| t.set(false));
        ALLOC_COUNT.with(|c| c.get())
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    fn zero_crossing_rate(stereo: &[f32]) -> f32 {
        let mut crossings = 0usize;
        let mut prev = 0.0f32;
        let mut count = 0usize;
        for frame in stereo.as_chunks::<2>().0 {
            let s = frame[0];
            if count > 0 && ((prev < 0.0 && s >= 0.0) || (prev >= 0.0 && s < 0.0)) {
                crossings += 1;
            }
            prev = s;
            count += 1;
        }
        if count <= 1 {
            0.0
        } else {
            crossings as f32 / (count - 1) as f32
        }
    }

    /// Rough high-frequency energy metric (`mean(|x[n] - x[n-1]|^2)`) to quantify low-pass attenuation.
    fn high_freq_diff_rms(stereo: &[f32]) -> f32 {
        let frames = stereo.as_chunks::<2>().0;
        if frames.len() < 2 {
            return 0.0;
        }
        let mut sum_sq = 0.0f64;
        for i in 1..frames.len() {
            let dl = (frames[i][0] - frames[i - 1][0]) as f64;
            let dr = (frames[i][1] - frames[i - 1][1]) as f64;
            sum_sq += 0.5 * (dl * dl + dr * dr);
        }
        (sum_sq / (frames.len() - 1) as f64).sqrt() as f32
    }

    fn assert_valid_pcm(buf: &[f32]) {
        for (i, &s) in buf.iter().enumerate() {
            assert!(s.is_finite(), "non-finite PCM sample at {i}: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "clipping PCM sample at {i}: {s}"
            );
        }
    }

    #[test]
    fn offline_render_produces_finite_non_clipping_distinct_music_per_dimension() {
        let sr = 48_000u32;
        let frames = 48_000usize; // 1.0 second stereo

        let mut buffers = Vec::new();
        for dim in DimensionId::ALL {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(AudioSettings {
                master_volume: 0.85,
                music_volume: 0.90,
                sfx_volume: 0.0,
                ambient_volume: 0.0,
                muted: false,
            }));
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: dim,
                weather: WeatherState::default(),
                acoustic: AcousticEnvironment::default(),
                time_of_day: 11.0,
            });
            let mut buf = vec![0.0f32; frames * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);

            let energy = rms(&buf);
            assert!(
                energy > 0.01,
                "{dim:?} music should have audible RMS energy, got {energy}"
            );
            buffers.push((dim, buf));
        }

        // Verify every pair of dimensions produces distinct stereo audio.
        for i in 0..buffers.len() {
            for j in (i + 1)..buffers.len() {
                let diff_sq: f64 = buffers[i]
                    .1
                    .iter()
                    .zip(&buffers[j].1)
                    .map(|(&a, &b)| {
                        let d = (a - b) as f64;
                        d * d
                    })
                    .sum();
                let diff_rms = (diff_sq / buffers[i].1.len() as f64).sqrt();
                assert!(
                    diff_rms > 0.02,
                    "{:?} and {:?} music buffers were too similar (diff_rms={diff_rms})",
                    buffers[i].0,
                    buffers[j].0
                );
            }
        }

        // Aetherium (bright Lydian celesta + harp + choir) should have higher zero-crossing rate than Umbra (deep bowed cello + sub-drone).
        let zcr_aether = zero_crossing_rate(&buffers[DimensionId::Aetherium.index()].1);
        let zcr_umbra = zero_crossing_rate(&buffers[DimensionId::Umbra.index()].1);
        assert!(
            zcr_aether > zcr_umbra,
            "Aetherium ZCR ({zcr_aether}) should exceed Umbra ZCR ({zcr_umbra})"
        );
    }

    #[test]
    fn karplus_strong_plucked_string_produces_nonzero_smoothly_decaying_energy() {
        for &sr in &[44_100.0_f32, 48_000.0_f32, 96_000.0_f32] {
            let mut string = PluckedString::default();
            let mut rng = XorShift64::new(0x1234_5678_9ABC_DEF0);
            string.pluck(
                PluckParams {
                    dimension: DimensionId::Overworld,
                    freq_hz: 261.63, // Middle C4
                    velocity: 0.85,
                    brightness: 0.65,
                    damping: 0.26,
                    decay_secs: 2.2,
                    pan: 0.15,
                    body_freq_hz: 245.0,
                },
                sr,
                &mut rng,
            );
            assert!(string.is_active());

            let total_frames = (sr * 2.5) as usize;
            let mut out = vec![0.0f32; total_frames * 2];
            for frame in out.as_chunks_mut::<2>().0 {
                let (l, r) = string.sample(sr);
                assert!(l.is_finite() && r.is_finite());
                frame[0] = l;
                frame[1] = r;
            }
            assert_valid_pcm(&out);

            let early_end = (sr * 0.25) as usize * 2;
            let mid_start = (sr * 0.80) as usize * 2;
            let mid_end = (sr * 1.20) as usize * 2;
            let late_start = (sr * 2.00) as usize * 2;
            let early_rms = rms(&out[..early_end]);
            let mid_rms = rms(&out[mid_start..mid_end]);
            let late_rms = rms(&out[late_start..]);

            assert!(
                early_rms > 0.015,
                "Karplus-Strong early pluck energy too low at {sr}Hz: {early_rms}"
            );
            assert!(
                early_rms > mid_rms && mid_rms > late_rms,
                "Karplus-Strong string should decay monotonically at {sr}Hz: early={early_rms}, mid={mid_rms}, late={late_rms}"
            );
            assert!(
                late_rms < early_rms * 0.35,
                "Karplus-Strong string did not damp cleanly by 2.0s at {sr}Hz: early={early_rms}, late={late_rms}"
            );
        }
    }

    #[test]
    fn overworld_day_and_night_composed_music_differ_and_stay_bounded() {
        let sr = 48_000u32;
        let frames = 96_000usize; // 2.0 seconds stereo
        let music_only = AudioSettings {
            master_volume: 0.85,
            music_volume: 0.90,
            sfx_volume: 0.0,
            ambient_volume: 0.0,
            muted: false,
        };

        let mut day_synth = SynthState::new(sr);
        day_synth.apply_command(AudioCommand::SetSettings(music_only.clone()));
        day_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment::default(),
            time_of_day: 12.0,
        });
        let mut day_buf = vec![0.0f32; frames * 2];
        day_synth.render_stereo(&mut day_buf);
        assert_valid_pcm(&day_buf);

        let mut night_synth = SynthState::new(sr);
        night_synth.apply_command(AudioCommand::SetSettings(music_only));
        night_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment::default(),
            time_of_day: 1.5,
        });
        let mut night_buf = vec![0.0f32; frames * 2];
        night_synth.render_stereo(&mut night_buf);
        assert_valid_pcm(&night_buf);

        let day_rms = rms(&day_buf);
        let night_rms = rms(&night_buf);
        assert!(day_rms > 0.02, "Overworld day music RMS too low: {day_rms}");
        assert!(
            night_rms > 0.01,
            "Overworld night lullaby music RMS too low: {night_rms}"
        );
        // Night lullaby should be hushed/warmer than bright daytime pastoral piano + harp.
        assert!(
            day_rms > night_rms,
            "daytime Overworld ({day_rms}) should be fuller than hushed night lullaby ({night_rms})"
        );
    }

    #[test]
    fn music_engine_plays_composed_phrases_and_enters_natural_breathing_rests() {
        let sr = 48_000u32;
        let mut synth = SynthState::new(sr);
        synth.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 0.85,
            music_volume: 0.90,
            sfx_volume: 0.0,
            ambient_volume: 0.0,
            muted: false,
        }));
        synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment::default(),
            time_of_day: 10.5,
        });

        // Render 8 seconds in 0.25s chunks and observe both active piano/harp voices and entry
        // into the 5–10s natural breathing rest once the opening 6-note motif finishes.
        let mut chunk = vec![0.0f32; 12_000 * 2];
        let mut saw_felt_piano = false;
        let mut saw_plucked_harp = false;
        let mut saw_breathing_rest = false;
        let mut observed_rest_secs = 0.0f32;

        for _ in 0..32 {
            synth.render_stereo(&mut chunk);
            assert_valid_pcm(&chunk);
            if synth
                .music
                .notes
                .iter()
                .any(|n| n.active && n.kind == InstrumentKind::FeltPiano)
            {
                saw_felt_piano = true;
            }
            if synth.music.plucked.iter().any(PluckedString::is_active) {
                saw_plucked_harp = true;
            }
            if synth.music.phrases[0].in_rest && !saw_breathing_rest {
                saw_breathing_rest = true;
                observed_rest_secs = synth.music.phrases[0].note_timer;
            }
        }

        assert!(saw_felt_piano, "Overworld Day must play Felt Piano notes");
        assert!(
            saw_plucked_harp,
            "Overworld Day must play Karplus-Strong PluckedString harp arpeggios"
        );
        assert!(
            saw_breathing_rest,
            "Overworld music should enter a natural breathing rest after its opening phrase"
        );
        assert!(
            (4.5..=10.5).contains(&observed_rest_secs),
            "breathing rest duration should be ~5–10s, got {observed_rest_secs}s"
        );
    }

    #[test]
    fn underwater_lowpass_strongly_attenuates_high_frequencies_and_adds_hydrophone_rumble() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // Compare dry vs underwater on a crisp bright glass break SFX.
        let mut dry_synth = SynthState::new(sr);
        dry_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        dry_synth.apply_command(AudioCommand::SetUnderwater(false));
        assert!(!dry_synth.is_underwater());
        dry_synth.apply_command(AudioCommand::PlayBlockBreak(SurfaceSoundKind::Glass));

        let mut uw_synth = SynthState::new(sr);
        uw_synth.apply_command(AudioCommand::SetSettings(sfx_only));
        uw_synth.apply_command(AudioCommand::SetUnderwater(true));
        assert!(uw_synth.is_underwater());
        uw_synth.apply_command(AudioCommand::PlayBlockBreak(SurfaceSoundKind::Glass));

        let mut dry_buf = vec![0.0f32; 14_400 * 2]; // 300ms
        let mut uw_buf = vec![0.0f32; 14_400 * 2];
        dry_synth.render_stereo(&mut dry_buf);
        uw_synth.render_stereo(&mut uw_buf);
        assert_valid_pcm(&dry_buf);
        assert_valid_pcm(&uw_buf);

        let dry_hf = high_freq_diff_rms(&dry_buf);
        let uw_hf = high_freq_diff_rms(&uw_buf);
        let dry_zcr = zero_crossing_rate(&dry_buf);
        let uw_zcr = zero_crossing_rate(&uw_buf);

        assert!(
            uw_hf < dry_hf * 0.20,
            "underwater 380Hz LP should strongly attenuate high-freq energy: dry_hf={dry_hf}, uw_hf={uw_hf}"
        );
        assert!(
            uw_zcr < dry_zcr * 0.45,
            "underwater LP should strongly lower zero-crossing rate: dry_zcr={dry_zcr}, uw_zcr={uw_zcr}"
        );

        // Verify subtle deep hydrophone aquatic rumble is active when submerged with ambience on.
        let mut hydro = SynthState::new(sr);
        hydro.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        }));
        hydro.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Clear,
                intensity: 0.0,
                wind_strength: 0.0,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 12.0,
        });
        hydro.apply_command(AudioCommand::SetUnderwater(true));
        let mut hydro_buf = vec![0.0f32; 24_000 * 2];
        hydro.render_stereo(&mut hydro_buf);
        assert_valid_pcm(&hydro_buf);
        let hydro_rms = rms(&hydro_buf);
        let hydro_zcr = zero_crossing_rate(&hydro_buf);
        assert!(
            hydro_rms > 0.002,
            "submerged hydrophone aquatic rumble should be audible, got {hydro_rms}"
        );
        assert!(
            hydro_zcr < 0.04,
            "hydrophone rumble should be deep low-frequency, got ZCR={hydro_zcr}"
        );
    }

    #[test]
    fn nature_ecology_birdsong_crickets_and_leaf_breeze_respect_time_weather_and_caves() {
        let sr = 48_000u32;
        let amb_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        };
        let clear_calm = WeatherState {
            kind: WeatherKind::Clear,
            intensity: 0.0,
            wind_strength: 0.35,
            ..WeatherState::default()
        };

        // 1. Overworld Clear Day, open sky -> active woodland songbirds + leaf breeze!
        let mut day_forest = SynthState::new(sr);
        day_forest.apply_command(AudioCommand::SetSettings(amb_only.clone()));
        day_forest.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: clear_calm,
            acoustic: AcousticEnvironment::default(),
            time_of_day: 10.0,
        });
        let mut day_buf = vec![0.0f32; 48_000 * 2]; // 1.0s (first bird triggers at ~0.18s)
        day_forest.render_stereo(&mut day_buf);
        assert_valid_pcm(&day_buf);
        let day_rms = rms(&day_buf);
        assert!(
            day_rms > 0.005,
            "clear daytime open Overworld should produce woodland birdsong & leaf breeze, got {day_rms}"
        );

        // 2. Deep stone cave at noon -> songbirds & leaf breeze silenced/damped!
        let mut cave = SynthState::new(sr);
        cave.apply_command(AudioCommand::SetSettings(amb_only.clone()));
        cave.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: clear_calm,
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.95,
                reverb_decay_secs: 2.4,
            },
            time_of_day: 10.0,
        });
        let mut cave_buf = vec![0.0f32; 48_000 * 2];
        cave.render_stereo(&mut cave_buf);
        assert_valid_pcm(&cave_buf);
        assert!(
            cave.weather_synth.bird_env_gain < 0.001,
            "songbirds must be silenced inside deep caves, got {}",
            cave.weather_synth.bird_env_gain
        );
        assert!(
            cave.weather_synth.leaf_gain < 0.001,
            "leaf breeze must be damped inside deep caves, got {}",
            cave.weather_synth.leaf_gain
        );

        // 3. Rainy day -> songbirds & crickets silenced!
        let mut rainy = SynthState::new(sr);
        rainy.apply_command(AudioCommand::SetSettings(amb_only.clone()));
        rainy.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Rain,
                intensity: 0.85,
                wind_strength: 0.5,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 10.0,
        });
        assert!(rainy.weather_synth.bird_env_gain < 1e-5);
        assert!(rainy.weather_synth.cricket_env_gain < 1e-5);

        // 4. Clear Night, open sky -> evening crickets active and songbirds silenced!
        let mut night = SynthState::new(sr);
        night.apply_command(AudioCommand::SetSettings(amb_only));
        night.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Clear,
                intensity: 0.0,
                wind_strength: 0.0,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 23.0,
        });
        assert!(night.weather_synth.bird_env_gain < 1e-5);
        assert!(night.weather_synth.cricket_env_gain > 0.9);
        let mut night_buf = vec![0.0f32; 48_000 * 2];
        night.render_stereo(&mut night_buf);
        assert_valid_pcm(&night_buf);
        assert!(
            rms(&night_buf) > 0.0015,
            "clear night open Overworld should have audible gentle crickets & breeze, got {}",
            rms(&night_buf)
        );
    }

    #[test]
    fn new_gameplay_foley_sfx_produce_distinct_responsive_non_clipping_audio() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // 1. PlayJump
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayJump);
            let mut buf = vec![0.0f32; 8_000 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.008, "play_jump RMS too low: {}", rms(&buf));
        }

        // 2. PlayLand scales clearly with impact_speed across surfaces
        {
            let mut soft_land = SynthState::new(sr);
            soft_land.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            soft_land.apply_command(AudioCommand::PlayLand {
                surface: SurfaceSoundKind::Stone,
                impact_speed: 2.5,
            });
            let mut soft_buf = vec![0.0f32; 12_000 * 2];
            soft_land.render_stereo(&mut soft_buf);
            assert_valid_pcm(&soft_buf);

            let mut hard_land = SynthState::new(sr);
            hard_land.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            hard_land.apply_command(AudioCommand::PlayLand {
                surface: SurfaceSoundKind::Stone,
                impact_speed: 15.0,
            });
            let mut hard_buf = vec![0.0f32; 12_000 * 2];
            hard_land.render_stereo(&mut hard_buf);
            assert_valid_pcm(&hard_buf);

            assert!(
                rms(&hard_buf) > rms(&soft_buf) * 1.4,
                "heavy landing ({}) should exceed soft hop ({})",
                rms(&hard_buf),
                rms(&soft_buf)
            );

            // Verify PlayLand and PlayMineHit across every SurfaceSoundKind stay finite & active.
            for surface in [
                SurfaceSoundKind::Grass,
                SurfaceSoundKind::Stone,
                SurfaceSoundKind::Wood,
                SurfaceSoundKind::Sand,
                SurfaceSoundKind::Snow,
                SurfaceSoundKind::Water,
                SurfaceSoundKind::Crystal,
                SurfaceSoundKind::Glass,
                SurfaceSoundKind::Metal,
            ] {
                let mut s = SynthState::new(sr);
                s.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
                s.apply_command(AudioCommand::PlayLand {
                    surface,
                    impact_speed: 8.5,
                });
                let mut b = vec![0.0f32; 6_000 * 2];
                s.render_stereo(&mut b);
                assert_valid_pcm(&b);
                assert!(rms(&b) > 0.008, "PlayLand({surface:?}) too quiet");

                let mut m = SynthState::new(sr);
                m.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
                m.apply_command(AudioCommand::PlayMineHit {
                    surface,
                    progress_01: 0.5,
                });
                let mut mb = vec![0.0f32; 4_800 * 2];
                m.render_stereo(&mut mb);
                assert_valid_pcm(&mb);
                assert!(rms(&mb) > 0.008, "PlayMineHit({surface:?}) too quiet");
            }
        }

        // 3. PlayMantle (ledge grab + delayed hoist rustle)
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayMantle);
            assert_eq!(synth.active_voice_count(), 2);
            let mut buf = vec![0.0f32; 14_400 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.01, "play_mantle RMS too low: {}", rms(&buf));
        }

        // 4. PlayMineHit rises gently in pitch as progress_01 increases from 0.0 -> 1.0
        {
            let mut early_hit = SynthState::new(sr);
            early_hit.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            early_hit.apply_command(AudioCommand::PlayMineHit {
                surface: SurfaceSoundKind::Stone,
                progress_01: 0.0,
            });
            let mut early_buf = vec![0.0f32; 6_400 * 2];
            early_hit.render_stereo(&mut early_buf);
            assert_valid_pcm(&early_buf);

            let mut late_hit = SynthState::new(sr);
            late_hit.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            late_hit.apply_command(AudioCommand::PlayMineHit {
                surface: SurfaceSoundKind::Stone,
                progress_01: 0.95,
            });
            let mut late_buf = vec![0.0f32; 6_400 * 2];
            late_hit.render_stereo(&mut late_buf);
            assert_valid_pcm(&late_buf);

            assert!(rms(&early_buf) > 0.01 && rms(&late_buf) > 0.01);
            let zcr_early = zero_crossing_rate(&early_buf);
            let zcr_late = zero_crossing_rate(&late_buf);
            assert!(
                zcr_late > zcr_early,
                "mine hit pitch/ZCR should rise with progress: early={zcr_early}, late={zcr_late}"
            );
        }

        // 5. PlayWaterSplash (entering vs exiting distinct, both finite & energetic)
        {
            let mut plunge = SynthState::new(sr);
            plunge.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            plunge.apply_command(AudioCommand::PlayWaterSplash {
                entering: true,
                speed: 9.5,
            });
            let mut plunge_buf = vec![0.0f32; 24_000 * 2];
            plunge.render_stereo(&mut plunge_buf);
            assert_valid_pcm(&plunge_buf);

            let mut exit = SynthState::new(sr);
            exit.apply_command(AudioCommand::SetSettings(sfx_only));
            exit.apply_command(AudioCommand::PlayWaterSplash {
                entering: false,
                speed: 5.5,
            });
            let mut exit_buf = vec![0.0f32; 24_000 * 2];
            exit.render_stereo(&mut exit_buf);
            assert_valid_pcm(&exit_buf);

            assert!(rms(&plunge_buf) > 0.015, "water plunge RMS too low");
            assert!(rms(&exit_buf) > 0.010, "water exit splash RMS too low");
            // Entering plunge has heavier low-end body than lighter airy surface exit spray.
            assert!(
                zero_crossing_rate(&exit_buf) > zero_crossing_rate(&plunge_buf),
                "water exit spray should sound airier/higher ZCR than deep plunge"
            );
        }
    }

    #[test]
    fn realtime_render_and_commands_perform_zero_heap_allocations() {
        let mut synth = SynthState::new(48_000);
        let mut buf = [0.0f32; 512 * 2]; // stack buffer

        let allocs = count_allocations(|| {
            synth.apply_command(AudioCommand::SetSettings(AudioSettings {
                master_volume: 0.85,
                music_volume: 0.90,
                sfx_volume: 0.85,
                ambient_volume: 0.85,
                muted: false,
            }));
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: DimensionId::Overworld,
                weather: WeatherState {
                    kind: WeatherKind::Clear,
                    intensity: 0.0,
                    wind_strength: 0.6,
                    ..WeatherState::default()
                },
                acoustic: AcousticEnvironment {
                    cave_enclosure: 0.35,
                    reverb_decay_secs: 0.8,
                },
                time_of_day: 10.5,
            });
            synth.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Grass));
            synth.apply_command(AudioCommand::PlayJump);
            synth.apply_command(AudioCommand::PlayLand {
                surface: SurfaceSoundKind::Stone,
                impact_speed: 9.0,
            });
            synth.apply_command(AudioCommand::PlayMantle);
            synth.apply_command(AudioCommand::PlayMineHit {
                surface: SurfaceSoundKind::Wood,
                progress_01: 0.5,
            });
            synth.apply_command(AudioCommand::PlayWaterSplash {
                entering: true,
                speed: 8.0,
            });
            synth.apply_command(AudioCommand::SetUnderwater(true));
            for _ in 0..8 {
                synth.render_stereo(&mut buf);
            }
            synth.apply_command(AudioCommand::SetUnderwater(false));
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: DimensionId::Aetherium,
                weather: WeatherState::default(),
                acoustic: AcousticEnvironment::default(),
                time_of_day: 14.0,
            });
            for _ in 0..8 {
                synth.render_stereo(&mut buf);
            }
        });

        assert_valid_pcm(&buf);
        assert_eq!(
            allocs, 0,
            "real-time audio callback and command handling must perform ZERO heap allocations, observed {allocs}"
        );
    }

    #[test]
    fn sfx_footsteps_thunder_portal_grapple_produce_active_energy_and_respect_limiter() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // Every surface footstep produces active non-clipping energy.
        let surfaces = [
            SurfaceSoundKind::Stone,
            SurfaceSoundKind::Grass,
            SurfaceSoundKind::Wood,
            SurfaceSoundKind::Sand,
            SurfaceSoundKind::Snow,
            SurfaceSoundKind::Water,
            SurfaceSoundKind::Crystal,
            SurfaceSoundKind::Glass,
            SurfaceSoundKind::Metal,
        ];
        for surface in surfaces {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayFootstep(surface));
            assert_eq!(synth.active_voice_count(), 1);
            let mut buf = vec![0.0f32; 4800 * 2]; // 100ms
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(
                rms(&buf) > 0.005,
                "footstep for {surface:?} produced near-silent RMS {}",
                rms(&buf)
            );
        }

        // Thunder produces substantial rolling energy and never clips even when stacked.
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.1 });
            synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.0 });
            let mut buf = vec![0.0f32; 24_000 * 2]; // 500ms
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.03, "thunder RMS too low: {}", rms(&buf));
        }

        // Portal travel chord sweep produces stereo energy across all targets.
        for target in DimensionId::ALL {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
            synth.apply_command(AudioCommand::PlayPortalTravel(target));
            let mut buf = vec![0.0f32; 24_000 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(
                rms(&buf) > 0.02,
                "portal sweep for {target:?} RMS too low: {}",
                rms(&buf)
            );
        }

        // Voice pool stress: triggering > MAX_SFX_VOICES steals cleanly without panics or clipping.
        {
            let mut synth = SynthState::new(sr);
            synth.apply_command(AudioCommand::SetSettings(sfx_only));
            for i in 0..32 {
                synth.apply_command(AudioCommand::PlayBlockBreak(surfaces[i % surfaces.len()]));
                synth.apply_command(AudioCommand::PlayBlockPlace(
                    surfaces[(i + 1) % surfaces.len()],
                ));
                synth.apply_command(AudioCommand::PlayGrapple {
                    latched: i % 2 == 0,
                });
            }
            assert_eq!(synth.active_voice_count(), MAX_SFX_VOICES);
            let mut buf = vec![0.0f32; 12_000 * 2];
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            assert!(rms(&buf) > 0.05);
        }
    }

    #[test]
    fn muted_synth_renders_exact_silence() {
        let mut synth = SynthState::new(48_000);
        synth.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 1.0,
            music_volume: 1.0,
            sfx_volume: 1.0,
            ambient_volume: 1.0,
            muted: true,
        }));
        synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Aetherium,
            weather: WeatherState {
                kind: WeatherKind::Thunderstorm,
                intensity: 1.0,
                wind_strength: 1.5,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.9,
                reverb_decay_secs: 2.5,
            },
            time_of_day: 12.0,
        });
        synth.apply_command(AudioCommand::SetUnderwater(true));
        synth.apply_command(AudioCommand::PlayThunder { distance_01: 0.0 });
        synth.apply_command(AudioCommand::PlayPortalTravel(DimensionId::Umbra));

        let mut buf = vec![0.0f32; 24_000 * 2];
        synth.render_stereo(&mut buf);
        assert!(
            buf.iter().all(|&s| s == 0.0),
            "muted synth must output exact silence"
        );
    }

    #[test]
    fn cave_reverb_extends_sfx_tail_when_enclosed() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        let mut open_synth = SynthState::new(sr);
        open_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        open_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.0,
                reverb_decay_secs: 0.0,
            },
            time_of_day: 12.0,
        });
        open_synth.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut cave_synth = SynthState::new(sr);
        cave_synth.apply_command(AudioCommand::SetSettings(sfx_only));
        cave_synth.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: AcousticEnvironment {
                cave_enclosure: 0.95,
                reverb_decay_secs: 2.6,
            },
            time_of_day: 12.0,
        });
        cave_synth.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        // Render 0.6s; compare tail energy after the dry 115ms footstep finishes (200ms..600ms).
        let mut open_buf = vec![0.0f32; 28_800 * 2];
        let mut cave_buf = vec![0.0f32; 28_800 * 2];
        open_synth.render_stereo(&mut open_buf);
        cave_synth.render_stereo(&mut cave_buf);
        assert_valid_pcm(&open_buf);
        assert_valid_pcm(&cave_buf);

        let tail_start = 9_600 * 2; // 200ms
        let open_tail = rms(&open_buf[tail_start..]);
        let cave_tail = rms(&cave_buf[tail_start..]);
        assert!(
            cave_tail > open_tail * 2.5,
            "enclosed cave reverb tail ({cave_tail}) should strongly exceed open sky tail ({open_tail})"
        );
    }

    #[test]
    fn weather_rain_and_sandstorm_generate_distinct_ambient_energy() {
        let sr = 48_000u32;
        let amb_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        };

        let mut rain = SynthState::new(sr);
        rain.apply_command(AudioCommand::SetSettings(amb_only.clone()));
        rain.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Rain,
                intensity: 0.9,
                wind_strength: 0.6,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 14.0,
        });
        let mut rain_buf = vec![0.0f32; 24_000 * 2];
        rain.render_stereo(&mut rain_buf);
        assert_valid_pcm(&rain_buf);
        assert!(rms(&rain_buf) > 0.008, "rain ambience RMS too low");

        let mut storm = SynthState::new(sr);
        storm.apply_command(AudioCommand::SetSettings(amb_only));
        storm.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState {
                kind: WeatherKind::Sandstorm,
                intensity: 0.95,
                wind_strength: 1.6,
                ..WeatherState::default()
            },
            acoustic: AcousticEnvironment::default(),
            time_of_day: 14.0,
        });
        let mut storm_buf = vec![0.0f32; 24_000 * 2];
        storm.render_stereo(&mut storm_buf);
        assert_valid_pcm(&storm_buf);
        assert!(rms(&storm_buf) > 0.008, "sandstorm ambience RMS too low");
    }

    #[test]
    fn grapple_detach_and_void_rescue_produce_distinct_active_sfx() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };

        // Compare PlayGrappleDetach (crisp short retract click) vs PlayGrapple { latched: false } (launch whoosh).
        let mut detach_synth = SynthState::new(sr);
        detach_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        detach_synth.apply_command(AudioCommand::PlayGrappleDetach);
        assert_eq!(detach_synth.active_voice_count(), 1);
        let mut detach_buf = vec![0.0f32; 14_400 * 2]; // 300ms
        detach_synth.render_stereo(&mut detach_buf);
        assert_valid_pcm(&detach_buf);

        let mut launch_synth = SynthState::new(sr);
        launch_synth.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        launch_synth.apply_command(AudioCommand::PlayGrapple { latched: false });
        let mut launch_buf = vec![0.0f32; 14_400 * 2];
        launch_synth.render_stereo(&mut launch_buf);
        assert_valid_pcm(&launch_buf);

        // Detach should have crisp front-loaded click energy and be finished cleanly by 150ms..300ms.
        let detach_early_rms = rms(&detach_buf[..4_800 * 2]);
        let detach_late_rms = rms(&detach_buf[7_200 * 2..]);
        assert!(
            detach_early_rms > 0.02,
            "grapple detach click RMS too low: {detach_early_rms}"
        );
        assert!(
            detach_late_rms < detach_early_rms * 0.25,
            "grapple detach should be short & crisp (early={detach_early_rms}, late={detach_late_rms})"
        );
        let diff_sq: f64 = detach_buf
            .iter()
            .zip(&launch_buf)
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum();
        let diff_rms = (diff_sq / detach_buf.len() as f64).sqrt();
        assert!(
            diff_rms > 0.03,
            "grapple detach must be distinctly different from launch whoosh (diff_rms={diff_rms})"
        );

        // Void rescue swell produces lush uplifting stereo energy.
        let mut rescue_synth = SynthState::new(sr);
        rescue_synth.apply_command(AudioCommand::SetSettings(sfx_only));
        rescue_synth.apply_command(AudioCommand::PlayVoidRescue);
        assert_eq!(rescue_synth.active_voice_count(), 2);
        let mut rescue_buf = vec![0.0f32; 36_000 * 2]; // 750ms
        rescue_synth.render_stereo(&mut rescue_buf);
        assert_valid_pcm(&rescue_buf);
        assert!(
            rms(&rescue_buf) > 0.025,
            "void rescue swell RMS too low: {}",
            rms(&rescue_buf)
        );
    }

    #[test]
    fn weather_kind_crossfade_has_zero_amplitude_spikes() {
        let sr = 48_000u32;
        let mut synth = SynthState::new(sr);
        synth.apply_command(AudioCommand::SetSettings(AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 0.0,
            ambient_volume: 1.0,
            muted: false,
        }));

        let states = [
            WeatherState {
                kind: WeatherKind::Rain,
                intensity: 1.0,
                wind_strength: 0.8,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Sandstorm,
                intensity: 1.0,
                wind_strength: 1.8,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Clear,
                intensity: 0.0,
                wind_strength: 0.2,
                ..WeatherState::default()
            },
            WeatherState {
                kind: WeatherKind::Thunderstorm,
                intensity: 1.0,
                wind_strength: 1.5,
                ..WeatherState::default()
            },
        ];

        // Render chunks across abrupt weather-kind switches and verify zero boundary step pops.
        let mut prev_tail = [0.0f32; 2];
        let mut max_boundary_delta = 0.0f32;
        let mut buf = vec![0.0f32; 8_000 * 2];
        for (idx, weather) in states.into_iter().enumerate() {
            synth.apply_command(AudioCommand::SetEnvironment {
                dimension: DimensionId::Overworld,
                weather,
                acoustic: AcousticEnvironment::default(),
                time_of_day: 12.0,
            });
            synth.render_stereo(&mut buf);
            assert_valid_pcm(&buf);
            if idx > 0 {
                let dl = (buf[0] - prev_tail[0]).abs();
                let dr = (buf[1] - prev_tail[1]).abs();
                max_boundary_delta = max_boundary_delta.max(dl.max(dr));
            }
            prev_tail = [buf[buf.len() - 2], buf[buf.len() - 1]];
        }
        assert!(
            max_boundary_delta < 0.08,
            "weather kind switch produced an audible step pop: boundary delta={max_boundary_delta}"
        );
    }

    #[test]
    fn voxel_reverb_toggle_cleanly_disables_and_enables_cave_reverb() {
        let sr = 48_000u32;
        let sfx_only = AudioSettings {
            master_volume: 1.0,
            music_volume: 0.0,
            sfx_volume: 1.0,
            ambient_volume: 0.0,
            muted: false,
        };
        let cave = AcousticEnvironment {
            cave_enclosure: 0.95,
            reverb_decay_secs: 2.6,
        };

        let mut reverb_on = SynthState::new(sr);
        reverb_on.apply_audio_config(&AudioConfig {
            master_volume: 1.0,
            enable_voxel_reverb: true,
        });
        reverb_on.apply_command(AudioCommand::SetSettings(sfx_only.clone()));
        reverb_on.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: cave,
            time_of_day: 12.0,
        });
        reverb_on.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut reverb_off = SynthState::new(sr);
        reverb_off.apply_audio_config(&AudioConfig {
            master_volume: 1.0,
            enable_voxel_reverb: false,
        });
        assert!(!reverb_off.is_voxel_reverb_enabled());
        reverb_off.apply_command(AudioCommand::SetSettings(sfx_only));
        reverb_off.apply_command(AudioCommand::SetEnvironment {
            dimension: DimensionId::Overworld,
            weather: WeatherState::default(),
            acoustic: cave,
            time_of_day: 12.0,
        });
        reverb_off.apply_command(AudioCommand::PlayFootstep(SurfaceSoundKind::Stone));

        let mut on_buf = vec![0.0f32; 28_800 * 2];
        let mut off_buf = vec![0.0f32; 28_800 * 2];
        reverb_on.render_stereo(&mut on_buf);
        reverb_off.render_stereo(&mut off_buf);
        assert_valid_pcm(&on_buf);
        assert_valid_pcm(&off_buf);

        let tail_start = 9_600 * 2; // 200ms (after 115ms dry footstep ends)
        let on_tail = rms(&on_buf[tail_start..]);
        let off_tail = rms(&off_buf[tail_start..]);
        assert!(
            on_tail > 0.002 && off_tail < 1e-5 && on_tail > off_tail * 100.0,
            "disabling enable_voxel_reverb should silence cave tail: on={on_tail}, off={off_tail}"
        );
    }
}
